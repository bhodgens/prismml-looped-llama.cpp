// issue #179: drafter slot-reset contract.
//
// The #59 SamLookup A/B found a warm-slot non-identity: with the prototype's
// drafter active, a chat prompt's output depended on the requests the slot
// served before it (3 agent-shaped requests then any chat prompt produced a
// 256-token degenerate loop; a fresh server did not). Greedy verify agreed
// token-by-token between the arms, so the divergence came from drafter state
// carried across requests, not from sampling.
//
// This pins the contract on the SHIPPED drafter (nextn-MTP), at the API level
// the server exposes (tools/server/server-context.cpp):
//   a slot serves request A to completion, then request B with a full prompt
//   re-process (the slot reset: mem.seq_rm(id, -1, -1) + prompt re-decode);
//   request B's greedy output must equal request B's output on a fresh
//   context pair (fresh server). The SamLookup result_q leak violated exactly
//   this: its candidate queue survived into the next request's first draft.
//   The test never references that prototype - the contract must hold for any
//   drafter registered in common_speculative_init.
//
// Verify runs at temp 0 (the #59 repro condition): the server gates rejection
// sampling on task temp > 0 (use_spec_rejection), so at temp 0 the draft ids
// are the drafter's argmax and the verify is sample-and-match. At temp > 0 the
// draft ids come from the draft sampler, whose chain is rebuilt by spec_retune
// with an ambient random seed on first use - the draft proposals then differ
// between two fresh processes by design, and output equality is not a well
// defined contract for a stochastic request. The state-carry contract is
// pinned where the server's own repro pinned it: greedy.
//
// The MTP drafter carries real cross-request state on a slot (pending_h, the
// deferred catch-up rows, the draft sampler chain), and process() already
// re-zeros a stale carry when the new prompt starts at position 0. So this
// contract is currently satisfied - the test exists so the next drafter
// cannot silently regress (mutation-verified: a simulated state leak fails).
//
// CPU only. Greedy target sampling (seed fixed, temperature 0, no top-k),
// so any output difference is a real state leak, not sampling noise.

#include "llama.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int fails = 0;
int checks = 0;

#define CHECK_BOOL(what, got, want)                                        \
    do {                                                                   \
        checks++;                                                          \
        if ((got) != (want)) {                                             \
            fails++;                                                       \
            fprintf(stderr, "FAIL %s: got %d want %d\n", what,             \
                    (int) (got), (int) (want));                            \
        }                                                                  \
    } while (0)

// one request-shaped decode loop on a target/draft context pair, mirroring the
// server: prefill (pos 0..N-1), begin(), then per round draft -> checkpoint
// both memories -> verify batch -> sample-and-match -> accept, with the
// server's checkpoint-replay rollback on partial acceptance (the looped target
// is a hybrid/recurrent context: a mid-sequence seq_rm cannot roll it back).
// Greedy. Returns the sampled tokens (prompt excluded), or empty on failure.
struct run_result {
    std::vector<llama_token> tokens;
    std::vector<llama_token> drafts; // every drafted token, in draft order
    bool ok = false;
};

run_result run_request(
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        common_speculative * spec,
        const std::vector<llama_token> & prompt,
        int n_predict) {
    run_result res;

    llama_seq_id seq_id = 0;

    // slot reset: the server drops the whole sequence before a new prompt
    // (prompt_clear() -> mem.seq_rm(id, -1, -1)) and re-processes it. The
    // drafter state (pending_h, deferred rows, samplers) survives the reset
    // by design - that is exactly what must not change request B's output.
    llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, -1, -1);
    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);

    const int32_t n_ctx   = (int32_t) llama_n_ctx(ctx_tgt);
    const int32_t n_vocab = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt)));

    if ((int32_t) prompt.size() + n_predict + 2 > n_ctx) {
        return res;
    }

    // greedy target sampling, fixed seed: any divergence is state, not noise
    common_params_sampling sparams;
    sparams.no_perf = true;
    sparams.seed    = 42;
    // empty sampler chain + no temperature: common_sampler_sample returns the
    // raw argmax, so any divergence is state, not noise
    sparams.samplers = {};
    common_sampler_ptr smpl(common_sampler_init(llama_get_model(ctx_tgt), sparams));

    // prompt: all but the last token, positions 0..N-2 (speculative-simple
    // pattern). qwen35 rope is IMROPE: n_pos_per_embd is 4, so fill all M-RoPE
    // section slots (common_batch only forwards pos[0] otherwise, which fails
    // the X < Y batch check)
    {
        common_batch batch_prompt(ctx_tgt);
        std::array<llama_pos, GGML_MROPE_SECTIONS> mrope_pos = { 0, 0, 0, 0 };
        for (size_t i = 0; i + 1 < prompt.size(); ++i) {
            mrope_pos.fill((llama_pos) i);
            const int32_t idx = batch_prompt.add(prompt[i], (llama_pos) i, seq_id, false);
            batch_prompt.tokens[idx].pos = mrope_pos;
        }
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get()) != 0) {
            return res;
        }
        if (!common_speculative_process(spec, batch_prompt)) {
            return res;
        }
    }

    llama_token id_last = prompt.back();
    llama_tokens prompt_tgt(prompt.begin(), prompt.end() - 1);
    int n_past = (int) prompt_tgt.size();

    common_speculative_begin(spec, seq_id, prompt_tgt);

    bool has_eos = false;

    // replay state (server slot.spec_is_replay): a checkpoint restore dropped
    // tokens the target had accepted - re-accept them rather than verify again
    bool          is_replay   = false;
    llama_tokens  replay_draft;

    // checkpoint of both memories, taken before each verify batch (the server's
    // slot.spec_ckpt): the looped target is a hybrid/recurrent context, so the
    // unverified rows of a partially rejected draft are rolled back by restore,
    // not by seq_rm (a recurrent state can only drop its last rows)
    common_prompt_checkpoint ckpt;

    while ((int) res.tokens.size() < n_predict && !has_eos) {
        // draft for this step (server-context.cpp lines around 3989-4044),
        // unless a replay round re-verifies the already-accepted prefix
        llama_tokens draft;

        bool replay = false;
        if (is_replay) {
            draft      = replay_draft;
            is_replay  = false;
            replay     = true;
        } else {
            int n_draft_max = n_ctx - n_past - 2;
            n_draft_max = std::max(n_draft_max, 0);

            if (n_draft_max > 0) {
                // checkpoint both memories at the accepted prefix
                ckpt.update_pos(
                        (int64_t) prompt_tgt.size(),
                        llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                        llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));
                ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                common_speculative_get_draft_params(spec, seq_id) = {
                    /* .drafting   = */ true,
                    /* .n_max      = */ n_draft_max,
                    /* .pos0       = */ (llama_pos) n_past,
                    /* .id_last    = */ id_last,
                    /* .prompt     = */ &prompt_tgt,
                    /* .result     = */ &draft,
                };
                common_speculative_draft(spec);

                // the drafter's own observable: the proposal sequence
                res.drafts.insert(res.drafts.end(), draft.begin(), draft.end());

                // drop the draft KV past the checkpoint before verification
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }
        }

        // positions consumed by this verify batch: n_past..n_past+draft.size()
        const int n_start = n_past;
        {
            common_batch batch_tgt(ctx_tgt);
            batch_tgt.add(id_last, (llama_pos) n_past++, seq_id, true);
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_tgt.add(draft[i], (llama_pos) n_past++, seq_id, true);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
                return res;
            }
            if (!common_speculative_process(spec, batch_tgt)) {
                return res;
            }
        }

        std::vector<llama_token> ids;
        if (replay) {
            // a checkpoint restore dropped tokens the target had already
            // accepted - re-accept them rather than verify again
            // (server_accept_replay: the sample call only advances the sampler)
            for (size_t i = 0; i < draft.size(); ++i) {
                common_sampler_sample(smpl.get(), ctx_tgt, (int) i - 1);
                common_sampler_accept(smpl.get(), draft[i], true);
                ids.push_back(draft[i]);
            }
        }
        // temp 0: sample-and-match, the verifier the server runs at task temp 0
        // (use_spec_rejection gates rejection sampling on temp > 0)
        const std::vector<llama_token> more =
            common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
        ids.insert(ids.end(), more.begin(), more.end());
        GGML_ASSERT(ids.size() > 0);

        const uint32_t n_rollback = draft.size() + 1 - ids.size();

        // partial acceptance: restore both memories to the checkpoint and
        // replay the accepted prefix next round (server SLOT_STATE path)
        if (n_rollback > 0) {
            GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            if (ctx_dft) {
                GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            }
            n_past       = n_start;
            replay_draft = ids;
            is_replay    = true;
            prompt_tgt.resize(ckpt.n_tokens);
            continue;
        }

        // full acceptance: n_past lands on the bonus token's position, which
        // the next round evaluates as id_last
        n_past = n_start + (int) ids.size();

        common_speculative_accept(spec, seq_id, (uint16_t) (ids.size() - 1));

        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);
            id_last = ids[i];
            res.tokens.push_back(ids[i]);

            if (id_last < 0 || id_last >= n_vocab) {
                fprintf(stderr, "sampled token %d out of vocab\n", (int) id_last);
                return res;
            }
            if (llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx_tgt)), id_last)) {
                has_eos = true;
                break;
            }
        }
    }

    res.ok = true;
    return res;
}


// control: plain greedy decode with NO drafter - isolates base-model state
// carry (recurrent state reset) from drafter state carry
std::vector<llama_token> run_plain(
        llama_context * ctx,
        const std::vector<llama_token> & prompt,
        int n_predict) {
    std::vector<llama_token> out;
    llama_seq_id seq_id = 0;
    llama_memory_seq_rm(llama_get_memory(ctx), seq_id, -1, -1);

    const int32_t n_vocab = (int32_t) llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));

    common_batch batch_prompt(ctx);
    std::array<llama_pos, GGML_MROPE_SECTIONS> mrope_pos = { 0, 0, 0, 0 };
    for (size_t i = 0; i + 1 < prompt.size(); ++i) {
        mrope_pos.fill((llama_pos) i);
        const int32_t idx = batch_prompt.add(prompt[i], (llama_pos) i, seq_id, false);
        batch_prompt.tokens[idx].pos = mrope_pos;
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get()) != 0) {
        return out;
    }

    llama_token cur = prompt.back();
    llama_pos pos = (llama_pos) (prompt.size() - 1);
    for (int i = 0; i < n_predict; i++) {
        common_batch batch(ctx);
        mrope_pos.fill(pos);
        const int32_t idx = batch.add(cur, pos, seq_id, true);
        batch.tokens[idx].pos = mrope_pos;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return out;
        }
        const float * lg = llama_get_logits(ctx);
        cur = (llama_token) std::distance(lg, std::max_element(lg, lg + n_vocab));
        out.push_back(cur);
        pos++;
        if (llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx)), cur)) {
            break;
        }
    }
    return out;
}

struct harness {
    llama_model *   model   = nullptr;
    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;
    common_speculative * spec = nullptr;

    bool init(const char * model_path) {
        llama_model_params mparams = llama_model_default_params();
        mparams.load_mtp      = true;
        // CPU-only: keeps the weights off the GPU, which also makes the MTP
        // drafter keep its hidden rows on the host (no device h_nextn buffer).
        // The contract under test is the slot lifecycle, not the row transport.
        mparams.n_gpu_layers  = 0;

        model = llama_model_load_from_file(model_path, mparams);
        if (!model) {
            fprintf(stderr, "FAIL: model load %s\n", model_path);
            return false;
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx      = 96;
        cparams.n_batch    = 48;
        cparams.n_ubatch   = 48;
        cparams.n_seq_max  = 1;
        cparams.no_perf    = true;

        ctx_tgt = llama_init_from_model(model, cparams);
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        ctx_dft = llama_init_from_model(model, cparams);
        if (!ctx_tgt || !ctx_dft) {
            fprintf(stderr, "FAIL: context init\n");
            return false;
        }

        common_params_speculative sparams;
        sparams.types             = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sparams.draft.ctx_tgt     = ctx_tgt;
        sparams.draft.ctx_dft     = ctx_dft;
        sparams.draft.n_max       = 3;
        sparams.draft.n_min       = 0;
        sparams.draft.p_min       = 0.0f;
        // temp 0: the server leaves result_q unset (use_spec_rejection), the draft
        // ids are the drafter's argmax and the verify is sample-and-match
        sparams.draft.probabilistic = false;

        spec = common_speculative_init(sparams, 1);
        if (!spec) {
            fprintf(stderr, "FAIL: common_speculative_init\n");
            return false;
        }
        return true;
    }

    void free_all() {
        if (spec) {
            common_speculative_free(spec);
            spec = nullptr;
        }
        if (ctx_dft) {
            llama_free(ctx_dft);
            ctx_dft = nullptr;
        }
        if (ctx_tgt) {
            llama_free(ctx_tgt);
            ctx_tgt = nullptr;
        }
        if (model) {
            llama_model_free(model);
            model = nullptr;
        }
    }
};

// the two requests: "agent-shaped" (long config-like prompt, several rounds of
// drafting with partial acceptance) then an unrelated short one, per the #59
// repro. request B's tokens must not depend on request A having run before.
const std::vector<llama_token> prompt_a = {
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34,
};

const std::vector<llama_token> prompt_b = {
    2, 3, 4, 5, 6,
};

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];

    const int n_predict = 24;

    // CPU only: the tiny fixture sits on argmax near-ties, so GPU-side float
    // jitter could flip an argmax and mask the state-carry signal. Weights stay
    // on the CPU (n_gpu_layers = 0) and the Metal device is not registered.
    setenv("GGML_METAL_DEVICES", "0", 1);

    llama_backend_init();

    // arm 1: fresh server - request B on a brand-new context pair
    std::vector<llama_token> fresh;
    std::vector<llama_token> fresh_drafts;
    {
        harness h;
        if (!h.init(model_path)) {
            h.free_all();
            llama_backend_free();
            return 1;
        }
        auto r = run_request(h.ctx_tgt, h.ctx_dft, h.spec, prompt_b, n_predict);
        CHECK_BOOL("fresh request B decode", r.ok, true);
        fresh = r.tokens;
        fresh_drafts = r.drafts;
        h.free_all();
    }

    // arm 2: warm slot - request A to completion, then request B on the SAME
    // drafter instance (the slot's state carried across)
    std::vector<llama_token> warm;
    std::vector<llama_token> warm_drafts;
    {
        harness h;
        if (!h.init(model_path)) {
            h.free_all();
            llama_backend_free();
            return 1;
        }
        auto ra = run_request(h.ctx_tgt, h.ctx_dft, h.spec, prompt_a, n_predict);
        CHECK_BOOL("warm request A decode", ra.ok, true);
        auto rb = run_request(h.ctx_tgt, h.ctx_dft, h.spec, prompt_b, n_predict);
        CHECK_BOOL("warm request B decode", rb.ok, true);
        warm = rb.tokens;
        warm_drafts = rb.drafts;
        h.free_all();
    }

    // control: no drafter - request B warm vs fresh on a plain context
    std::vector<llama_token> cf;
    std::vector<llama_token> cw;
    {
        auto plain_ctx = [&]() {
            llama_model_params mparams = llama_model_default_params();
            mparams.load_mtp     = true;
            mparams.n_gpu_layers = 0;
            llama_model * model = llama_model_load_from_file(model_path, mparams);
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx     = 96;
            cparams.n_batch   = 48;
            cparams.n_ubatch  = 48;
            cparams.n_seq_max = 1;
            cparams.no_perf   = true;
            llama_context * ctx = llama_init_from_model(model, cparams);
            return std::make_pair(model, ctx);
        };
        {
            auto [model, ctx] = plain_ctx();
            cf = run_plain(ctx, prompt_b, n_predict);
            llama_free(ctx);
            llama_model_free(model);
        }
        {
            auto [model, ctx] = plain_ctx();
            run_plain(ctx, prompt_a, n_predict);
            cw = run_plain(ctx, prompt_b, n_predict);
            llama_free(ctx);
            llama_model_free(model);
        }
        printf("control plain fresh: ");
        for (auto t : cf) printf(" %d", (int) t);
        printf("\ncontrol plain warm : ");
        for (auto t : cw) printf(" %d", (int) t);
        printf("\n");
        CHECK_BOOL("control: plain request B independent of request A", cf == cw, true);
    }

    llama_backend_free();

    CHECK_BOOL("fresh run produced tokens", fresh.size() > 0, true);
    CHECK_BOOL("warm run produced tokens", warm.size() > 0, true);

    // drafter-level contract: request B's proposal sequence is independent of
    // request A (the #59 signal was the acceptance statistics degenerating)
    const bool drafts_identical = fresh_drafts == warm_drafts;
    if (!drafts_identical) {
        fprintf(stderr, "request B's draft proposals diverged after request A on the same slot\n");
    }
    CHECK_BOOL("slot-reset contract: request B drafts independent of request A", drafts_identical, true);

    const bool identical = fresh == warm;
    if (!identical) {
        fprintf(stderr, "request B diverged after request A on the same slot:\n");
        fprintf(stderr, "  fresh:");
        for (auto t : fresh) {
            fprintf(stderr, " %d", (int) t);
        }
        fprintf(stderr, "\n  warm :");
        for (auto t : warm) {
            fprintf(stderr, " %d", (int) t);
        }
        fprintf(stderr, "\n");
    }
    CHECK_BOOL("slot-reset contract: request B independent of request A", identical, true);

    printf("%d checks, %d failures\n", checks, fails);
    if (fails > 0) {
        fprintf(stderr, "gh179 slot-reset contract FAILED\n");
        return 1;
    }
    printf("gh179 slot-reset contract PASSED\n");
    return 0;
}
