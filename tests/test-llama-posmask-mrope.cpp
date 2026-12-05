// posmask C6 unit test: text-only ubatch check + sticky vision degrade state.
//
// Covers (plans/posmask/05-mrope-text-relax.md, task 5):
//   - llama_ubatch::is_pos_text_only / posmask_ubatch_text_only truth table:
//     1D -> true; n_pos=3/4 text-mode (dims 0/1/2 all-equal) -> true; any
//     token with differing dims (vision span) -> false.
//   - llama_posmask_state stickiness: a vision ubatch latches vision_seen for
//     the rest of the instance lifetime; text ubatches never clear it.
//   - observe_ext: a restored cell whose ext disagrees with the logical
//     position latches the flag; an all-equal ext does not.
//   - llm_graph_posmask_usable accepts a text-only mrope ubatch and rejects a
//     vision one (the graph-build-side gate of C6).
//
// Pure host-side units: no model load, no backend, no GPU. Real symbols come
// from libllama (src/llama-graph.cpp, src/llama-kv-cache.h inline struct); the
// deliberately-red posmask stubs TU is linked for parity with the C3 test and
// compiles away once the APIs land.

#include "posmask-stubs/posmask-stubs.h"

#include "../src/llama-batch.h"
#include "../src/llama-graph.h"
#include "../src/llama-kv-cache.h"

#include <cstdio>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;
static int g_case = 0;

static void expect(bool got, bool want, const char * name) {
    ++g_case;
    if (got == want) {
        ++g_pass;
        printf("case%d: %s ok (got=%d)\n", g_case, name, (int) got);
    } else {
        ++g_fail;
        printf("case%d: %s FAIL (got=%d want=%d)\n", g_case, name, (int) got, (int) want);
    }
}

// hand-built ubatch over a caller-owned flat pos array [n_pos][n_tokens]
static llama_ubatch make_ubatch(std::vector<int32_t> & pos, uint32_t n_tokens, uint32_t n_pos) {
    static std::vector<int32_t> n_seq_id;
    static std::vector<llama_seq_id *> seq_id;
    static std::vector<llama_seq_id> seq_store;
    static std::vector<int8_t> output;

    n_seq_id.assign(n_tokens, 1);
    seq_store.assign(n_tokens, 0);
    seq_id.resize(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        seq_id[i] = &seq_store[i];
    }
    output.assign(n_tokens, 1);

    llama_ubatch u{};
    u.b_equal_seqs = 1;
    u.n_tokens     = n_tokens;
    u.n_seq_tokens = n_tokens;
    u.n_seqs       = 1;
    u.n_seqs_unq   = 1;
    u.n_pos        = n_pos;
    u.token        = nullptr;
    u.embd         = nullptr;
    u.pos          = pos.data();
    u.n_seq_id     = n_seq_id.data();
    u.seq_id       = seq_id.data();
    u.seq_id_unq   = nullptr;
    u.seq_idx      = nullptr;
    u.output       = output.data();
    u.type         = nullptr;

    return u;
}

int main(void) {
    printf("== llama posmask mrope text-only relax (leaf 05, C6) ==\n");

    // --- is_pos_text_only / posmask_ubatch_text_only truth table ---
    {
        // 1D sequential positions
        std::vector<int32_t> p = { 0, 1, 2, 3 };
        auto u = make_ubatch(p, 4, 1);
        expect(u.is_pos_2d(), false, "1D not pos_2d");
        expect(u.is_pos_text_only(), true, "1D text-only");
        expect(posmask_ubatch_text_only(u), true, "1D helper agrees");
    }
    {
        // n_pos=3 text mode: every token dims 0/1/2 all-equal
        std::vector<int32_t> p = {
            /*dim0*/ 5, 6, 7,
            /*dim1*/ 5, 6, 7,
            /*dim2*/ 5, 6, 7,
        };
        auto u = make_ubatch(p, 3, 3);
        expect(u.is_pos_2d(), true, "3x all-equal is pos_2d");
        expect(u.is_pos_text_only(), true, "3x all-equal text-only");
        expect(posmask_ubatch_text_only(u), true, "3x helper agrees");
    }
    {
        // n_pos=4 text mode (ship layout [t,t,t,0]): dim 3 ignored
        std::vector<int32_t> p = {
            /*dim0*/ 5, 6,
            /*dim1*/ 5, 6,
            /*dim2*/ 5, 6,
            /*dim3*/ 0, 0,
        };
        auto u = make_ubatch(p, 2, 4);
        expect(u.is_pos_text_only(), true, "4x [t,t,t,0] text-only");
    }
    {
        // vision span: dim1 (y) differs from dim0 on token 1
        std::vector<int32_t> p = {
            /*dim0*/ 10, 11,
            /*dim1*/ 10, 0,
            /*dim2*/ 10, 1,
        };
        auto u = make_ubatch(p, 2, 3);
        expect(u.is_pos_text_only(), false, "vision dims not text-only");
        expect(posmask_ubatch_text_only(u), false, "vision helper agrees");
    }
    {
        // only dim2 breaks equality
        std::vector<int32_t> p = {
            /*dim0*/ 4,
            /*dim1*/ 4,
            /*dim2*/ 9,
        };
        auto u = make_ubatch(p, 1, 3);
        expect(u.is_pos_text_only(), false, "single bad dim2 not text-only");
    }

    // --- llama_posmask_state stickiness ---
    {
        llama_posmask_state st;
        expect(st.allows_mrope(), true, "fresh state allows mrope");
        expect(st.vision_seen, false, "fresh state clean");

        std::vector<int32_t> text = {
            /*dim0*/ 1, 2,
            /*dim1*/ 1, 2,
            /*dim2*/ 1, 2,
        };
        auto ut = make_ubatch(text, 2, 3);
        st.observe(ut);
        expect(st.vision_seen, false, "text ubatch stays clean");

        std::vector<int32_t> vis = {
            /*dim0*/ 3, 4,
            /*dim1*/ 3, 0,
            /*dim2*/ 3, 1,
        };
        auto uv = make_ubatch(vis, 2, 3);
        st.observe(uv);
        expect(st.vision_seen, true, "vision ubatch latches");
        expect(st.allows_mrope(), false, "latched state declines mrope");

        // text after vision must NOT unstick
        st.observe(ut);
        expect(st.vision_seen, true, "sticky: text after vision keeps latch");
    }
    {
        // observe_ext: restore-path check (x/y vs logical pos)
        llama_posmask_state st;
        st.observe_ext(7, 7, 7);
        expect(st.vision_seen, false, "all-equal ext clean");
        st.observe_ext(9, 9, 4);
        expect(st.vision_seen, true, "vision ext latches");
    }

    // --- llm_graph_posmask_usable (graph-build gate shape check) ---
    {
        llama_cparams cp{};
        cp.flash_attn = true;
        llm_graph_input_posmask inp(cp, nullptr, nullptr, INT32_MAX);

        std::vector<int32_t> text = {
            /*dim0*/ 0, 1,
            /*dim1*/ 0, 1,
            /*dim2*/ 0, 1,
        };
        auto ut = make_ubatch(text, 2, 3);
        expect(llm_graph_posmask_usable(&inp, true, ut), true, "usable: text-only mrope");

        std::vector<int32_t> vis = {
            /*dim0*/ 0, 1,
            /*dim1*/ 0, 0,
            /*dim2*/ 0, 1,
        };
        auto uv = make_ubatch(vis, 2, 3);
        expect(llm_graph_posmask_usable(&inp, true, uv), false, "usable: vision rejected");
        expect(llm_graph_posmask_usable(nullptr, true, ut), false, "usable: null inp rejected");
        expect(llm_graph_posmask_usable(&inp, false, ut), false, "usable: acausal rejected");
    }

    printf("\nmrope-relax: %d/%d cases pass (failures=%d)\n", g_pass, g_case, g_fail);
    return g_fail == 0 ? 0 : 1;
}
