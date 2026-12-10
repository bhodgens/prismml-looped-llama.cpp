#pragma once

#include "llama.h"

#include "common.h"

#include <cstdint>
#include <vector>

enum common_reasoning_budget_state {
    REASONING_BUDGET_IDLE,         // waiting for start sequence
    REASONING_BUDGET_COUNTING,     // counting down tokens
    REASONING_BUDGET_FORCING,      // forcing budget message + end sequence
    REASONING_BUDGET_WAITING_UTF8, // budget exhausted, waiting for UTF-8 completion
    REASONING_BUDGET_DONE,         // passthrough forever
};

// Creates a reasoning budget sampler that limits token generation inside a
// reasoning block (e.g. between <think> and </think>).
//
// State machine: IDLE -> COUNTING -> WAITING_UTF8 -> FORCING -> DONE
//   IDLE:         passthrough, watching for a start sequence
//   COUNTING:     counting down remaining tokens, watching for a natural end sequence
//   WAITING_UTF8: budget exhausted, allowing tokens to complete a UTF-8 sequence
//   FORCING:      forces forced_tokens token-by-token (all other logits -> -inf)
//   DONE:         passthrough forever
//
// Parameters:
//   vocab          - vocabulary (used for UTF-8 boundary detection; can be nullptr)
//   start_seqs     - token sequences, any of which activates counting
//   end_seqs       - token sequences, any of which naturally deactivates
//   forced_tokens  - token sequence forced when budget expires
//   budget         - max tokens allowed in the reasoning block
//   initial_state  - initial state
//
struct llama_sampler * common_reasoning_budget_init(
        const struct llama_vocab        * vocab,
        const std::vector<llama_tokens> & start_seqs,
        const std::vector<llama_tokens> & end_seqs,
        const llama_tokens              & forced_tokens,
        int32_t                           budget,
        common_reasoning_budget_state     initial_state = REASONING_BUDGET_IDLE);

// Adaptive thinking stop (issue #42): while inside a thinking block, watch the
// model's evidence for the first end-tag token (the close token); if it holds for
// `run` consecutive sampling steps (after at least `minrun` counted tokens),
// trigger the same force-close path as budget expiry. The budget flag remains the
// ceiling, so the block ends at min(evidence, budget).
//
// Evidence per step, over the full candidate list (ws83: under greedy, p_close is a
// single-step spike, so an absolute-probability streak cannot fire; rank and logit
// gap lead the flip earlier):
//   PROB: p_close >= threshold            (v0 semantics)
//   RANK: close token within the top `topk` logits
//   GAP:  top1_logit - close_logit <= gap
enum common_reasoning_budget_trigger {
    REASONING_BUDGET_TRIGGER_PROB = 0, // enabled when threshold > 0
    REASONING_BUDGET_TRIGGER_RANK = 1, // always enabled (needs a close token)
    REASONING_BUDGET_TRIGGER_GAP  = 2, // always enabled (needs a close token)
};
struct common_reasoning_budget_adaptive_opts {
    common_reasoning_budget_trigger trigger   = REASONING_BUDGET_TRIGGER_PROB;
    float   threshold = 0.0f; // PROB mode: p_close >= threshold counts as evidence; 0 = disabled
    int32_t minrun    = 256;  // minimum counted tokens before monitoring starts
    int32_t run       = 3;    // consecutive evidence steps needed to trigger the close
    int32_t topk      = 2;    // RANK mode: close rank <= topk counts as evidence
    float   gap       = 0.0f; // GAP mode: top1-close logit gap <= gap counts as evidence
};

// Set via env LLAMA_REASONING_TRAJECTORY=1: while counting, log one DBG line per
// sampling step with the close token's softmax prob, rank, and logit gap, plus a
// line when the model naturally emits the close token. Measurement only, no behavior
// change.
bool common_reasoning_budget_trajectory_enabled();

// Same as common_reasoning_budget_init with adaptive options. If no close token
// can be resolved from the end sequences, adaptive is disabled with a warning.
struct llama_sampler * common_reasoning_budget_init_adaptive(
        const struct llama_vocab                    * vocab,
        const std::vector<llama_tokens>             & start_seqs,
        const std::vector<llama_tokens>             & end_seqs,
        const llama_tokens                          & forced_tokens,
        int32_t                                     budget,
        const common_reasoning_budget_adaptive_opts & adaptive,
        common_reasoning_budget_state               initial_state = REASONING_BUDGET_IDLE);

// True when the sampler evaluates per-step close evidence (adaptive on, or
// trajectory logging on). The sampler chain must then run over the full
// candidate list: on the fast top-k shortlist the close token is usually
// absent, which truncates rank/gap/prob evidence (issue #42 v1 finding).
bool common_reasoning_budget_needs_full_logits(const struct llama_sampler * smpl);

common_reasoning_budget_state common_reasoning_budget_get_state(const struct llama_sampler * smpl);

// The end sequence that transitioned the sampler to DONE, or nullptr if none
// was recorded. Cleared when a new start sequence re-arms the sampler.
const llama_tokens * common_reasoning_budget_get_end_match(const struct llama_sampler * smpl);

// Manually transition the reasoning budget sampler into the FORCING state.
// Returns true if the transition occurred.
bool common_reasoning_budget_force(struct llama_sampler * smpl);
