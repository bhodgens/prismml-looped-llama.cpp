// RED gate tests for the qwen35-looped pure-math surface (leaf 00T).
//
// Covers the C03-2 slot math, loop config validation, runtime T clamp and
// the rms_match / LoopCD extrapolation / cross-pass mixer helpers (master C4
// algebra). The functions are forward-declared here and implemented by leaf 01;
// the target links RED (undefined symbols) until then.
//
// Formulas under test (orchestrator.md C03-2, master C4):
//   looped_n_slots(n_phys, cs, ce, t)     = n_phys + (t - 1) * (ce - cs)
//   looped_layer_phys(il, n_phys, cs, ce) = il < n_phys ? il
//                                         : cs + (il - n_phys) % (ce - cs)
//   looped_pass_of(il, n_phys, span)      = il < n_phys ? 0
//                                         : (il - n_phys) / span
//   effective_passes = min(runtime_t, gguf_count, 3 if ternary)
//   rms_match(out, m, ref, n):   out_i = m_i * rms(ref) / rms(m)
//   extrapolate(out, last, ref, w, n):
//       pre = last + w * (last - ref); rms_match(pre, last) -> out
//   rms(v, n) = sqrt((sum_i v_i^2) / n + eps), eps = 1e-6
//   mixer(out, xf, dk, g, delta, n): out_i = xf_i * (1 + dk_i) + g_i * delta_i

#include "../common/common.h" // issue #90: common_recr_rollback_fits

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

// Frozen signatures (leaf 01 implements; NOT defined in this file).
struct loop_cfg {
    uint32_t n_phys;     // physical layer count
    uint32_t core_start; // first core layer index
    uint32_t core_end;   // one-past-last core layer index (exclusive)
    uint32_t runtime_t;  // requested pass count, 0 is invalid
    uint32_t rank;       // loop adapter rank, 0 is invalid
};

uint32_t looped_n_slots(uint32_t n_phys, uint32_t core_start, uint32_t core_end, uint32_t t_max);
uint32_t looped_layer_phys(uint32_t il, uint32_t n_phys, uint32_t core_start, uint32_t core_end);
uint32_t looped_pass_of(uint32_t il, uint32_t n_phys, uint32_t core_span);
bool     looped_validate_cfg(const loop_cfg * cfg);
uint32_t looped_clamp_passes(uint32_t runtime_t, uint32_t gguf_count, bool ternary);
void     looped_rms_match(float * out, const float * m, const float * ref, int n);
void     looped_extrapolate(float * out, const float * m_last, const float * ref, float omega, int n);
void     looped_cross_pass_mixer(float * out, const float * xf, const float * dk, const float * g, const float * delta, int n);
float    looped_inv_rms(const float * v, int n);
bool     looped_ngl_short(int n_gpu_layers, uint32_t n_layer_all);
float    looped_lora_scale(int rank, int d_in, int d_out, float alpha);

static int fails = 0;
static int checks = 0;

#define CHECK_U32(what, got, want)                                              \
    do {                                                                        \
        checks++;                                                               \
        if ((got) != (want)) {                                                  \
            fails++;                                                            \
            fprintf(stderr, "FAIL %s: got %u want %u\n", what, (unsigned)(got), \
                    (unsigned)(want));                                          \
        }                                                                       \
    } while (0)

#define CHECK_BOOL(what, got, want)                                  \
    do {                                                             \
        checks++;                                                    \
        if ((got) != (want)) {                                       \
            fails++;                                                 \
            fprintf(stderr, "FAIL %s: got %d want %d\n", what,       \
                    (int)(got), (int)(want));                        \
        }                                                            \
    } while (0)

#define CHECK_F32(what, got, want)                                        \
    do {                                                                  \
        checks++;                                                         \
        if (fabsf((float)(got) - (float)(want)) > 1e-6f) {                \
            fails++;                                                      \
            fprintf(stderr, "FAIL %s: got %f want %f\n", what,            \
                    (double)(got), (double)(want));                       \
        }                                                                 \
    } while (0)

// returns true when both buffers are bit-identical (all our expectations are
// exactly representable, but keep a 1e-6 fallback for safety)
static bool vec_close(const float * got, const float * want, int n) {
    for (int i = 0; i < n; i++) {
        if (fabsf(got[i] - want[i]) > 1e-6f) {
            return false;
        }
    }
    return true;
}

#define CHECK_VEC(what, got, want, n)                                   \
    do {                                                                \
        checks++;                                                       \
        if (!vec_close((got), (want), (n))) {                           \
            fails++;                                                    \
            fprintf(stderr, "FAIL %s: vector mismatch\n", what);        \
            for (int i = 0; i < (n); i++) {                             \
                fprintf(stderr, "  [%d] got %f want %f\n", i,           \
                        (double)((got)[i]), (double)((want)[i]));       \
            }                                                           \
        }                                                               \
    } while (0)

// relative comparison: rejects only when |got-want| exceeds tol*(1+|want|).
// The math helpers run in F32 while the reference sums in double, so an
// absolute 1e-6 band is too tight for small-magnitude rows.
static void check_vec_rel(const char * what, const float * got, const float * want, int n, float tol) {
    checks++;
    for (int i = 0; i < n; i++) {
        if (fabsf(got[i] - want[i]) > tol * (1.0f + fabsf(want[i]))) {
            fails++;
            fprintf(stderr, "FAIL %s: [%d] got %f want %f\n", what, i,
                    (double) got[i], (double) want[i]);
            return;
        }
    }
}

#define CHECK_VEC_REL(what, got, want, n, tol) check_vec_rel(what, got, want, n, tol)

static void test_n_slots(void) {
    // full scale: Qwen3.5-Next shape, 64 physical, core 24..39, T=8
    // 64 + (8 - 1) * (40 - 24) = 64 + 7 * 16 = 176
    CHECK_U32("n_slots(64,24,40,8)", looped_n_slots(64, 24, 40, 8), 176u);

    // tiny scale: 8 physical, core 2..5, T=4
    // 8 + (4 - 1) * (6 - 2) = 8 + 12 = 20
    CHECK_U32("n_slots(8,2,6,4)", looped_n_slots(8, 2, 6, 4), 20u);

    // T=1 identity: slots == physical layers
    CHECK_U32("n_slots(64,24,40,1)", looped_n_slots(64, 24, 40, 1), 64u);
    CHECK_U32("n_slots(8,2,6,1)", looped_n_slots(8, 2, 6, 1), 8u);
}

static void test_layer_phys(void) {
    // physical range passes through unchanged
    CHECK_U32("layer_phys(0,64,24,40)",  looped_layer_phys(0, 64, 24, 40),  0u);
    CHECK_U32("layer_phys(23,64,24,40)", looped_layer_phys(23, 64, 24, 40), 23u);
    CHECK_U32("layer_phys(63,64,24,40)", looped_layer_phys(63, 64, 24, 40), 63u);

    // virtual slots wrap over core 24..39 (span 16)
    CHECK_U32("layer_phys(64,64,24,40)",  looped_layer_phys(64, 64, 24, 40),  24u); // 24 + 0
    CHECK_U32("layer_phys(65,64,24,40)",  looped_layer_phys(65, 64, 24, 40),  25u); // 24 + 1
    CHECK_U32("layer_phys(79,64,24,40)",  looped_layer_phys(79, 64, 24, 40),  39u); // 24 + 15
    CHECK_U32("layer_phys(80,64,24,40)",  looped_layer_phys(80, 64, 24, 40),  24u); // 24 + 16 % 16, wrap

    // tiny model: 8 physical, core 2..5 (span 4)
    CHECK_U32("layer_phys(8,8,2,6)",   looped_layer_phys(8, 8, 2, 6),   2u); // 2 + 0
    CHECK_U32("layer_phys(9,8,2,6)",   looped_layer_phys(9, 8, 2, 6),   3u); // 2 + 1
    CHECK_U32("layer_phys(10,8,2,6)",  looped_layer_phys(10, 8, 2, 6),  4u); // 2 + 2
    CHECK_U32("layer_phys(11,8,2,6)",  looped_layer_phys(11, 8, 2, 6),  5u); // 2 + 3
    CHECK_U32("layer_phys(12,8,2,6)",  looped_layer_phys(12, 8, 2, 6),  2u); // 2 + 4 % 4, wrap
}

static void test_pass_of(void) {
    // boundaries around n_phys
    CHECK_U32("pass_of(63,64,16)",  looped_pass_of(63, 64, 16), 0u); // physical -> pass 0
    CHECK_U32("pass_of(64,64,16)",  looped_pass_of(64, 64, 16), 0u); // first virtual slot
    CHECK_U32("pass_of(79,64,16)",  looped_pass_of(79, 64, 16), 0u); // last slot of pass 0
    CHECK_U32("pass_of(80,64,16)",  looped_pass_of(80, 64, 16), 1u); // 16 / 16
    CHECK_U32("pass_of(96,64,16)",  looped_pass_of(96, 64, 16), 2u); // 32 / 16
    CHECK_U32("pass_of(175,64,16)", looped_pass_of(175, 64, 16), 6u); // 111 / 16 = 6, last slot at T=8

    // tiny model, span 4: slots 8..19, passes 0..2 at T=4
    CHECK_U32("pass_of(11,8,4)", looped_pass_of(11, 8, 4), 0u);
    CHECK_U32("pass_of(12,8,4)", looped_pass_of(12, 8, 4), 1u);
    CHECK_U32("pass_of(19,8,4)", looped_pass_of(19, 8, 4), 2u); // 11 / 4 = 2
}

static void test_validate_cfg(void) {
    loop_cfg good = { 64, 24, 40, 8, 16 };
    CHECK_BOOL("validate(good)", looped_validate_cfg(&good), true);

    loop_cfg empty_span = { 64, 24, 24, 8, 16 }; // core_start == core_end
    CHECK_BOOL("validate(start==end)", looped_validate_cfg(&empty_span), false);

    loop_cfg inverted = { 64, 30, 24, 8, 16 }; // core_start > core_end
    CHECK_BOOL("validate(start>end)", looped_validate_cfg(&inverted), false);

    loop_cfg core_oob = { 64, 24, 65, 8, 16 }; // core_end > n_phys
    CHECK_BOOL("validate(end>n_phys)", looped_validate_cfg(&core_oob), false);

    loop_cfg zero_t = { 64, 24, 40, 0, 16 }; // runtime_t == 0
    CHECK_BOOL("validate(t==0)", looped_validate_cfg(&zero_t), false);

    loop_cfg zero_rank = { 64, 24, 40, 8, 0 }; // rank == 0
    CHECK_BOOL("validate(rank==0)", looped_validate_cfg(&zero_rank), false);
}

static void test_clamp_passes(void) {
    // ternary cap at 3: min(5, 4, 3) = 3
    CHECK_U32("clamp(5,4,ternary)", looped_clamp_passes(5, 4, true), 3u);

    // gguf count is the binding cap when not ternary: min(5, 4) = 4
    CHECK_U32("clamp(5,4,fp)", looped_clamp_passes(5, 4, false), 4u);

    // runtime below both caps is the identity: min(2, 4) = 2
    CHECK_U32("clamp(2,4,fp)", looped_clamp_passes(2, 4, false), 2u);
    CHECK_U32("clamp(2,4,ternary)", looped_clamp_passes(2, 4, true), 2u);

    // ternary cap below gguf count: min(8, 16, 3) = 3
    CHECK_U32("clamp(8,16,ternary)", looped_clamp_passes(8, 16, true), 3u);

    // T=1 stays 1
    CHECK_U32("clamp(1,4,ternary)", looped_clamp_passes(1, 4, true), 1u);

    // runtime_t 0 is invalid: reject with 0 (no valid pass count)
    CHECK_U32("clamp(0,4,ternary)", looped_clamp_passes(0, 4, true), 0u);
    CHECK_U32("clamp(0,4,fp)", looped_clamp_passes(0, 4, false), 0u);
}

// independent double-precision reference for rms_match, written from the
// formula rather than reusing the helper.
static void ref_rms_match(const float * m, const float * ref, int n, float * want) {
    double ms = 0.0;
    double rs = 0.0;
    for (int i = 0; i < n; ++i) {
        ms += (double) m[i] * m[i];
        rs += (double) ref[i] * ref[i];
    }
    const double scale = sqrt(rs / n + 1e-6) / sqrt(ms / n + 1e-6);
    for (int i = 0; i < n; ++i) {
        want[i] = (float) ((double) m[i] * scale);
    }
}

static void test_rms_match(void) {
    // fixed-seed non-degenerate rows; the small-magnitude rows make the 1e-6
    // epsilon decisive (a missing floor would shift those outputs ~100x).
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int n = 8;
    for (int c = 0; c < 6; ++c) {
        const float mag = (c < 3) ? 1.0f : 1e-4f;
        float m[8], ref[8], out[8], want[8];
        for (int i = 0; i < n; ++i) {
            m[i]   = dist(rng) * mag;
            ref[i] = dist(rng) * mag;
        }
        looped_rms_match(out, m, ref, n);
        ref_rms_match(m, ref, n, want);
        CHECK_VEC_REL("rms_match(seeded)", out, want, n, 1e-3f);
    }
}

static void test_extrapolate(void) {
    // pre = last + omega*(last - ref), then rms_match(pre, last); independent
    // double-precision reference.
    std::mt19937 rng(5678);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int n = 8;
    const float omegas[3] = { 0.0f, 0.5f, 1.0f };
    for (int c = 0; c < 3; ++c) {
        const float mag = (c < 2) ? 1.0f : 1e-4f;
        float last[8], ref[8], out[8], want[8];
        for (int i = 0; i < n; ++i) {
            last[i] = dist(rng) * mag;
            ref[i]  = dist(rng) * mag;
        }
        looped_extrapolate(out, last, ref, omegas[c], n);

        double pre[8];
        double ls = 0.0, ps = 0.0;
        for (int i = 0; i < n; ++i) {
            pre[i] = (double) last[i] + omegas[c] * ((double) last[i] - (double) ref[i]);
            ls += (double) last[i] * last[i];
            ps += pre[i] * pre[i];
        }
        const double scale = sqrt(ls / n + 1e-6) / sqrt(ps / n + 1e-6);
        for (int i = 0; i < n; ++i) {
            want[i] = (float) (pre[i] * scale);
        }
        CHECK_VEC_REL("extrapolate(seeded)", out, want, n, 1e-3f);
    }
}

static void test_cross_pass_mixer(void) {
    // decisive regression for the residual-identity mixer bug: the reference is
    // out = xf + dk*xf + g*delta. The old zeros-identity form (out = xf*dk +
    // g*delta) drops the "+xf" term and must NOT satisfy the assertion.
    const int n = 4;
    float xf[4]    = {  1.5f, -2.0f,  0.5f,  3.25f };
    float dk[4]    = { 0.029f, 0.029f, 0.029f, 0.029f };
    float g[4]     = {  0.7f, -0.3f,  0.9f,  0.1f };
    float delta[4] = {  0.2f,  0.4f, -0.6f,  0.8f };
    float out[4];

    looped_cross_pass_mixer(out, xf, dk, g, delta, n);

    float want[4];
    for (int i = 0; i < n; ++i) {
        want[i] = xf[i] + dk[i] * xf[i] + g[i] * delta[i];
    }
    CHECK_VEC("mixer(1+dk identity)", out, want, n);

    // count channels where the old form would agree (must be zero)
    int old_matches = 0;
    for (int i = 0; i < n; ++i) {
        const float old = xf[i] * dk[i] + g[i] * delta[i];
        if (fabsf(old - want[i]) <= 1e-6f) {
            old_matches++;
        }
    }
    CHECK_U32("mixer old zeros-form differs", (uint32_t) old_matches, 0u);
}

static void test_inv_rms(void) {
    // a zero channel must not produce a NaN/inf reciprocal RMS
    {
        float v[4] = { 1.0f, 0.0f, 2.0f, 0.0f };
        const float r = looped_inv_rms(v, 4);
        CHECK_BOOL("inv_rms(zero channel finite)", std::isfinite(r), true);
    }
    // an all-zero row keeps the eps floor: 1/sqrt(1e-6) = 1000
    {
        float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const float r = looped_inv_rms(v, 4);
        CHECK_BOOL("inv_rms(all-zero finite)", std::isfinite(r), true);
        CHECK_F32("inv_rms(all-zero floor)", r, 1.0f / sqrtf(1e-6f));
    }
}

static void test_ngl_short(void) {
    // the -ngl trap: loop expansion makes 113 slots; -ngl 99 leaves 14 on CPU
    CHECK_BOOL("ngl_short(99,113)",  looped_ngl_short(99, 113),  true);
    CHECK_BOOL("ngl_short(113,113)", looped_ngl_short(113, 113), false);
    CHECK_BOOL("ngl_short(150,113)", looped_ngl_short(150, 113), false);
    CHECK_BOOL("ngl_short(0,113)",   looped_ngl_short(0, 113),   false);
    CHECK_BOOL("ngl_short(-1,113)",  looped_ngl_short(-1, 113),  false);
}

// issue #19: LoRA scale contract (looped_qwen38.py:362-366).
static void test_lora_scale(void) {
    // alpha > 0: scale = alpha / eff_rank, eff_rank = min(rank, d_in, d_out)
    CHECK_F32("scale(16,64,128,a32)", looped_lora_scale(16, 64, 128, 32.0f), 2.0f);
    CHECK_F32("scale(8,64,4,a32) rank-clamped", looped_lora_scale(8, 64, 4, 32.0f), 8.0f);
    // alpha <= 0 with a live rank: unscaled v1 LoRA -> 1.0
    CHECK_F32("scale(16,64,128,a0)", looped_lora_scale(16, 64, 128, 0.0f), 1.0f);
    // no rank: delta contributes nothing
    CHECK_F32("scale(0,64,128,a32)", looped_lora_scale(0, 64, 128, 32.0f), 0.0f);
}

// issue #90: same-seq hybrid reuse gate. hybrid seq_pos_min = max(attn, recr), so the
// recurrent tail (pos_min == seq_pos_max on the looped arch, n_swa = 0) decides whether the
// server can rewind state to the cut point: only the last n_rs_seq snapshots survive.
static void test_recr_rollback_fits(void) {
    // tail 100, ring 2: cutting [99, end) rewinds 2 states (99, 100) -> fits
    CHECK_BOOL("fits(100,99,2)",  common_recr_rollback_fits(100, 99, 2),  true);
    // cutting [98, end) rewinds 3 states -> outside the ring
    CHECK_BOOL("fits(100,98,2)",  common_recr_rollback_fits(100, 98, 2),  false);
    // cut past the tail is a no-op
    CHECK_BOOL("fits(100,101,2)", common_recr_rollback_fits(100, 101, 2), true);
    // ring 0 (no speculative rollback) never rewinds partially
    CHECK_BOOL("fits(100,99,0)",  common_recr_rollback_fits(100, 99, 0),  false);
    // p0 <= 0 is a full removal, always allowed but not a reuse rewind
    CHECK_BOOL("fits(100,0,8)",   common_recr_rollback_fits(100, 0, 8),   false);
    CHECK_BOOL("fits(-1,5,8)",    common_recr_rollback_fits(-1, 5, 8),    false);
    // exactly ring-sized rewind fits; one deeper does not
    CHECK_BOOL("fits(100,93,8)",  common_recr_rollback_fits(100, 93, 8),  true);
    CHECK_BOOL("fits(100,92,8)",  common_recr_rollback_fits(100, 92, 8),  false);
}

int main(int argc, char ** argv) {
    // silence unused warnings; the binary takes no arguments
    (void) argc;
    (void) argv;

    test_n_slots();
    test_layer_phys();
    test_pass_of();
    test_validate_cfg();
    test_clamp_passes();
    test_rms_match();
    test_extrapolate();
    test_cross_pass_mixer();
    test_inv_rms();
    test_ngl_short();
    test_lora_scale();
    test_recr_rollback_fits();

    printf("%d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
