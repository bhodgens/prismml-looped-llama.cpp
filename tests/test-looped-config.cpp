// RED gate tests for the qwen35-looped pure-math surface (leaf 00T).
//
// Covers the C03-2 slot math, loop config validation, runtime T clamp and
// the rms_match / LoopCD extrapolation helpers (master C4 algebra). The
// functions are forward-declared here and implemented by leaf 01; the
// target links RED (undefined symbols) until then.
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
//   rms(v, n) = sqrt((sum_i v_i^2) / n)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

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

static void test_rms_match(void) {
    // rms(v,4) = sqrt(sum(v_i^2) / 4)

    // case A: equal rms -> identity
    // m = [2,0,0,0], rms = sqrt(4/4) = 1
    // ref = [1,1,1,1], rms = sqrt(4/4) = 1
    // scale = 1/1 = 1 -> out = m
    {
        float m[4]   = { 2.0f, 0.0f, 0.0f, 0.0f };
        float ref[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        float out[4];
        float want[4] = { 2.0f, 0.0f, 0.0f, 0.0f };
        looped_rms_match(out, m, ref, 4);
        CHECK_VEC("rms_match(equal rms)", out, want, 4);
    }

    // case B: ref rms 2x m rms -> out doubles
    // m = [1,1,1,1], rms = sqrt(4/4) = 1
    // ref = [4,0,0,0], rms = sqrt(16/4) = 2
    // out_i = 1 * (2 / 1) = 2
    {
        float m[4]   = { 1.0f, 1.0f, 1.0f, 1.0f };
        float ref[4] = { 4.0f, 0.0f, 0.0f, 0.0f };
        float out[4];
        float want[4] = { 2.0f, 2.0f, 2.0f, 2.0f };
        looped_rms_match(out, m, ref, 4);
        CHECK_VEC("rms_match(scale up)", out, want, 4);
    }

    // case C: ref rms 1/8 of m rms -> out scales by 1/8
    // m = [4,4,4,4], rms = sqrt(64/4) = 4
    // ref = [1,0,0,0], rms = sqrt(1/4) = 0.5
    // out_i = 4 * (0.5 / 4) = 0.5
    {
        float m[4]   = { 4.0f, 4.0f, 4.0f, 4.0f };
        float ref[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
        float out[4];
        float want[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
        looped_rms_match(out, m, ref, 4);
        CHECK_VEC("rms_match(scale down)", out, want, 4);
    }

    // case D: non-uniform m, per-element scaling only
    // m = [4,0,0,0], rms = sqrt(16/4) = 2
    // ref = [1,1,1,1], rms = sqrt(4/4) = 1
    // out_i = m_i * (1 / 2) -> [2,0,0,0]
    {
        float m[4]   = { 4.0f, 0.0f, 0.0f, 0.0f };
        float ref[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        float out[4];
        float want[4] = { 2.0f, 0.0f, 0.0f, 0.0f };
        looped_rms_match(out, m, ref, 4);
        CHECK_VEC("rms_match(non-uniform)", out, want, 4);
    }
}

static void test_extrapolate(void) {
    // out = rms_match(m_last + omega * (m_last - ref), m_last)

    // omega = 0: pre == m_last, rms ratio 1 -> out == m_last
    {
        float last[4] = { 4.0f, 0.0f, 0.0f, 0.0f };
        float ref[4]  = { 7.0f, -1.0f, -1.0f, -1.0f };
        float out[4];
        float want[4] = { 4.0f, 0.0f, 0.0f, 0.0f };
        looped_extrapolate(out, last, ref, 0.0f, 4);
        CHECK_VEC("extrapolate(omega=0)", out, want, 4);
    }

    // omega = 1, non-uniform result:
    // last = [4,0,0,0], rms(last) = sqrt(16/4) = 2
    // ref  = [7,-1,-1,-1]; last - ref = [-3,1,1,1]
    // pre  = [4,0,0,0] + [-3,1,1,1] = [1,1,1,1], rms(pre) = sqrt(4/4) = 1
    // out_i = 1 * (rms(last) / rms(pre)) = 1 * 2 = 2
    {
        float last[4] = { 4.0f, 0.0f, 0.0f, 0.0f };
        float ref[4]  = { 7.0f, -1.0f, -1.0f, -1.0f };
        float out[4];
        float want[4] = { 2.0f, 2.0f, 2.0f, 2.0f };
        looped_extrapolate(out, last, ref, 1.0f, 4);
        CHECK_VEC("extrapolate(omega=1)", out, want, 4);
    }

    // omega = 0.5, uniform powers of two:
    // last = [4,0,0,0], rms(last) = 2
    // ref  = [8,0,0,0]; last - ref = [-4,0,0,0]
    // pre  = [4,0,0,0] + 0.5 * [-4,0,0,0] = [2,0,0,0], rms(pre) = sqrt(4/4) = 1
    // out  = [2,0,0,0] * (2 / 1) = [4,0,0,0] == m_last
    {
        float last[4] = { 4.0f, 0.0f, 0.0f, 0.0f };
        float ref[4]  = { 8.0f, 0.0f, 0.0f, 0.0f };
        float out[4];
        float want[4] = { 4.0f, 0.0f, 0.0f, 0.0f };
        looped_extrapolate(out, last, ref, 0.5f, 4);
        CHECK_VEC("extrapolate(omega=0.5)", out, want, 4);
    }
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

    printf("%d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
