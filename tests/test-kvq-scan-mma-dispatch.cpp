// gh #121b: CPU pins for the LLAMA_KVQ_SCAN_FORCE_MMA dispatch predicate.
//
// The CUDA compile gate (GGML_CUDA=ON sm_86) is DEFERRED - no CUDA build host in
// this workspace. What IS provable on CPU, mirroring the production gate
// arithmetic in plain C++ (kvq_scan_force_mma_enabled / kvq_scan_force_mma_ready_cc
// in ggml/src/ggml-cuda/kvq-attn-ampere-tile-scan.cuh):
//   T1: the knob parses LLAMA_KVQ_SCAN_FORCE_MMA (unset/"0" -> off, "1" -> on,
//       "2" -> on - any nonzero)
//   T2: the cc arm mirrors kvq_scan_force_mma_ready_cc: NVIDIA Ampere+ (cc 800/801/
//       861/890) passes with the knob set, Volta/Turing (700/750) decline, AMD
//       (RDNA3 gfx1103-class cc) declines, and EVERYTHING declines with the knob
//       unset (default OFF, the C3b posture)
//   T3: the knob requires the tile arm: the production launch seam is gated on
//       a.tk16 != nullptr too - a null-tile call keeps kvq_precise_m (pinned here
//       as the (tiles, knob) truth table of the seam)
//   T4: default-OFF identity: with the knob unset, every (cc, tiles) combination
//       dispatches kvq_precise_m - no behavior change without the env opt-in
// self-test: ./test-kvq-scan-mma-dispatch (no args)

#include <cstdio>
#include <cstdlib>
#include <cstring>

static int fails = 0;

#define CHECK(cond, name) do { \
    if (!(cond)) { printf("FAIL %s (line %d)\n", name, __LINE__); ++fails; } \
    else { printf("ok   %s\n", name); } \
} while (0)

// ---- the plain-C++ mirror of the production gate (kvq-attn-ampere-tile-scan.cuh) ----
// CC constants: ggml/src/ggml-cuda/common.cuh:53-55,109 (VOLTA 700, TURING 750,
// AMPERE 800, cc >= GGML_CUDA_CC_OFFSET_AMD (0x10000) = AMD; NVIDIA = below it)
#define CC_VOLTA        700
#define CC_TURING       750
#define CC_AMPERE       800
#define CC_OFFSET_AMD   0x10000

static bool cc_is_amd(int cc)     { return cc >= CC_OFFSET_AMD; } // (AMD declines via !cc_is_nvidia)
static bool cc_is_nvidia(int cc)  { return cc < CC_OFFSET_AMD; }

// compiled-arch model of ggml_cuda_highest_compiled_arch: a CUDA build for sm_86
// answers cc 800/801/861/890 with 861 (the highest compiled arch <= requested);
// a build without sm_80+ objects would answer lower - the gate requires >= AMPERE
static int highest_compiled_arch(int cc) {
    if (cc >= 890) return 890;
    if (cc >= 861) return 861;
    if (cc >= 801) return 801;
    if (cc >= 800) return 800;
    if (cc >= 750) return 750;
    if (cc >= 700) return 700;
    return 0;
}

static bool force_mma_env() {
    // the production predicate caches the env ONCE (static initializer, the
    // kvq_simt_timing_enabled precedent) - this test mirror reads it fresh so the
    // toggling cases are assertable; the read-once contract is pinned in T1b
    const char * env = getenv("LLAMA_KVQ_SCAN_FORCE_MMA");
    return env != nullptr && atoi(env) != 0;
}

// the verbatim production form (static const initializer): read once, cached
static bool force_mma_env_readonce() {
    static const bool on = getenv("LLAMA_KVQ_SCAN_FORCE_MMA") != nullptr
        && atoi(getenv("LLAMA_KVQ_SCAN_FORCE_MMA")) != 0;
    return on;
}

// the seam truth table: which scan kernel a (knob, cc, tiles) call launches.
// Mirrors kvq-attn.cu kvq_launch: tile kernel iff tiles && knob && ready_cc.
static const char * pick_scan(bool tiles, int cc) {
    if (!tiles) {
        return "kvq_precise_m";
    }
    if (!force_mma_env()) {
        return "kvq_precise_m";
    }
    if (!cc_is_nvidia(cc)) {
        return "kvq_precise_m";
    }
    if (highest_compiled_arch(cc) < CC_AMPERE) {
        return "kvq_precise_m";
    }
    return "kvq_resident_tile_mma";
}

static void set_env(const char * v) {
    if (v == nullptr) {
        unsetenv("LLAMA_KVQ_SCAN_FORCE_MMA");
    } else {
        setenv("LLAMA_KVQ_SCAN_FORCE_MMA", v, 1);
    }
}

static bool test_t1_knob_parse() {
    bool ok = true;
    set_env(nullptr);  ok = ok && !force_mma_env();
    set_env("0");      ok = ok && !force_mma_env();
    set_env("1");      ok = ok &&  force_mma_env();
    set_env("2");      ok = ok &&  force_mma_env();
    set_env(nullptr);
    return ok;
}

static bool test_t1b_readonce() {
    // the production static-cached form: the value at the FIRST call sticks
    set_env("1");
    const bool first = force_mma_env_readonce();
    set_env(nullptr);
    const bool cached = force_mma_env_readonce();
    return first && cached; // still true after the env was cleared
}

static bool test_t2_cc_arm() {
    set_env("1");
    bool ok = true;
    // sm_86 (3090/3060) and the Ampere family pass
    ok = ok && (strcmp(pick_scan(true, 861), "kvq_resident_tile_mma") == 0);
    ok = ok && (strcmp(pick_scan(true, 800), "kvq_resident_tile_mma") == 0);
    ok = ok && (strcmp(pick_scan(true, 890), "kvq_resident_tile_mma") == 0);
    // Volta/Turing decline (no AMPERE_MMA_AVAILABLE kernels there)
    ok = ok && (strcmp(pick_scan(true, 700), "kvq_precise_m") == 0);
    ok = ok && (strcmp(pick_scan(true, 750), "kvq_precise_m") == 0);
    // AMD declines (the mma seam is NVIDIA-only)
    ok = ok && (strcmp(pick_scan(true, CC_OFFSET_AMD + 0x1201), "kvq_precise_m") == 0);
    set_env(nullptr);
    return ok;
}

static bool test_t3_tile_arm_required() {
    set_env("1");
    bool ok = true;
    ok = ok && (strcmp(pick_scan(false, 861), "kvq_precise_m") == 0);
    ok = ok && (strcmp(pick_scan(true,  861), "kvq_resident_tile_mma") == 0);
    set_env(nullptr);
    return ok;
}

static bool test_t4_default_off() {
    set_env(nullptr);
    bool ok = true;
    ok = ok && (strcmp(pick_scan(true, 861), "kvq_precise_m") == 0);
    ok = ok && (strcmp(pick_scan(true, 800), "kvq_precise_m") == 0);
    ok = ok && (strcmp(pick_scan(false, 861), "kvq_precise_m") == 0);
    ok = ok && (strcmp(pick_scan(true, 700), "kvq_precise_m") == 0);
    return ok;
}

int main() {
    CHECK(test_t1_knob_parse(),      "T1 knob parses LLAMA_KVQ_SCAN_FORCE_MMA (unset/0 off, nonzero on)");
    CHECK(test_t1b_readonce(),       "T1b the production predicate caches the env at first call");
    CHECK(test_t2_cc_arm(),          "T2 cc arm: sm_80/86/89 pass, Volta/Turing/AMD decline");
    CHECK(test_t3_tile_arm_required(),"T3 seam requires the tile arm (null tiles keep kvq_precise_m)");
    CHECK(test_t4_default_off(),     "T4 default OFF: knob unset = kvq_precise_m everywhere");
    if (fails == 0) {
        printf("ALL PASS\n");
        return 0;
    }
    printf("%d FAILURES\n", fails);
    return 1;
}
