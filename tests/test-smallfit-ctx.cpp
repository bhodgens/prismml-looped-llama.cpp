// binary-halving context fit search (issue #55, pure, no model, no GPU)
// Adapted-from: https://github.com/JakeATX/llamAmpere/commit/ceaf6f0b3610240837098e7e575bec6deb680f07
// Adapted-from-project: llamAmpere (MIT)
#include "fit.h"

#include <cstdio>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

int main() {
    // Non-linear step cliff at 196,608: everything <= fits, > overflows (old linear step dropped to 4096)
    int probes = 0;
    const uint32_t res = common_fit_ctx_binary_search(4096, 262144, 256, [&](uint32_t ctx) {
        probes++;
        return ctx <= 196608;
    });
    CHECK(res == 196608);
    CHECK(probes <= 12);

    // Step cliff near the top: 261,888 fits while 262,144 fails
    probes = 0;
    CHECK(common_fit_ctx_binary_search(4096, 262144, 256, [&](uint32_t ctx) {
        probes++;
        return ctx <= 261888;
    }) == 261888);
    CHECK(probes <= 12);

    // Exact lower boundary: only 4,096 fits
    CHECK(common_fit_ctx_binary_search(4096, 262144, 256, [](uint32_t ctx) { return ctx <= 4096; }) == 4096);

    // Even minimum fails: returns lo_ctx immediately (1 probe)
    probes = 0;
    CHECK(common_fit_ctx_binary_search(4096, 262144, 256, [&](uint32_t) {
        probes++;
        return false;
    }) == 4096);
    CHECK(probes == 1);

    // Degenerate range lo >= hi
    CHECK(common_fit_ctx_binary_search(8192, 8192, 256, [](uint32_t) { return true; }) == 8192);
    CHECK(common_fit_ctx_binary_search(16384, 8192, 256, [](uint32_t) { return true; }) == 16384);

    // Multi-stream alignment (4 streams -> align 1024)
    CHECK(common_fit_ctx_binary_search(16384, 425984, 1024, [](uint32_t ctx) { return ctx <= 300000; }) == 299008);

    // Unaligned threshold with hi_known_fail=false (hi itself fits)
    CHECK(common_fit_ctx_binary_search(4096, 262144, 256, [](uint32_t) { return true; }, false) == 262144);

    // Unaligned lo_ctx where first aligned step fails -> stays at lo_ctx
    CHECK(common_fit_ctx_binary_search(4100, 262144, 256, [](uint32_t ctx) { return ctx <= 4200; }) == 4100);

    // Unaligned lo_ctx where higher aligned value fits
    CHECK(common_fit_ctx_binary_search(4100, 262144, 256, [](uint32_t ctx) { return ctx <= 131500; }) == 131328);

    // align=0 must not divide by zero
    CHECK(common_fit_ctx_binary_search(4096, 8192, 0, [](uint32_t ctx) { return ctx <= 6000; }) == 6000);

    // Large 1M context search completes within log2(4096) + 2 probes without overflow
    probes = 0;
    CHECK(common_fit_ctx_binary_search(4096, 1048576, 256, [&](uint32_t ctx) {
        probes++;
        return ctx <= 700000;
    }) == 699904);
    CHECK(probes <= 14);

    if (n_fail == 0) {
        printf("test-smallfit-ctx: OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
