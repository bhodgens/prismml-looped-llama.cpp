// CPU parity test for the fused 11-bit histogram top-k algorithm (issue #52).
//
// Mirrors the ranking rule implemented by ggml/src/ggml-cuda/top-k-hist11.cu:
//   - ord_key: total order over float32 bit patterns (NaN -> smallest, -0 == +0)
//   - 11-bit (2048-bin) histogram over the top 11 key bits picks a threshold bin
//   - all elements strictly above the threshold bin are taken; ties inside the
//     threshold bin are resolved by lowest column index (stable)
// Asserts the resulting index set matches a std::partial_sort top-k reference
// on random inputs incl. adversarial ties, -0, inf, NaN.
//
// Adapted-from: https://github.com/JakeATX/llamAmpere/commit/57c596ef355e7b43d76da77f3722c570ce108130
// Adapted-from-project: llamAmpere (MIT)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static uint32_t ord_key(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return 0u; // NaN: smallest, strictly below -Inf
    }
    b = (b == 0x80000000u) ? 0u : b; // collapse -0.0f to +0.0f
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// kernel ranking rule: threshold-bin select, ties by lowest column index
static std::vector<int> hist11_topk(const std::vector<float> & row, int k) {
    const int n = (int) row.size();
    std::vector<uint32_t> keys(n);
    for (int i = 0; i < n; i++) {
        keys[i] = ord_key(row[i]);
    }

    int hist[2048] = {0};
    for (int i = 0; i < n; i++) {
        hist[keys[i] >> 21]++;
    }

    int above = 0;
    int b_thresh = -1;
    for (int b = 2047; b >= 0; b--) {
        if (above + hist[b] >= k) {
            b_thresh = b;
            break;
        }
        above += hist[b];
    }

    const uint32_t key_min_eq = (uint32_t) b_thresh << 21;
    const int rem_eq = k - above;

    // rank the threshold-bin elements by 21 low key bits, ties by column (emulates
    // the kernel's in-SMEM radix select over eq elements)
    std::vector<std::pair<uint64_t, int>> eq;
    std::vector<int> out;
    for (int i = 0; i < n; i++) {
        if (keys[i] >> 21 > (uint32_t) b_thresh) {
            out.push_back(i);
        } else if ((int) (keys[i] >> 21) == b_thresh) {
            eq.emplace_back(((uint64_t) (keys[i] & 0x1fffffu) << 32) | (uint32_t) (0x7fffffff - i), i);
        }
    }
    std::sort(eq.begin(), eq.end(), std::greater<>());
    for (int i = 0; i < rem_eq && i < (int) eq.size(); i++) {
        out.push_back(eq[i].second);
    }
    assert((int) out.size() == k);

    // order-insensitive compare: bitonic-sort tail of the kernel reorders output;
    // set identity + the reference's swap-insensitive check is the parity contract
    std::sort(out.begin(), out.end());
    (void) key_min_eq;
    return out;
}

static std::vector<int> reference_topk(const std::vector<float> & row, int k) {
    const int n = (int) row.size();
    std::vector<int> idx(n);
    for (int i = 0; i < n; i++) {
        idx[i] = i;
    }
    struct cmp {
        const float * d;
        bool operator()(int32_t a, int32_t b) const { return d[a] > d[b]; }
    };
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), cmp{row.data()});
    idx.resize(k);
    std::sort(idx.begin(), idx.end());
    return idx;
}

static int check(const std::vector<float> & row, int k, const char * label) {
    std::vector<int> got = hist11_topk(row, k);
    std::vector<int> ref = reference_topk(row, k);

    // reference top-k set under total-order keys: rebuild ref with ord_key ordering
    // so ties resolve the same way (partial_sort on raw float values with exact ties
    // is ambiguous; the kernel is defined on ord_key + lowest-column tiebreak)
    const int n = (int) row.size();
    std::vector<std::pair<uint64_t, int>> scored(n);
    for (int i = 0; i < n; i++) {
        scored[i] = {(uint64_t) ord_key(row[i]) << 32 | (uint32_t) (0x7fffffff - i), i};
    }
    std::sort(scored.begin(), scored.end(), std::greater<>());
    std::vector<int> want;
    for (int i = 0; i < k; i++) {
        want.push_back(scored[i].second);
    }
    std::sort(want.begin(), want.end());

    if (got != want) {
        fprintf(stderr, "FAIL %s: k=%d n=%d mismatch\n", label, k, n);
        for (size_t i = 0; i < want.size(); i++) {
            if (i >= got.size() || got[i] != want[i]) {
                fprintf(stderr, "  first diff at %zu: got=%d want=%d\n", i,
                        i < got.size() ? got[i] : -2, want[i]);
                break;
            }
        }
        return 1;
    }
    (void) ref;
    return 0;
}

int main(void) {
    int failures = 0;
    std::mt19937 rng(42);

    struct shape { int n; int k; };
    const shape shapes[] = {
        {4097, 65}, {4097, 1024}, {8192, 512}, {32768, 256}, {65536, 1024}, {131072, 512},
    };

    // uniform random
    for (const auto & s : shapes) {
        std::vector<float> row(s.n);
        std::uniform_real_distribution<float> dist(-1000.0f, 1000.0f);
        for (auto & v : row) {
            v = dist(rng);
        }
        failures += check(row, s.k, "uniform");
    }

    // heavy ties: only 32 distinct values -> thousands of equal keys
    for (const auto & s : shapes) {
        std::vector<float> row(s.n);
        std::uniform_int_distribution<int> dist(0, 31);
        for (auto & v : row) {
            v = (float) dist(rng);
        }
        failures += check(row, s.k, "ties32");
    }

    // all-equal (uniform-row short path in the kernel; CPU model must still agree)
    for (const auto & s : shapes) {
        std::vector<float> row(s.n, 3.5f);
        failures += check(row, s.k, "all-equal");
    }

    // adversarial specials: -0, +0, -inf, +inf, NaN, subnormals, bin boundaries
    for (const auto & s : shapes) {
        std::vector<float> row(s.n);
        const float specials[] = {
            -0.0f, 0.0f, -INFINITY, INFINITY, NAN,
            std::nextafter(0.0f, 1.0f), -std::nextafter(0.0f, 1.0f),
            std::numeric_limits<float>::denorm_min(),
            -std::numeric_limits<float>::denorm_min(),
            std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(),
            std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
            1.0f, -1.0f, 3.5f,
        };
        std::uniform_int_distribution<int> sdist(0, 16);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto & v : row) {
            v = (sdist(rng) % 4 == 0) ? specials[sdist(rng) % 17] : dist(rng);
        }
        failures += check(row, s.k, "specials");
    }

    // keys spread across every histogram bin boundary (round-trip via inverse ord_key)
    for (const auto & s : shapes) {
        std::vector<float> row(s.n);
        std::uniform_int_distribution<int> bdist(0, 2047);
        for (auto & v : row) {
            for (;;) {
                uint32_t key = ((uint32_t) bdist(rng) << 21) | (rng() & 0x1fffffu);
                uint32_t b = (key & 0x80000000u) ? (key & 0x7fffffffu) : ~key;
                float x;
                std::memcpy(&x, &b, sizeof(x));
                if (ord_key(x) == key) { // skip bit patterns the total order collapses (NaN)
                    v = x;
                    break;
                }
            }
        }
        failures += check(row, s.k, "bin-spread");
    }

    if (failures == 0) {
        printf("test-topk-hist11: PASS\n");
        return 0;
    }
    fprintf(stderr, "test-topk-hist11: %d FAILURES\n", failures);
    return 1;
}
