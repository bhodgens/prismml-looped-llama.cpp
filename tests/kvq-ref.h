#pragma once

// CPU reference of the kvq codec + fit math for the tests (leaf 00T, plans/kvq/).
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
// Ported verbatim from the vendor snapshot (/Users/caimlas/kvq-survey/):
//   - kvq-ref.h            (fit/encode/decode/pack_rows references)
//   - llama-kvq-codec.cpp  (gram, eigh, alloc_bits, fit_cov, fit_bits)
//   - llama-kvq-pack.h     (pack_perm/pack_words/pack_table contract; the
//                           vendor snapshot ships the header only, so the
//                           three pack functions are implemented here from
//                           the documented C2 layout)
//
// Standalone: no src/ deps. When leaf 01 lands the real headers, the ported
// definitions compile away and this header defers to them, so the tests
// exercise the production codec instead of the port.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if __has_include("../src/llama-kvq-codec.h")
#define KVQ_REF_API_AVAILABLE 1
#include "../src/llama-kvq-codec.h"
#if defined(GGML_KVQ_API)
#define KVQ_API_AVAILABLE 1 // same flip marker as kvq-stubs.h (leaf 01 landed)
#endif
#else
#define KVQ_REF_API_AVAILABLE 0

#include "kvq-stubs/kvq-stubs.h"
#endif // KVQ_REF_API_AVAILABLE

// ---- helpers shared by both flavors ----

#define KVQ_GGML_ASSERT(x) \
    do { if (!(x)) { fprintf(stderr, "kvq-ref assertion failed: %s\n", #x); abort(); } } while (0)

// step in units of sigma of the MSE-optimal uniform quantizer for a Gaussian, by bits (Max 1960)
static const float kvq_gauss_step[9] = { 0.0f, 1.596f, 0.9957f, 0.5860f, 0.3352f, 0.1881f, 0.1041f, 0.0569f, 0.0308f };

// f(ith, i0, i1) on contiguous ranges of [0, n)
template <typename F>
static void kvq_parallel_for(int64_t n, int n_threads, const F & f) {
    const int64_t nth = std::max<int64_t>(1, std::min<int64_t>(n_threads, n));
    if (nth == 1) {
        f(0, 0, n);
        return;
    }
    const int64_t chunk = (n + nth - 1) / nth;
    std::vector<std::thread> workers;
    for (int64_t ith = 0; ith < nth; ith++) {
        const int64_t i0 = ith * chunk;
        const int64_t i1 = std::min(n, i0 + chunk);
        if (i0 >= i1) {
            break;
        }
        workers.emplace_back([&f, ith, i0, i1]() { f((int) ith, i0, i1); });
    }
    for (auto & w : workers) {
        w.join();
    }
}

#if !KVQ_REF_API_AVAILABLE
// llama_kvq_table comes from kvq-stubs.h (single definition site).

// part[i*n + j], j >= i, = sum over the rows [r0, r1) of x[r][i] x[r][j] in float, in row order (the lower triangle is undefined)
static void kvq_gram_block(const float * x, int64_t r0, int64_t r1, int32_t n, int64_t stride, float * part) {
#if defined(__AVX2__)
    if (n % 32 == 0) {
        for (int32_t i0 = 0; i0 < n; i0 += 4) {
            for (int32_t j0 = (i0/32)*32; j0 < n; j0 += 32) {
                __m256 acc[4][4];
                for (int q = 0; q < 4; q++) {
                    for (int u = 0; u < 4; u++) {
                        acc[q][u] = _mm256_setzero_ps();
                    }
                }
                for (int64_t r = r0; r < r1; r++) {
                    const float * xr = x + r*stride;
                    const __m256 y0 = _mm256_loadu_ps(xr + j0);
                    const __m256 y1 = _mm256_loadu_ps(xr + j0 + 8);
                    const __m256 y2 = _mm256_loadu_ps(xr + j0 + 16);
                    const __m256 y3 = _mm256_loadu_ps(xr + j0 + 24);
                    for (int q = 0; q < 4; q++) {
                        const __m256 v = _mm256_broadcast_ss(xr + i0 + q);
                        acc[q][0] = _mm256_add_ps(acc[q][0], _mm256_mul_ps(v, y0));
                        acc[q][1] = _mm256_add_ps(acc[q][1], _mm256_mul_ps(v, y1));
                        acc[q][2] = _mm256_add_ps(acc[q][2], _mm256_mul_ps(v, y2));
                        acc[q][3] = _mm256_add_ps(acc[q][3], _mm256_mul_ps(v, y3));
                    }
                }
                for (int q = 0; q < 4; q++) {
                    float * pi = part + (size_t) (i0 + q)*n + j0;
                    for (int u = 0; u < 4; u++) {
                        _mm256_storeu_ps(pi + 8*u, acc[q][u]);
                    }
                }
            }
        }
        return;
    }
#endif
    std::fill(part, part + (size_t) n*n, 0.0f);
    for (int64_t r = r0; r < r1; r++) {
        const float * xr = x + r*stride;
        for (int32_t i = 0; i < n; i++) {
            const float v = xr[i];
            if (v == 0.0f) {
                continue;
            }
            float * pi = part + (size_t) i*n;
            for (int32_t j = i; j < n; j++) {
                pi[j] += v*xr[j];
            }
        }
    }
}

// out[n*n] += sum over rows of x x^T, row r starts at x + r*stride
void llama_kvq_gram(const float * x, int64_t n_rows, int32_t n, int64_t stride, double * out, int n_threads) {
    const int64_t blk   = 256; // rows summed in float before the double accumulator
    const int64_t n_blk = (n_rows + blk - 1) / blk;
    const size_t  nn    = (size_t) n*n;

    std::vector<std::vector<double>> acc(std::max<int64_t>(1, std::min<int64_t>(n_threads, n_blk)));

    kvq_parallel_for(n_blk, n_threads, [&](int ith, int64_t b0, int64_t b1) {
        std::vector<double> & ad = acc[ith];
        ad.assign(nn, 0.0);
        std::vector<float> part(nn);
        for (int64_t b = b0; b < b1; b++) {
            kvq_gram_block(x, b*blk, std::min(n_rows, (b + 1)*blk), n, stride, part.data());
            for (int32_t i = 0; i < n; i++) {
                for (int32_t j = i; j < n; j++) {
                    ad[(size_t) i*n + j] += part[(size_t) i*n + j];
                }
            }
        }
    });

    for (const auto & ad : acc) {
        if (ad.empty()) {
            continue;
        }
        for (int32_t i = 0; i < n; i++) {
            for (int32_t j = i; j < n; j++) {
                const double v = ad[(size_t) i*n + j];
                out[(size_t) i*n + j] += v;
                if (j != i) {
                    out[(size_t) j*n + i] += v;
                }
            }
        }
    }
}

// Householder tridiagonalization + implicit QL (EISPACK tred2/tql2)
bool llama_kvq_eigh(int32_t n, std::vector<double> & a, std::vector<double> & w) {
    if (n <= 0 || a.size() != (size_t) n*n) {
        return false;
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) {
            a[(size_t) j*n + i] = a[(size_t) i*n + j];
        }
    }
    auto V = [&](int i, int j) -> double & { return a[(size_t) j*n + i]; };

    std::vector<double> & d = w;
    std::vector<double> e(n, 0.0);
    d.assign(n, 0.0);

    for (int j = 0; j < n; j++) {
        d[j] = V(n - 1, j);
    }

    for (int i = n - 1; i > 0; i--) {
        double scale = 0.0;
        double h     = 0.0;
        for (int k = 0; k < i; k++) {
            scale += std::fabs(d[k]);
        }
        if (scale == 0.0) {
            e[i] = d[i - 1];
            for (int j = 0; j < i; j++) {
                d[j]    = V(i - 1, j);
                V(i, j) = 0.0;
                V(j, i) = 0.0;
            }
        } else {
            for (int k = 0; k < i; k++) {
                d[k] /= scale;
                h += d[k]*d[k];
            }
            double f = d[i - 1];
            double g = std::sqrt(h);
            if (f > 0) {
                g = -g;
            }
            e[i]     = scale*g;
            h        = h - f*g;
            d[i - 1] = f - g;
            for (int j = 0; j < i; j++) {
                e[j] = 0.0;
            }
            for (int j = 0; j < i; j++) {
                f       = d[j];
                V(j, i) = f;
                g       = e[j] + V(j, j)*f;
                for (int k = j + 1; k <= i - 1; k++) {
                    g    += V(k, j)*d[k];
                    e[k] += V(k, j)*f;
                }
                e[j] = g;
            }
            f = 0.0;
            for (int j = 0; j < i; j++) {
                e[j] /= h;
                f += e[j]*d[j];
            }
            const double hh = f/(h + h);
            for (int j = 0; j < i; j++) {
                e[j] -= hh*d[j];
            }
            for (int j = 0; j < i; j++) {
                f = d[j];
                g = e[j];
                for (int k = j; k <= i - 1; k++) {
                    V(k, j) -= (f*e[k] + g*d[k]);
                }
                d[j]    = V(i - 1, j);
                V(i, j) = 0.0;
            }
        }
        d[i] = h;
    }

    for (int i = 0; i < n - 1; i++) {
        V(n - 1, i) = V(i, i);
        V(i, i)     = 1.0;
        const double h = d[i + 1];
        if (h != 0.0) {
            for (int k = 0; k <= i; k++) {
                d[k] = V(k, i + 1)/h;
            }
            for (int j = 0; j <= i; j++) {
                double g = 0.0;
                for (int k = 0; k <= i; k++) {
                    g += V(k, i + 1)*V(k, j);
                }
                for (int k = 0; k <= i; k++) {
                    V(k, j) -= g*d[k];
                }
            }
        }
        for (int k = 0; k <= i; k++) {
            V(k, i + 1) = 0.0;
        }
    }
    for (int j = 0; j < n; j++) {
        d[j]        = V(n - 1, j);
        V(n - 1, j) = 0.0;
    }
    V(n - 1, n - 1) = 1.0;
    e[0] = 0.0;

    auto T = [&](int i, int j) -> double & { return a[(size_t) j*n + i]; };

    for (int i = 1; i < n; i++) {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    double f    = 0.0;
    double tst1 = 0.0;
    const double eps = std::numeric_limits<double>::epsilon();
    for (int l = 0; l < n; l++) {
        tst1 = std::max(tst1, std::fabs(d[l]) + std::fabs(e[l]));
        int m = l;
        while (m < n - 1 && std::fabs(e[m]) > eps*tst1) {
            m++;
        }
        if (m > l) {
            int iter = 0;
            do {
                if (++iter > 100) {
                    return false;
                }
                double g = d[l];
                double p = (d[l + 1] - g)/(2.0*e[l]);
                double r = std::hypot(p, 1.0);
                if (p < 0) {
                    r = -r;
                }
                d[l]     = e[l]/(p + r);
                d[l + 1] = e[l]*(p + r);
                const double dl1 = d[l + 1];
                double h = g - d[l];
                for (int i = l + 2; i < n; i++) {
                    d[i] -= h;
                }
                f += h;

                p = d[m];
                double c  = 1.0;
                double c2 = c;
                double c3 = c;
                const double el1 = e[l + 1];
                double s  = 0.0;
                double s2 = 0.0;
                for (int i = m - 1; i >= l; i--) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g  = c*e[i];
                    h  = c*p;
                    r  = std::hypot(p, e[i]);
                    e[i + 1] = s*r;
                    s  = e[i]/r;
                    c  = p/r;
                    p  = c*d[i] - s*g;
                    d[i + 1] = h + s*(c*g + s*d[i]);
                    double * vi  = &T(0, i);
                    double * vi1 = &T(0, i + 1);
                    for (int k = 0; k < n; k++) {
                        h = vi1[k];
                        vi1[k] = s*vi[k] + c*h;
                        vi[k]  = c*vi[k] - s*h;
                    }
                }
                p    = -s*s2*c3*el1*e[l]/dl1;
                e[l] = s*p;
                d[l] = c*p;
            } while (std::fabs(e[l]) > eps*tst1);
        }
        d[l] = d[l] + f;
        e[l] = 0.0;
    }

    for (int i = 0; i < n - 1; i++) {
        int k = i;
        double p = d[i];
        for (int j = i + 1; j < n; j++) {
            if (d[j] < p) {
                k = j;
                p = d[j];
            }
        }
        if (k != i) {
            d[k] = d[i];
            d[i] = p;
            for (int j = 0; j < n; j++) {
                std::swap(T(j, i), T(j, k));
            }
        }
    }

    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            std::swap(a[(size_t) i*n + j], a[(size_t) j*n + i]);
        }
    }

    return true;
}

// integer bits per component, sum == round(avg_bits * n), each in [0, max_bits]
std::vector<uint8_t> llama_kvq_alloc_bits(const std::vector<double> & var, float avg_bits, int max_bits) {
    const int n = (int) var.size();
    std::vector<uint8_t> res(n, 0);
    if (n == 0) {
        return res;
    }

    const int64_t target = std::clamp<int64_t>((int64_t) std::nearbyint((double) avg_bits*n), 0, (int64_t) n*max_bits);

    std::vector<double> ideal(n);
    for (int c = 0; c < n; c++) {
        ideal[c] = 0.5*std::log2(std::max(var[c], 1e-30));
    }

    // water level th such that sum(clip(ideal - th, 0, max_bits)) == target
    double lo = *std::min_element(ideal.begin(), ideal.end()) - 20;
    double hi = *std::max_element(ideal.begin(), ideal.end()) + 20;
    double th = 0.0;
    for (int it = 0; it < 60; it++) {
        th = (lo + hi)/2;
        double sum = 0.0;
        for (int c = 0; c < n; c++) {
            sum += std::clamp(ideal[c] - th, 0.0, (double) max_bits);
        }
        if (sum > target) {
            lo = th;
        } else {
            hi = th;
        }
    }

    std::vector<int> b(n);
    int64_t sum = 0;
    for (int c = 0; c < n; c++) {
        ideal[c] -= th;
        b[c] = (int) std::clamp(std::nearbyint(ideal[c]), 0.0, (double) max_bits); // round half to even
        sum += b[c];
    }

    // one bit per pass; ties go to the lowest index
    while (sum != target) {
        int best = -1;
        for (int c = 0; c < n; c++) {
            const double d = b[c] - ideal[c];
            if (sum > target) {
                if (b[c] > 0 && (best < 0 || d > b[best] - ideal[best])) {
                    best = c;
                }
            } else {
                if (b[c] < max_bits && (best < 0 || d < b[best] - ideal[best])) {
                    best = c;
                }
            }
        }
        if (best < 0) {
            break;
        }
        if (sum > target) {
            b[best]--;
            sum--;
        } else {
            b[best]++;
            sum++;
        }
    }

    for (int c = 0; c < n; c++) {
        res[c] = (uint8_t) b[c];
    }
    return res;
}

// a = L L^T, L is written to the lower triangle, the upper one is zeroed
static bool kvq_cholesky(int n, std::vector<double> & a) {
    for (int j = 0; j < n; j++) {
        double s = a[(size_t) j*n + j];
        for (int k = 0; k < j; k++) {
            s -= a[(size_t) j*n + k]*a[(size_t) j*n + k];
        }
        if (!(s > 0.0)) {
            return false;
        }
        const double ljj = std::sqrt(s);
        a[(size_t) j*n + j] = ljj;
        for (int i = j + 1; i < n; i++) {
            double v = a[(size_t) i*n + j];
            for (int k = 0; k < j; k++) {
                v -= a[(size_t) i*n + k]*a[(size_t) j*n + k];
            }
            a[(size_t) i*n + j] = v/ljj;
        }
        for (int i = 0; i < j; i++) {
            a[(size_t) i*n + j] = 0.0;
        }
    }
    return true;
}

static std::vector<double> kvq_lower_inverse(int n, const std::vector<double> & l) {
    std::vector<double> r((size_t) n*n, 0.0);
    for (int j = 0; j < n; j++) {
        r[(size_t) j*n + j] = 1.0/l[(size_t) j*n + j];
        for (int i = j + 1; i < n; i++) {
            double s = 0.0;
            for (int k = j; k < i; k++) {
                s += l[(size_t) i*n + k]*r[(size_t) k*n + j];
            }
            r[(size_t) i*n + j] = -s/l[(size_t) i*n + i];
        }
    }
    return r;
}

bool llama_kvq_fit_cov(llama_kvq_table & t, const float * mu, const double * cov, int64_t n_tok, int32_t n, const double * metric, bool is_v) {
    if (n_tok < 1 || n < 1) {
        return false;
    }
    const size_t nn = (size_t) n*n;

    double tr = 0.0;
    for (int i = 0; i < n; i++) {
        tr += metric[(size_t) i*n + i];
    }
    std::vector<double> l;
    bool chol = false;
    for (const double ridge : { 1e-6, 1e-4, 1e-2 }) {
        l.assign(metric, metric + nn);
        for (int i = 0; i < n; i++) {
            l[(size_t) i*n + i] += ridge*tr/n;
        }
        chol = kvq_cholesky(n, l);
        if (chol) {
            break;
        }
    }
    if (!chol) {
        fprintf(stderr, "kvq-ref: metric is not positive definite\n");
        return false;
    }

    t.n    = n;
    t.is_v = is_v;
    t.mu.assign(mu, mu + n);

    // S = L^T cov L / n_tok
    std::vector<double> tmp(nn, 0.0);
    std::vector<double> s(nn, 0.0);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            const double v = cov[(size_t) i*n + k]/n_tok;
            for (int j = 0; j <= k; j++) {
                tmp[(size_t) i*n + j] += v*l[(size_t) k*n + j];
            }
        }
    }
    for (int k = 0; k < n; k++) {
        for (int i = 0; i <= k; i++) {
            const double v = l[(size_t) k*n + i];
            for (int j = 0; j < n; j++) {
                s[(size_t) i*n + j] += v*tmp[(size_t) k*n + j];
            }
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) {
            const double v = 0.5*(s[(size_t) i*n + j] + s[(size_t) j*n + i]);
            s[(size_t) i*n + j] = v;
            s[(size_t) j*n + i] = v;
        }
    }

    std::vector<double> lam;
    if (!llama_kvq_eigh(n, s, lam)) {
        fprintf(stderr, "kvq-ref: eigen solver did not converge\n");
        return false;
    }
    const std::vector<double> & u = s;

    // fwd = L U, inv = U^T L^-1
    const std::vector<double> linv = kvq_lower_inverse(n, l);
    t.fwd.assign(nn, 0.0f);
    t.inv.assign(nn, 0.0f);
    {
        std::vector<double> acc(n);
        for (int i = 0; i < n; i++) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int k = 0; k <= i; k++) {
                const double v = l[(size_t) i*n + k];
                const double * uk = u.data() + (size_t) k*n;
                double * pa = acc.data();
                for (int c = 0; c < n; c++) {
                    pa[c] += v*uk[c];
                }
            }
            for (int c = 0; c < n; c++) {
                t.fwd[(size_t) i*n + c] = (float) acc[c];
            }
        }
        for (int c = 0; c < n; c++) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int k = 0; k < n; k++) {
                const double v = u[(size_t) k*n + c];
                const double * lk = linv.data() + (size_t) k*n;
                double * pa = acc.data();
                for (int j = 0; j <= k; j++) {
                    pa[j] += v*lk[j];
                }
            }
            for (int j = 0; j < n; j++) {
                t.inv[(size_t) c*n + j] = (float) acc[j];
            }
        }
    }

    t.sigma.resize(n);
    for (int c = 0; c < n; c++) {
        t.sigma[c] = (float) std::sqrt(std::max(lam[c], 1e-30));
    }

    t.gain_den = 0.0f;
    if (is_v) {
        double den = 0.0;
        for (int c = 0; c < n; c++) {
            den += (double) t.sigma[c]*t.sigma[c];
        }
        t.gain_den = (float) den;
    }

    return true;
}

void llama_kvq_fit_bits(llama_kvq_table & t, float avg_bits) {
    const int n = t.n;
    std::vector<double> var(n);
    for (int c = 0; c < n; c++) {
        var[c] = (double) t.sigma[c]*t.sigma[c];
    }
    t.bits = llama_kvq_alloc_bits(var, avg_bits);
    t.step.resize(n);
    for (int c = 0; c < n; c++) {
        t.step[c] = kvq_gauss_step[t.bits[c]]*t.sigma[c];
    }
}

// ---- pack functions (vendor snapshot ships the header only; implemented
// ---- from the llama-kvq-pack.h contract + the C2 packed-row layout) ----

// perm[c] = codec component at packed position c: bits descending, ties by codec component
std::vector<int32_t> llama_kvq_pack_perm(const llama_kvq_table & t) {
    std::vector<int32_t> perm(t.n);
    for (int c = 0; c < t.n; c++) {
        perm[c] = c;
    }
    std::stable_sort(perm.begin(), perm.end(), [&](int32_t a, int32_t b) { return t.bits[a] > t.bits[b]; });
    return perm;
}

// words of the codes of a packed row, ceil(sum(bits)/32)
int32_t llama_kvq_pack_words(const llama_kvq_table & t) {
    int32_t bits = 0;
    for (int c = 0; c < t.n; c++) {
        bits += t.bits[c];
    }
    return (bits + 31)/32;
}

// one table in the layout of ggml_kvq_attn: inv [t.n*t.n] i8 (one i2 slice of tab_inv),
// aux [3*t.n] f32 (one i2 slice of tab_aux); row inv[c][:] is stored as int8 with one
// scale per component, the stored step holds the scale
void llama_kvq_pack_table(const llama_kvq_table & t, int8_t * inv, float * aux) {
    for (int c = 0; c < t.n; c++) {
        const float * row = t.inv.data() + (size_t) c*t.n;
        float mx = 0.0f;
        for (int i = 0; i < t.n; i++) {
            mx = std::max(mx, std::fabs(row[i]));
        }
        const float scale = mx/127.0f;
        for (int i = 0; i < t.n; i++) {
            const float v = mx > 0.0f ? std::nearbyint(row[i]/scale) : 0.0f;
            inv[(size_t) c*t.n + i] = (int8_t) std::clamp(v, -127.0f, 127.0f);
        }
        aux[c]           = t.step[c]*scale; // the kernel multiplies by inv*scale
        aux[t.n + c]     = t.mu[c];
        aux[2*t.n + c]   = (float) t.bits[c];
    }
}

// quantize t.inv in place to the i8 per-component-scale grid the op reads,
// folding the scale into step (so kvq_ref_decode afterwards = op decode)
static void kvq_ref_quantize_tab(llama_kvq_table & t) {
    for (int c = 0; c < t.n; c++) {
        float * row = t.inv.data() + (size_t) c*t.n;
        float mx = 0.0f;
        for (int i = 0; i < t.n; i++) {
            mx = std::max(mx, std::fabs(row[i]));
        }
        const float scale = mx/127.0f;
        for (int i = 0; i < t.n; i++) {
            row[i] = mx > 0.0f ? std::nearbyint(row[i]/scale) : 0.0f; // the i8 integer the op reads
        }
        if (t.bits[c]) {
            t.step[c] *= scale;
        }
    }
}

#endif // KVQ_REF_API_AVAILABLE

// quantize t.inv in place to the i8 per-component-scale grid the op reads,
// folding the scale into step (so kvq_ref_decode afterwards = op decode)
static void kvq_ref_quantize_tab(llama_kvq_table & t) {
    for (int c = 0; c < t.n; c++) {
        float * row = t.inv.data() + (size_t) c*t.n;
        float mx = 0.0f;
        for (int i = 0; i < t.n; i++) {
            mx = std::max(mx, std::fabs(row[i]));
        }
        const float scale = mx/127.0f;
        for (int i = 0; i < t.n; i++) {
            row[i] = mx > 0.0f ? std::nearbyint(row[i]/scale) : 0.0f; // the i8 integer the op reads
        }
        if (t.bits[c]) {
            t.step[c] *= scale;
        }
    }
}

// ---- reference fit/encode/decode (vendor kvq-ref.h bodies, verbatim where
// ---- unchanged; they call the C3 functions above in either flavor) ----

// codes [n_tok][t.n] in codec order -> rows [n_tok][n_words] (K) or [n_tok][n_words + 1] (V, gain [n_tok]) in the layout of ggml_kvq_attn
// n_words >= llama_kvq_pack_words(t), the unused high bits are 0
static void kvq_ref_pack_rows(const llama_kvq_table & t, int32_t n_words, const int8_t * codes, const float * gain, int64_t n_tok, int32_t * rows) {
    KVQ_GGML_ASSERT(llama_kvq_pack_words(t) <= n_words);
    KVQ_GGML_ASSERT(!t.is_v || gain != nullptr);

    const std::vector<int32_t> perm = llama_kvq_pack_perm(t);
    const int32_t n_row = n_words + (t.is_v ? 1 : 0);

    for (int64_t r = 0; r < n_tok; r++) {
        uint32_t     * row = (uint32_t *) rows + r*n_row;
        const int8_t * cr  = codes + r*t.n;
        std::fill(row, row + n_row, 0u);

        int32_t o = 0;
        for (int32_t c = 0; c < t.n; c++) {
            const int32_t b = t.bits[perm[c]];
            if (b == 0) {
                continue;
            }
            // offset binary: u = code + 2^(b-1) in [0, 2^b)
            const uint32_t u = (uint32_t) (cr[perm[c]] + (1 << (b - 1))) & ((1u << b) - 1);
            row[o/32] |= u << (o % 32);
            if (o % 32 + b > 32) {
                row[o/32 + 1] |= u >> (32 - o % 32);
            }
            o += b;
        }
        if (t.is_v) {
            row[n_words] = ggml_fp32_to_fp16(gain[r]);
        }
    }
}

// rows [r0, r1) of c[n_rows*m] = a[n_rows*k] b[k*m]
static void kvq_matmul_rows(const float * a, int64_t r0, int64_t r1, int32_t k, const float * b, int32_t m, float * c) {
    int64_t r = r0;
#if defined(__AVX2__)
    if (m % 32 == 0) {
        for (; r + 4 <= r1; r += 4) {
            for (int32_t j0 = 0; j0 < m; j0 += 32) {
                __m256 acc[4][4];
                for (int q = 0; q < 4; q++) {
                    for (int u = 0; u < 4; u++) {
                        acc[q][u] = _mm256_setzero_ps();
                    }
                }
                for (int32_t i = 0; i < k; i++) {
                    const float * bi = b + (int64_t) i*m + j0;
                    const __m256 b0 = _mm256_loadu_ps(bi);
                    const __m256 b1 = _mm256_loadu_ps(bi + 8);
                    const __m256 b2 = _mm256_loadu_ps(bi + 16);
                    const __m256 b3 = _mm256_loadu_ps(bi + 24);
                    for (int q = 0; q < 4; q++) {
                        const __m256 v = _mm256_broadcast_ss(a + (r + q)*k + i);
                        acc[q][0] = _mm256_add_ps(acc[q][0], _mm256_mul_ps(v, b0));
                        acc[q][1] = _mm256_add_ps(acc[q][1], _mm256_mul_ps(v, b1));
                        acc[q][2] = _mm256_add_ps(acc[q][2], _mm256_mul_ps(v, b2));
                        acc[q][3] = _mm256_add_ps(acc[q][3], _mm256_mul_ps(v, b3));
                    }
                }
                for (int q = 0; q < 4; q++) {
                    float * cr = c + (r + q)*m + j0;
                    for (int u = 0; u < 4; u++) {
                        _mm256_storeu_ps(cr + 8*u, acc[q][u]);
                    }
                }
            }
        }
    }
#endif
    for (; r < r1; r++) {
        const float * ar = a + r*k;
        float       * cr = c + r*m;
        std::fill(cr, cr + m, 0.0f);
        for (int32_t i = 0; i < k; i++) {
            const float v = ar[i];
            if (v == 0.0f) {
                continue;
            }
            const float * bi = b + (int64_t) i*m;
            for (int32_t j = 0; j < m; j++) {
                cr[j] += v*bi[j];
            }
        }
    }
}

// c[n_rows*m] = a[n_rows*k] b[k*m]
static void kvq_matmul(const float * a, int64_t n_rows, int32_t k, const float * b, int32_t m, float * c, int n_threads) {
    kvq_parallel_for(n_rows, n_threads, [&](int, int64_t r0, int64_t r1) {
        kvq_matmul_rows(a, r0, r1, k, b, m, c);
    });
}

// ---- issue #27 shaping primitives (sim-harness side, kvq-sealkv-fold) ----

// normalized in-place fast Walsh-Hadamard transform, n must be a power of 2
static void kvq_fwht(float * x, int32_t n) {
    KVQ_GGML_ASSERT((n & (n - 1)) == 0 && n > 0);
    const float sc = 1.0f/std::sqrt((float) n);
    for (int32_t h = 1; h < n; h *= 2) {
        for (int32_t i = 0; i < n; i += 2*h) {
            for (int32_t j = i; j < i + h; j++) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b; x[j + h] = a - b;
            }
        }
    }
    for (int32_t i = 0; i < n; i++) {
        x[i] *= sc;
    }
}

// randomized Hadamard transform R = H D_s (sign diagonal D_s), self-inverse up to signs:
// fwd(x) = H (s*x), inv(y) = s*(H y). deterministic signs from (base, tag)
struct kvq_rht {
    int32_t                n = 0;
    std::vector<float>     s; // +-1
    void init(int32_t n_, uint64_t seed) {
        n = n_;
        s.assign(n, 1.0f);
        std::mt19937 rng((uint32_t) seed);
        std::uniform_int_distribution<int> ud(0, 1);
        for (int32_t i = 0; i < n; i++) {
            s[i] = ud(rng) ? 1.0f : -1.0f;
        }
    }
    void fwd(float * x) const { for (int32_t i = 0; i < n; i++) x[i] *= s[i]; kvq_fwht(x, n); }
    void inv(float * y) const { kvq_fwht(y, n); for (int32_t i = 0; i < n; i++) y[i] *= s[i]; }
};

// metric transform for a rotated key basis: M' = (H D) M (H D)^T = H (D M D) H,
// applied to a row-major D x D matrix via fwht over columns then rows. H symmetric,
// D_s M D_s flips m[i][j] by s[i]*s[j]
static void kvq_rht_metric(const kvq_rht & r, std::vector<double> & m) {
    const int32_t n = r.n;
    std::vector<float> col(n), row(n);
    for (int32_t j = 0; j < n; j++) {
        for (int32_t i = 0; i < n; i++) col[i] = (float) m[(size_t) i*n + j] * r.s[i];
        kvq_fwht(col.data(), n);
        for (int32_t i = 0; i < n; i++) m[(size_t) i*n + j] = (double) col[i];
    }
    for (int32_t i = 0; i < n; i++) {
        for (int32_t j = 0; j < n; j++) row[j] = (float) m[(size_t) i*n + j] * r.s[j];
        kvq_fwht(row.data(), n);
        for (int32_t j = 0; j < n; j++) m[(size_t) i*n + j] = (double) row[j];
    }
}

// per-block channel means quantized as one bf16 scale + per-channel offset codes
// (issue #27 item 2). dequant() is what the decoder adds back, so encoder and
// decoder agree bit-for-bit on the subtracted mean
struct kvq_bms_block {
    ggml_bf16_t          scale = { 0 };
    std::vector<int8_t>  code; // [n]
    void encode(const float * mean, int32_t n, int bits) {
        code.assign(n, 0);
        float mx = 0.0f;
        for (int32_t i = 0; i < n; i++) mx = std::max(mx, std::fabs(mean[i]));
        const int    lv  = (1 << (bits - 1)) - 1;
        const float  lvl = mx > 0.0f ? mx/(float) lv : 1.0f;
        scale = ggml_fp32_to_bf16(lvl);
        const float sl = ggml_bf16_to_fp32(scale);
        for (int32_t i = 0; i < n; i++) {
            code[i] = (int8_t) std::clamp(std::nearbyint(mean[i]/sl), (float) -lv, (float) lv);
        }
    }
    void dequant(float * out, int32_t n) const {
        const float sl = ggml_bf16_to_fp32(scale);
        for (int32_t i = 0; i < n; i++) out[i] = sl*(float) code[i];
    }
};

// y_out: V only, the transformed rows (x - mu) fwd
static bool kvq_fit_impl(llama_kvq_table & t, const float * x, int64_t n_tok, int32_t n, const double * metric, float avg_bits, bool is_v,
        std::vector<float> * y_out, int n_threads) {
    if (n_tok < 1 || n < 1) {
        return false;
    }
    const size_t nn = (size_t) n*n;

    std::vector<float> mu(n);
    {
        std::vector<double> s(n, 0.0);
        for (int64_t r = 0; r < n_tok; r++) {
            for (int i = 0; i < n; i++) {
                s[i] += x[r*n + i];
            }
        }
        for (int i = 0; i < n; i++) {
            mu[i] = (float) (s[i]/n_tok);
        }
    }

    std::vector<float> xc((size_t) n_tok*n);
    kvq_parallel_for(n_tok, n_threads, [&](int, int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; r++) {
            for (int i = 0; i < n; i++) {
                xc[r*n + i] = x[r*n + i] - mu[i];
            }
        }
    });

    std::vector<double> cov(nn, 0.0);
    llama_kvq_gram(xc.data(), n_tok, n, n, cov.data(), n_threads);

    if (!llama_kvq_fit_cov(t, mu.data(), cov.data(), n_tok, n, metric, is_v)) {
        return false;
    }

    if (is_v) {
        std::vector<float> y_tmp;
        std::vector<float> & y = y_out ? *y_out : y_tmp;
        y.resize((size_t) n_tok*n);
        kvq_matmul(xc.data(), n_tok, n, t.fwd.data(), n, y.data(), n_threads);

        // scale of the shape y / g
        std::vector<std::vector<double>> acc(std::max<int64_t>(1, std::min<int64_t>(n_threads, n_tok)));
        kvq_parallel_for(n_tok, n_threads, [&](int ith, int64_t r0, int64_t r1) {
            std::vector<double> & a = acc[ith];
            a.assign(n, 0.0);
            for (int64_t r = r0; r < r1; r++) {
                const float * yr = y.data() + r*n;
                double ss = 0.0;
                for (int c = 0; c < n; c++) {
                    ss += (double) yr[c]*yr[c];
                }
                const float g = (float) std::sqrt(ss/t.gain_den) + 1e-8f;
                for (int c = 0; c < n; c++) {
                    const float v = yr[c]/g;
                    a[c] += (double) v*v;
                }
            }
        });
        std::vector<double> sq(n, 0.0);
        for (const auto & a : acc) {
            for (int c = 0; c < (int) a.size(); c++) {
                sq[c] += a[c];
            }
        }
        for (int c = 0; c < n; c++) {
            t.sigma[c] = (float) std::sqrt(sq[c]/n_tok);
        }
    }

    llama_kvq_fit_bits(t, avg_bits);

    return true;
}

static bool kvq_ref_fit(llama_kvq_table & t, const float * x, int64_t n_tok, int32_t n, const double * metric, float avg_bits, bool is_v, int n_threads) {
    return kvq_fit_impl(t, x, n_tok, n, metric, avg_bits, is_v, nullptr, n_threads);
}

// #68 phase 4 --resid-tab: refit one plane's rows against a FIXED basis (the anchor
// chunk table's mu/fwd/inv); only the bits/step width allocation is re-optimised,
// plus the V gain normalization. The basis is copied, never refitted or re-stored.
static bool kvq_ref_fit_reuse(llama_kvq_table & t, const llama_kvq_table & base, const float * x, int64_t n_tok, float avg_bits, bool is_v, int n_threads) {
    if (n_tok < 1 || base.n < 1 || base.n != (int) base.mu.size()) {
        return false;
    }
    const int n = base.n;
    t           = base;
    t.is_v      = is_v;
    std::vector<float> xc((size_t) n_tok*n);
    kvq_parallel_for(n_tok, n_threads, [&](int, int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; r++) {
            for (int i = 0; i < n; i++) {
                xc[(size_t) r*n + i] = x[(size_t) r*n + i] - base.mu[i];
            }
        }
    });
    std::vector<float> y((size_t) n_tok*n);
    kvq_matmul(xc.data(), n_tok, n, base.fwd.data(), n, y.data(), n_threads);
    std::vector<double> var(n, 0.0);
    if (is_v) {
        // gain split on the reused basis, same two-pass shape as kvq_fit_impl
        double den = 0.0;
        for (int c = 0; c < n; c++) den += (double) base.sigma[c]*base.sigma[c];
        std::vector<std::vector<double>> acc(std::max<int64_t>(1, std::min<int64_t>(n_threads, n_tok)));
        kvq_parallel_for(n_tok, n_threads, [&](int ith, int64_t r0, int64_t r1) {
            std::vector<double> & a = acc[ith];
            a.assign(n, 0.0);
            for (int64_t r = r0; r < r1; r++) {
                const float * yr = y.data() + (size_t) r*n;
                double ss = 0.0;
                for (int c = 0; c < n; c++) ss += (double) yr[c]*yr[c];
                const float g = (float) std::sqrt(ss/den) + 1e-8f;
                for (int c = 0; c < n; c++) {
                    const float v = yr[c]/g;
                    a[c] += (double) v*v;
                }
            }
        });
        t.gain_den = (float) den;
        for (int c = 0; c < n; c++) {
            double s = 0.0;
            for (const auto & a : acc) s += a[c];
            var[c] = s/n_tok;
        }
    } else {
        for (int64_t r = 0; r < n_tok; r++) {
            for (int c = 0; c < n; c++) {
                var[c] += (double) y[(size_t) r*n + c]*y[(size_t) r*n + c];
            }
        }
        for (int c = 0; c < n; c++) var[c] /= n_tok;
    }
    t.bits = llama_kvq_alloc_bits(var, avg_bits);
    t.step.resize(n);
    for (int c = 0; c < n; c++) {
        t.step[c] = kvq_gauss_step[t.bits[c]]*(float) std::sqrt(std::max(var[c], 1e-30));
    }
    return true;
}

// codes of one transformed row y (V: y is divided by the gain)
static void kvq_code_row(const llama_kvq_table & t, float * y, int8_t * cr, float * gain) {
    const int n = t.n;
    if (t.is_v) {
        double ss = 0.0;
        for (int c = 0; c < n; c++) {
            ss += (double) y[c]*y[c];
        }
        const float g = (float) std::sqrt(ss/t.gain_den) + 1e-8f;
        for (int c = 0; c < n; c++) {
            y[c] /= g;
        }
        *gain = g;
    } else if (gain) {
        *gain = 1.0f;
    }
    for (int c = 0; c < n; c++) {
        const int b = t.bits[c];
        if (b == 0) {
            cr[c] = 0;
            continue;
        }
        const float half = (float) (1 << (b - 1));
        const float q    = std::floor(y[c]/t.step[c]);
        cr[c] = (int8_t) std::clamp(q, -half, half - 1.0f);
    }
}

static void kvq_ref_encode(const llama_kvq_table & t, const float * x, int64_t n_tok, int8_t * codes, float * gain, int n_threads) {
    const int n = t.n;
    KVQ_GGML_ASSERT(!t.is_v || gain != nullptr);

    kvq_parallel_for(n_tok, n_threads, [&](int, int64_t r0, int64_t r1) {
        const int64_t blk = 64;
        std::vector<float> xc(blk*n);
        std::vector<float> y(blk*n);
        for (int64_t b0 = r0; b0 < r1; b0 += blk) {
            const int64_t nb = std::min(blk, r1 - b0);
            for (int64_t r = 0; r < nb; r++) {
                for (int i = 0; i < n; i++) {
                    xc[r*n + i] = x[(b0 + r)*n + i] - t.mu[i];
                }
            }
            kvq_matmul_rows(xc.data(), 0, nb, n, t.fwd.data(), n, y.data());
            for (int64_t r = 0; r < nb; r++) {
                kvq_code_row(t, y.data() + r*n, codes + (b0 + r)*n, gain ? gain + b0 + r : nullptr);
            }
        }
    });
}

static bool kvq_ref_fit_encode(llama_kvq_table & t, const float * x, int64_t n_tok, int32_t n, const double * metric, float avg_bits, bool is_v,
        int8_t * codes, float * gain, int n_threads) {
    KVQ_GGML_ASSERT(!is_v || gain != nullptr);
    if (!is_v) {
        if (!kvq_fit_impl(t, x, n_tok, n, metric, avg_bits, false, nullptr, n_threads)) {
            return false;
        }
        kvq_ref_encode(t, x, n_tok, codes, gain, n_threads);
        return true;
    }
    std::vector<float> y;
    if (!kvq_fit_impl(t, x, n_tok, n, metric, avg_bits, true, &y, n_threads)) {
        return false;
    }
    kvq_parallel_for(n_tok, n_threads, [&](int, int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; r++) {
            kvq_code_row(t, y.data() + r*n, codes + r*n, gain + r);
        }
    });
    return true;
}

static void kvq_ref_decode(const llama_kvq_table & t, const int8_t * codes, const float * gain, int64_t n_tok, float * x, int n_threads) {
    const int n = t.n;

    kvq_parallel_for(n_tok, n_threads, [&](int, int64_t r0, int64_t r1) {
        std::vector<float> yq(n);
        for (int64_t r = r0; r < r1; r++) {
            const int8_t * cr = codes + r*n;
            const float g = t.is_v ? gain[r] : 1.0f;
            for (int c = 0; c < n; c++) {
                yq[c] = t.bits[c] ? (cr[c] + 0.5f)*t.step[c]*g : 0.0f;
            }
            float * xr = x + r*n;
            kvq_matmul(yq.data(), 1, n, t.inv.data(), n, xr, 1);
            for (int i = 0; i < n; i++) {
                xr[i] += t.mu[i];
            }
        }
    });
}
