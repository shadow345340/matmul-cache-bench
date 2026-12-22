// HEADERS
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "../include/matmul.hpp"

// BASELINE: i-j-k (strides by N floats when reading B)
void matmul_ijk(const float* A, const float* B, float* C, int N) {
    std::fill(C, C + static_cast<size_t>(N) * N, 0.0f);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[static_cast<size_t>(i) * N + k] * B[static_cast<size_t>(k) * N + j];
            }
            C[static_cast<size_t>(i) * N + j] = sum;
        }
    }
}

// OPT 2: transposed B (both rows contiguous in the inner loop)
void matmul_transposed(const float* __restrict A, const float* __restrict B,
                       float* __restrict C, std::vector<float>& BT, int N) {
    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < N; ++j) {
            BT[static_cast<size_t>(j) * N + k] = B[static_cast<size_t>(k) * N + j];
        }
    }

    for (int i = 0; i < N; ++i) {
        const float* a_row = A + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            const float* bt_row = BT.data() + static_cast<size_t>(j) * N;
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += a_row[k] * bt_row[k];
            }
            C[static_cast<size_t>(i) * N + j] = sum;
        }
    }
}

// OPT 3: L1 cache tiling (processes BSxBS sub-blocks inside cache)
void matmul_blocked(const float* __restrict A, const float* __restrict B,
                    float* __restrict C, int N, int BS = 32) {
    std::fill(C, C + static_cast<size_t>(N) * N, 0.0f);
    for (int ii = 0; ii < N; ii += BS) {
        for (int kk = 0; kk < N; kk += BS) {
            for (int jj = 0; jj < N; jj += BS) {
                int i_end = std::min(ii + BS, N);
                int k_end = std::min(kk + BS, N);
                int j_end = std::min(jj + BS, N);
                for (int i = ii; i < i_end; ++i) {
                    float* c_row = C + static_cast<size_t>(i) * N;
                    for (int k = kk; k < k_end; ++k) {
                        const float a = A[static_cast<size_t>(i) * N + k];
                        const float* b_row = B + static_cast<size_t>(k) * N;
                        for (int j = jj; j < j_end; ++j) {
                            c_row[j] += a * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

// BENCHMARK HELPER (1 warmup run + average of repetitions)
template <typename Fn>
double bench_ms(Fn&& fn, int reps) {
    fn();
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        fn();
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

// VALIDATION
float max_error(const std::vector<float>& ref, const std::vector<float>& out) {
    float err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        err = std::max(err, std::fabs(ref[i] - out[i]));
    }
    return err;
}

// MAIN
int main() {
    const int N = 512;
    const int reps = 3;
    std::vector<float> A(static_cast<size_t>(N) * N);
    std::vector<float> B(static_cast<size_t>(N) * N);
    std::vector<float> BT(static_cast<size_t>(N) * N);
    std::vector<float> C_ref(static_cast<size_t>(N) * N);
    std::vector<float> C_test(static_cast<size_t>(N) * N);

    for (int i = 0; i < N * N; ++i) {
        A[i] = static_cast<float>((i % 97) - 48) * 0.01f;
        B[i] = static_cast<float>((i % 89) - 44) * 0.01f;
    }

    double base = bench_ms([&] { matmul_ijk(A.data(), B.data(), C_ref.data(), N); }, reps);
    std::cout << std::fixed << std::setprecision(3) << "N=" << N << " (avg " << reps << " runs)\n";
    std::cout << "ijk       : " << base << " ms | 1.00x\n";

    auto report = [&](const char* name, auto&& fn) {
        double ms = bench_ms(fn, reps);
        float err = max_error(C_ref, C_test);
        std::cout << name << ": " << ms << " ms | " << (base / ms)
                  << "x | err=" << err << (err < 1e-3f ? " PASS\n" : " FAIL\n");
    };

    report("ikj       ", [&] { matmul_bench::matmul_ikj(A.data(), B.data(), C_test.data(), N); });
    report("transposed", [&] { matmul_transposed(A.data(), B.data(), C_test.data(), BT, N); });
    report("blocked32 ", [&] { matmul_blocked(A.data(), B.data(), C_test.data(), N, 32); });
    return 0;
}
