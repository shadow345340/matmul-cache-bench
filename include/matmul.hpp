// Copyright (c) 2026 shadow345340
// Licensed under the MIT License. See LICENSE file in the project root.

#pragma once

#include <algorithm>
#include <cstddef>

#if defined(_MSC_VER)
#define MATMUL_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define MATMUL_RESTRICT __restrict__
#else
#define MATMUL_RESTRICT
#endif

namespace matmul_bench {

// Row-major matrix multiplication: C (M x N) = A (M x K) * B (K x N)
// Uses i-k-j loop order with restricted row pointers for contiguous cache access.
inline void matmul_ikj(const float* MATMUL_RESTRICT A,
                       const float* MATMUL_RESTRICT B,
                       float* MATMUL_RESTRICT C,
                       int M, int K, int N) {
    std::fill(C, C + static_cast<std::size_t>(M) * N, 0.0f);
    for (int i = 0; i < M; ++i) {
        float* c_row = C + static_cast<std::size_t>(i) * N;
        for (int k = 0; k < K; ++k) {
            const float a = A[static_cast<std::size_t>(i) * K + k];
            const float* b_row = B + static_cast<std::size_t>(k) * N;
            for (int j = 0; j < N; ++j) {
                c_row[j] += a * b_row[j];
            }
        }
    }
}

// Square convenience overload: C (N x N) = A (N x N) * B (N x N)
inline void matmul_ikj(const float* MATMUL_RESTRICT A,
                       const float* MATMUL_RESTRICT B,
                       float* MATMUL_RESTRICT C,
                       int N) {
    matmul_ikj(A, B, C, N, N, N);
}

}  // namespace matmul_bench
