#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

void matmul_ijk(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N) {
    std::fill(C.begin(), C.end(), 0.0f);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

void matmul_ikj(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N) {
    std::fill(C.begin(), C.end(), 0.0f);
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            float a = A[i * N + k];
            for (int j = 0; j < N; ++j) {
                C[i * N + j] += a * B[k * N + j];
            }
        }
    }
}

int main() {
    const int N = 512;
    std::vector<float> A(N * N), B(N * N), C_ijk(N * N), C_ikj(N * N);
    for (int idx = 0; idx < N * N; ++idx) {
        A[idx] = static_cast<float>((idx % 97) - 48) * 0.01f;
        B[idx] = static_cast<float>((idx % 89) - 44) * 0.01f;
    }
    auto t0 = std::chrono::steady_clock::now();
    matmul_ijk(A, B, C_ijk, N);
    auto t1 = std::chrono::steady_clock::now();
    matmul_ikj(A, B, C_ikj, N);
    auto t2 = std::chrono::steady_clock::now();
    float max_diff = 0.0f;
    for (int idx = 0; idx < N * N; ++idx) {
        max_diff = std::max(max_diff, std::fabs(C_ijk[idx] - C_ikj[idx]));
    }
    double ms_ijk = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_ikj = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::cout << "N=" << N << "\n";
    std::cout << "i-j-k: " << ms_ijk << " ms\n";
    std::cout << "i-k-j: " << ms_ikj << " ms\n";
    std::cout << "speedup: " << (ms_ijk / ms_ikj) << "x\n";
    std::cout << "max_diff: " << max_diff << "\n";
    std::cout << (max_diff < 1e-3f ? "PASS\n" : "FAIL\n");
    return max_diff < 1e-3f ? 0 : 1;
}
