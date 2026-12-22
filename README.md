# matmul-cache-bench

Single-header C++17 row-major float32 matrix multiplication library and console benchmark under the MIT License.

## Download (Windows x64)
Grab the standalone binary from the [v0.2 release](https://github.com "matmul-cache-bench v0.2 release") and run it with no extra runtime DLLs.

## Build and Run

Windows (VS 2022 Developer PowerShell):
```powershell
cl /nologo /O2 /MT /EHsc /std:c++17 /Iinclude src\main.cpp /Fo:build\main.obj /Fe:build\matmul_bench.exe
.\build\matmul_bench.exe
```

Linux / macOS (GCC or Clang):
```bash
g++ -O3 -std=c++17 -Iinclude src/main.cpp -o matmul_bench && ./matmul_bench
```

## Console Benchmark (`N = 512`, mean of 3 runs after 1 warmup)
```text
+----------------------------------------------------------------------+

| matmul-cache-bench | N=512x512 float32 | avg 3 runs (+1 warmup)    |
+----------------------------------------------------------------------+

| ijk        [############################]  332.935 ms |  1.000x PASS |
| ikj        [####........................]   41.700 ms |  7.984x PASS |
| transposed [##################..........]  217.562 ms |  1.530x PASS |
| blocked32  [######......................]   70.800 ms |  4.702x PASS |
+----------------------------------------------------------------------+

| Shorter bar = faster runtime (MIT License, shadow345340)             |
+----------------------------------------------------------------------+
```

Measured on an HP EliteBook 2560p (Intel Core i5-2520M, Windows x64) compiled with MSVC 17.14 (`/O2 /MT`). An earlier run recorded `16.596x` (`804.386 ms` vs `48.467 ms`) when the baseline took longer under load; the `7.984x` result above is the clean reference run.

### Why `ikj` beat `blocked32`
At `512x512`, one row is only `2 KB`, so active rows already fit inside CPU cache. Splitting the inner loop into 32-element tiles added edge checks and shortened loops where MSVC auto-vectorized contiguous `MATMUL_RESTRICT` row pointers less effectively.

## Integration
1. Place the header and license file inside a vendor subfolder of your project.
2. Pass that folder as an include directory to MSVC, GCC, or Clang.
3. Provide separate row-major `float` buffers so restricted pointers never overlap.

```cpp
#include "matmul.hpp"
float a[4] = {2.0f, 0.0f, 1.0f, 3.0f};
float b[4] = {1.0f, 4.0f, 0.0f, 5.0f};
float c[4] = {};
matmul_bench::matmul_ikj(a, b, c, 2, 2, 2);
```
