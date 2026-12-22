# matmul-cache-bench

MIT-licensed C++17 single-header library and console benchmark for row-major `float32` matrix multiplication.

## Download (Windows x64)
Get the standalone executable from the [v0.2 release page](https://github.com/shadow345340/matmul-cache-bench/releases/tag/v0.2); it runs without extra runtime DLLs.

## Build and Run

Windows (MSVC Developer PowerShell):
```powershell
cl /nologo /O2 /MT /EHsc /std:c++17 /Iinclude src\main.cpp /Fo:build\main.obj /Fe:build\matmul_bench.exe
.\build\matmul_bench.exe
```

Linux / macOS (GCC or Clang):
```bash
g++ -O3 -std=c++17 -Iinclude src/main.cpp -o matmul_bench && ./matmul_bench
```

## Reference Run (`512x512`, mean of 3 runs after 1 warmup)
```text
ijk        : 332.935 ms | 1.000x PASS
ikj        :  41.700 ms | 7.984x PASS
transposed : 217.562 ms | 1.530x PASS
blocked32  :  70.800 ms | 4.702x PASS
```

Tested on an HP EliteBook 2560p (Intel Core i5-2520M @ 2.50 GHz, integrated graphics / no dedicated VRAM, 6 GB RAM, 224 GB SSD, Windows x64) using MSVC 17.14 (`/O2 /MT`). An earlier run hit `16.596x` (`804.386 ms` vs `48.467 ms`) when the baseline slowed down under background load; `7.984x` is the clean reference measurement.

### Why `ikj` outperformed `blocked32`
At `N = 512`, each matrix row occupies `2 KB`, so active rows already stay inside CPU cache. Tiling into 32-element chunks added boundary checks and shortened inner loops, reducing MSVC auto-vectorization efficiency across contiguous `MATMUL_RESTRICT` row pointers.

## Integration
1. Vendor `include/matmul.hpp` and `LICENSE` under a local dependency folder in your project.
2. Add that folder to your compiler header search path (`/I` on MSVC, `-I` on GCC/Clang).
3. Pass distinct, non-overlapping flat row-major `float` arrays to the function.

```cpp
#include "matmul.hpp"
float p[4] = {2.0f, 0.0f, 1.0f, 3.0f};
float q[4] = {1.0f, 4.0f, 0.0f, 5.0f};
float r[4] = {};
matmul_bench::matmul_ikj(p, q, r, 2, 2, 2);
```
