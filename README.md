# matmul-cache-bench

Single-header C++17 row-major `float32` matmul (`include/matmul.hpp`) and console benchmark (`MSVC /O2 /MT`, MIT License).

## Quick Download (Windows x64)
Grab `matmul_bench.exe` from the [v0.2 release page](https://github.com/shadow345340/matmul-cache-bench/releases/tag/v0.2) and double-click it (no extra DLLs needed).

## Build from Source
```powershell
cl /nologo /O2 /MT /EHsc /std:c++17 /Iinclude src\main.cpp /Fo:build\main.obj /Fe:build\matmul_bench.exe
.\build\matmul_bench.exe
```

## Latest Console Output (`N = 512`, 3 runs + 1 warmup)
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

## Step-by-Step Integration

1. Copy `include/matmul.hpp` and `LICENSE` into your project's `third_party/matmul/` folder.
2. Add `-Ithird_party/matmul` (GCC/Clang) or `/Ithird_party\matmul` (MSVC) to your build command.
3. Allocate flat row-major buffers (`lhs` of `rows * inner`, `rhs` of `inner * cols`, `out` of `rows * cols`).
4. Include `"matmul.hpp"` and call `matmul_bench::matmul_ikj(lhs, rhs, out, rows, inner, cols)`.
5. Keep `lhs`, `rhs`, and `out` non-overlapping because the header uses `MATMUL_RESTRICT` pointers.

```cpp
#include "matmul.hpp"
float lhs[6] = {1, 2, 3, 4, 5, 6};
float rhs[6] = {7, 8, 9, 10, 11, 12};
float out[4] = {};
matmul_bench::matmul_ikj(lhs, rhs, out, 2, 3, 2);
```
