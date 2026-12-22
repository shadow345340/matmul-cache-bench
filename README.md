# matmul-cache-bench

Cache-friendly C++17 row-major `float` matrix multiplication benchmark (`MSVC 17.14`, `/O2`), plus a reusable rectangular `M x K x N` header (`include/matmul.hpp`).

## Project Structure
```text
matmul-cache-bench/
├── include/
│   └── matmul.hpp
├── src/
│   └── main.cpp
├── build/          # gitignored binaries and object files
├── .gitignore
└── README.md
```

## Build & Run (VS 2022 Developer PowerShell)
```powershell
cl /nologo /O2 /EHsc /std:c++17 /Iinclude src\main.cpp /Fo:build\main.obj /Fe:build\matmul_bench.exe
.\build\matmul_bench.exe
```

## Results (`N = 512`, avg of 3 runs after 1 warmup)

| Variant | Time (ms) | Speedup vs `ijk` | Max Error | Status |
| :--- | ---: | ---: | ---: | :--- |
| `ijk` | 804.386 | 1.00x | 0.000 | Baseline |
| `ikj` | 48.467 | **16.596x** | 0.000 | `PASS` |
| `transposed` | 363.809 | 2.211x | 0.000 | `PASS` |
| `blocked32` | 87.172 | 9.228x | 0.000 | `PASS` |

## Using `include/matmul.hpp`
```cpp
#include "matmul.hpp"

// C (M x N) = A (M x K) * B (K x N)
matmul_bench::matmul_ikj(A, B, C, M, K, N);
```

## Key Takeaways
- **`ikj` with `__restrict` row pointers won (`16.596x`):** contiguous writes to `c_row[j]` and reads from `b_row[j]` let MSVC auto-vectorize the inner loop cleanly.
- **`transposed` lagged (`2.211x`):** accumulating into a single scalar `sum` prevents reordering floating-point additions under strict IEEE rules (no `/fp:fast`).
- **`blocked32` added overhead at `N = 512` (`9.228x`):** a full row is only `2 KB`, so splitting `j` into chunks of `32` shortened inner loops without saving cache misses.
