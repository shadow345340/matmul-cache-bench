# matmul-cache-bench

Comparing `i-j-k` vs `i-k-j` loop order for `512x512` `float` matrix multiplication in C++.

## Build & Run (MSVC)
`cl /O2 /EHsc /std:c++17 main.cpp /Fe:matmul_bench.exe && .\matmul_bench.exe`

## Results (N=512, MSVC 17.14 /O2)
- `i-j-k`: 331.292 ms
- `i-k-j`: 136.638 ms
- Speedup: 2.4246x (`max_diff: 0`, `PASS`)

## What I learned
Same number of math ops, but walking `B` and `C` sequentially avoids cache misses.
