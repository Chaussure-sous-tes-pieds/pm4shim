# pm4shim

Experimental HSA tools library (`HSA_TOOLS_LIB`) that transparently rewrites batches of AQL
kernel-dispatch packets sent by HIP (graphs, batched launches) into a single PM4 indirect buffer,
executed through one AMD vendor AQL packet (`AMD_AQL_FORMAT_PM4_IB`). Goal: cut the per-kernel
firmware AQL overhead on RDNA2.

- **Target:** gfx10.3 (RDNA2) only. Tested on an RX 6750 XT (gfx1031), Linux, ROCm 7.x. Any packet it does not handle passes through unchanged.
- **Transparent:** no change to the application (tested with the Strata engine); same hardware queue, same order, same kernargs.
- **Microbenchmark:** 2000 chained kernels, 2.44 -> 0.69 us per kernel (`test.hip`).
- **End to end (Qwen4-35B-A3B MoE decode with Strata, 6-prompt bench, same texts out):** ~100.8 -> ~110-112 tok/s (about +10 %).
- Also has a built-in GPU-side profiler (timestamps written inside the IB).

## Use
```
ROCM=/path/to/rocm ./build.sh
HSA_TOOLS_LIB=$PWD/libpm4shim.so your_hip_app
```
Env: `PM4SHIM=0` disables; `PM4SHIM_STATS=1` prints stats at exit; `PM4SHIM_MIN=k` (batches smaller than k stay native, default 2).
Other switches (`PM4SHIM_ABS`, `PM4SHIM_ACQ`, `PM4SHIM_NOWAIT`, ...) are test/negative-control knobs; some are deliberately unsafe — see the source header.

## Warning
Experimental, hand-written PM4. It bypasses the normal AQL path and can hang or corrupt results on other GPUs, firmware or ROCm versions. Compare outputs bit for bit on your workload before relying on it. No warranty.

License: [No Big AI License (NBAI-1.0)](LICENSE).
