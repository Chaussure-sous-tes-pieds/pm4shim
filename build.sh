#!/bin/bash
# Usage: ROCM=/path/to/rocm ./build.sh   (needs clang++ with HIP + HSA headers)
set -e; cd "$(dirname "$0")"
R=${ROCM:-/opt/rocm}
CXX=${CXX:-$R/llvm/bin/clang++}
$CXX -O2 -std=c++17 -fPIC -shared -Wall -D__HIP_PLATFORM_AMD__ -DAMD_INTERNAL_BUILD -I$R/include pm4shim.cpp -o libpm4shim.so
$CXX -x hip --offload-arch=gfx1031 --rocm-path=$R -O2 -std=c++17 test.hip -o test -L$R/lib -Wl,-rpath,$R/lib
$CXX -x hip --offload-arch=gfx1031 --rocm-path=$R -O2 -std=c++17 test2.hip -o test2 -L$R/lib -Wl,-rpath,$R/lib
echo OK
