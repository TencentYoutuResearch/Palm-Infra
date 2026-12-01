#!/bin/sh
set -eu
work=$1
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH= cd -- "$src/../.." && pwd)
build=$repo/build_cuda
mkdir -p "$work"
cmake --build "$build" --target mollm_bench
g++ -std=c++17 -O2 -DMOLLM_CUDA=1 -DMOLLM_CPU_ARM_NEON=1 -I"$repo" \
    -I"$repo/third_party/nlohmann" -I/usr/local/cuda/targets/sbsa-linux/include \
    "$src/decode.cpp" "$build/CMakeFiles/mollm_bench.dir/examples/cli_common.cpp.o" \
    "$build/libmollm_lib.a" -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 \
    -Wl,--wrap=ibv_reg_mr,--wrap=ibv_dereg_mr -lcudart -lcublas -lcublasLt -libverbs -lpthread -ldl -o "$work/decode"
