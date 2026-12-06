#!/usr/bin/env bash
# Build llama-server and test-backend-ops with the SYCL backend (oneAPI 2026.1, Intel GPU).
cd "$(dirname "$0")/.."
set +u; source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
[ -f build/CMakeCache.txt ] || cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_DNN=ON -DGGML_SYCL_GRAPH=ON -DGGML_SYCL_HOST_MEM_FALLBACK=ON \
  -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=ON
cmake --build build -j 8 --target ggml-sycl test-backend-ops llama-server
