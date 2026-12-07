#!/usr/bin/env bash
# Qwen4-35B-A3B on Panther Lake (Arc B390, SYCL) with the DFlash2 drafter. Setup of the 6 Dec Agents4PLC run
# (95/117 strict, 62.3 tok/s decode); see ptl-qwen4/README.md.
#   MODEL_DIR=<dir with the Q6_K variant> DRAFT=<dflash2 gguf> ptl-qwen4/run_server.sh
# Optional: HOST (127.0.0.1), PORT (8617), CTX (65536), THINK=1 (thinking on), N_MAX (7), P_MIN (0.6), CPUSET (0-3 = P-cores),
#   SPEC_TYPE (draft-dflash2), EXTRA_ARGS (more llama-server options), SHARED_KQ (2; 0 = off)
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
MODEL=${MODEL_DIR:?MODEL_DIR}/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf; DRAFT=${DRAFT:?DRAFT}
[ -f "$MODEL" ] && [ -f "$DRAFT" ] || { echo "model or drafter file missing"; exit 1; }
set +u; source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1      # setvars reads unset variables, so no set -u here
export ONEAPI_DEVICE_SELECTOR=level_zero:0 UR_LOADER_USE_LEVEL_ZERO_V2=0 UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 UR_L0_USE_DRIVER_INORDER_LISTS=1
# switches of this branch (all default off): one-token expert path for the 2..8 verify rows, direct-IO load through a
# bounce buffer, fast BF16 mat-vec, XMX mat-vec for verify rows on Xe3, tiny-kernel fusion, bf16 math in oneDNN prefill
export GGML_SYCL_MMID_SMALL_BATCH=8 LLAMA_DIO_BOUNCE=1 GGML_SYCL_BF16_FAST=1 GGML_SYCL_XMX_PTL=1 GGML_SYCL_TINY_FUSE=15
export GGML_SYCL_DYNAMIC_PRECISION=BF16 GGML_SYCL_DNNL_FPMATH=bf16 LLAMA_SPEC_RS_SEQ_NGRAM=1
# K-quant experts of a 2..8 token verify batch in one launch, a shared expert read once (bit-identical to the per-token
# path; thinking on +2..5 % here, +3..10 % with long accepted drafts). SHARED_KQ=0 turns it off.
export GGML_SYCL_MMID_SHARED_KQ=${SHARED_KQ:-2}
# cached copies of the model files only take memory away from the GPU buffer: evict them (no root needed)
python3 -c 'import os,sys
for f in sys.argv[1:]:
    fd=os.open(f,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' "$(dirname "$MODEL")"/*.gguf "$DRAFT"
if [ "${THINK:-0}" = 1 ]; then T="--reasoning on --reasoning-preserve"; else T="--reasoning off --no-reasoning-preserve"; fi
exec taskset -c ${CPUSET:-0-3} "$ROOT/build/bin/llama-server" -m "$MODEL" -lm dio -lzm on -ngl 99 -fa on --jinja $T \
    -c ${CTX:-65536} -np 1 -b 4096 -ub 2048 -md "$DRAFT" -ngld 99 \
    --spec-type ${SPEC_TYPE:-draft-dflash2} --spec-draft-n-max ${N_MAX:-7} --spec-draft-p-min ${P_MIN:-0.6} \
    --chat-template-file "$HERE/chat_template_medium.jinja" \
    ${EXTRA_ARGS:-} -cram 0 --alias qwen4-35b-a3b --host ${HOST:-127.0.0.1} --port ${PORT:-8617}
