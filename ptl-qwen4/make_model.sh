#!/usr/bin/env bash
# Build the speed variant of Qwen4-35B-A3B UD-Q4_K_M: the 8-bit (Q8_0) block matrices and the output layer are re-stored
# as Q6_K; experts, embeddings and everything else are copied unchanged. Needs about 23 GB of disk and 10-15 minutes.
#   ptl-qwen4/make_model.sh <dir with the original GGUF shards> <output dir>
set -e
SRC=${1:?source dir}; DST=${2:?output dir}; HERE=$(cd "$(dirname "$0")" && pwd)
N1=Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf; N2=Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
[ -f "$SRC/$N1" ] && [ -f "$SRC/$N2" ] || { echo "missing $N1 / $N2 in $SRC"; exit 1; }
mkdir -p "$DST"
set +u; source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1 || true     # libggml-base needs libiomp5
[ -e "$DST/$N2" ] || ln "$SRC/$N2" "$DST/$N2" 2> /dev/null || cp "$SRC/$N2" "$DST/$N2"   # shard 2 (n-gram table) is unchanged
python3 "$HERE/requant_dense.py" "$SRC/$N1" "$DST/$N1" --type Q6_K --match '^(blk\.\d+\..*\.weight|output\.weight)$'
ls -la "$DST"
