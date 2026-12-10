#ifndef GGML_SYCL_MMID_DNN_HPP
#define GGML_SYCL_MMID_DNN_HPP

#include "common.hpp"
#include "ggml-impl.h"

// GGML_SYCL_MMID_DNN=1 (experiment, 4 Dec 2026): Q2_0 experts of a MUL_MAT_ID batch through oneDNN's
// grouped matmul (grouped_gemm:micro:m_axis), the kernel OpenVINO's GPU plugin uses for its MoE block.
// Needs a oneDNN built with DNNL_EXPERIMENTAL_GROUPED_MEMORY and 2-bit weights in that kernel (the
// oneDNN copy of our OpenVINO tree with ov_patch_u2.py, built for the SYCL runtime); with any other
// oneDNN the function is compiled to "return false".
//
// The kernel wants all experts' 2-bit codes as one dense block [E, N, K] and the scales apart as
// [E, K/64, N] in f16, so every expert tensor gets a second copy in that layout on first use
// (the Q2_0 blocks carry scale and codes interleaved). Activations go in as f16, sorted by expert.
//
//   GGML_SYCL_MMID_DNN_MIN_ROWS=N   routed rows (tokens x experts per token) below which the fork's own
//                                   path keeps the call (default 0)
//   GGML_SYCL_MMID_DNN_MAX_MB=N     memory budget for the second copies; tensors that no longer fit
//                                   stay on the fork's own path (default 0 = no limit)
//   GGML_SYCL_MMID_DNN_DST=f32      let the kernel write f32 results (default f16, converted on scatter)
//   GGML_SYCL_MMID_DNN_DBG=1        one line per new primitive and per copied tensor
bool ggml_sycl_mmid_dnn_enabled();

// Queues the whole call (gather to f16, grouped matmul, scatter to f32) and returns true, or returns
// false with nothing queued. dev_row_mapping: the routed rows' sources, sorted by expert, on the device.
// expert_row_offsets: n_as + 1 host entries, expert e owns rows [offsets[e], offsets[e + 1]).
// The caller must have drained the queue before (the host copy of the offsets is reused per call).
bool ggml_sycl_mmid_dnn(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                        ggml_tensor * dst, const mmid_row_mapping * dev_row_mapping,
                        const int64_t * expert_row_offsets, int64_t n_as, int64_t n_routed_rows);

// GGML_SYCL_MMID_DNN_CHAIN=1 (with GGML_SYCL_MMID_DNN=1): a whole expert block in one go. If node i of the
// graph starts the pattern
//   a = MUL_MAT_ID(Wa, x, ids);  b = MUL_MAT_ID(Wb, x, ids);  h = GLU(swiglu, gate, up);  y = MUL_MAT_ID(Wd, h, ids)
// (gate and up are a and b in either order, nothing else reads a, b or h, one row of x per token), the rows
// are gathered once, stay sorted by expert through three grouped matmuls (silu and the multiply with up run
// in a small kernel of ours between them) and only y is scattered. a, b and h are not written.
// Returns the number of nodes after i that are done with it, 0 if the pattern or a shape does not fit.
//   GGML_SYCL_MMID_DNN_CHAIN_MIN_TOKENS=N   batches below N tokens stay on the single calls (default 16)
//   GGML_SYCL_MMID_DNN_CHAIN_GLU=0          silu and the multiply as post-ops of the gate call instead (see .cpp)
//   GGML_SYCL_MMID_DNN_CHAIN_CHECK=N        the first N blocks: silu(gate) * up checked on the host (slow)
//   GGML_SYCL_MMID_DNN_CHAIN_TIME=N         the first N blocks: time of every step (waits for the queue after each)
//   GGML_SYCL_MMID_DNN_CHAIN_GUARD=N        the first N blocks: every matmul twice and compared, NaN guard rows
//                                           around every buffer (does a kernel read or write outside its rows?)
bool ggml_sycl_mmid_dnn_chain_enabled();
int  ggml_sycl_mmid_dnn_chain(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

// GGML_SYCL_Q2_0_SPLIT=1 (with GGML_SYCL_MMID_DNN=1 and GGML_SYCL_Q2_0_FAST=1): no second copy. A Q2_0 expert
// tensor [K, N, E] (K a multiple of 128, N of 4) is re-sorted in place on its first use into the layout the
// oneDNN kernel reads; both layouts have the same size (18 bytes per 64 weights):
//   codes   [E][N][K / 4] bytes    at the tensor's data
//   scales  [E][K / 64][N] f16     behind the codes
// From then on the tensor is no block_q2_0 data any more. Three readers know the new layout: the oneDNN calls
// above, and the one-token and the shared (2..8 tokens) Q2_0 kernels through their split variants in
// mmvq-q2split.inc. Every other path that would read it stops the program (ggml_sycl_q2_split_fatal).
// Reading the tensor back (get_tensor) returns the new layout. Writing it (set_tensor) makes it a block
// tensor again.
bool ggml_sycl_q2_split_enabled();

// The scales of src0 if it is re-sorted, else nullptr. Re-sorts it first if the switch is on and the tensor
// fits; that waits for the queue once per tensor.
const uint16_t * ggml_sycl_q2_split(ggml_backend_sycl_context & ctx, const ggml_tensor * src0);

// set_tensor wrote to the tensor at this address: block layout again
void ggml_sycl_q2_split_forget(const void * data);

// a path without a split variant met a re-sorted tensor: finish what is queued, then stop
[[noreturn]] void ggml_sycl_q2_split_fatal(ggml_backend_sycl_context & ctx, const char * what);

#endif // GGML_SYCL_MMID_DNN_HPP
