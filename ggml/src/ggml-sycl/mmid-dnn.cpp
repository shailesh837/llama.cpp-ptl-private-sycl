#include "mmid-dnn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

bool ggml_sycl_mmid_dnn_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_SYCL_MMID_DNN");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

#if GGML_SYCL_DNNL && defined(DNNL_EXPERIMENTAL_GROUPED_MEMORY)

namespace {

using dt  = dnnl::memory::data_type;
using tag = dnnl::memory::format_tag;

constexpr int64_t MD_QK    = QK2_0;                          // weights per scale
constexpr size_t  MD_BLOCK = sizeof(ggml_half) + QK2_0 / 4;  // bytes of one block_q2_0

struct md_split {
    uint8_t *  codes  = nullptr;   // [E, N, K / 4]: 2 bits per weight, as in the blocks
    uint16_t * scales = nullptr;   // [E, K / 64, N]: f16 bit patterns
    int64_t    E = 0, N = 0, K = 0;
    size_t     bytes = 0;
};

struct md_prim {
    dnnl::matmul       prim;
    dnnl::memory::desc src_md, dst_md, w_md, scale_md;
};

std::mutex                                  g_mutex;
std::unordered_map<const void *, md_split> g_split;         // by the tensor's data pointer
size_t                                      g_split_bytes = 0;
size_t                                      g_split_refused = 0;
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, bool, bool>, md_prim> g_prims;
std::vector<int32_t>                        g_offsets_host;
bool                                        g_failed = false;

long md_env(const char * name, long def) {
    const char * e = getenv(name);
    return e != nullptr ? atol(e) : def;
}

bool md_dbg() {
    static const bool on = md_env("GGML_SYCL_MMID_DNN_DBG", 0) != 0;
    return on;
}

bool md_dst_f32() {
    static const bool on = [] {
        const char * e = getenv("GGML_SYCL_MMID_DNN_DST");
        return e != nullptr && strcmp(e, "f32") == 0;
    }();
    return on;
}

// Q2_0 expert tensor [K, N, E] in the plain block layout the second copy is made from
bool md_weights_ok(const ggml_tensor * w) {
    const int64_t K = w->ne[0], N = w->ne[1];
    return w->type == GGML_TYPE_Q2_0 && w->ne[3] == 1 && K % MD_QK == 0 && N % 4 == 0 &&
           w->nb[1] == (size_t) (K / MD_QK) * MD_BLOCK && w->nb[2] == w->nb[1] * (size_t) N;
}

// GGML_SYCL_Q2_0_SPLIT: tensors re-sorted in place, by data pointer. codes = the tensor's data.
std::unordered_map<const void *, md_split> g_inplace;
double                                      g_inplace_ms = 0.0;

// The entry of a re-sorted tensor; re-sorts w first if that is switched on and it fits. Else nullptr.
const md_split * md_inplace_get(sycl::queue & q, const ggml_tensor * w) {
    if (!ggml_sycl_q2_split_enabled() || w->data == nullptr) {
        return nullptr;
    }
    const int64_t K = w->ne[0], N = w->ne[1], E = w->ne[2];
    auto it = g_inplace.find(w->data);
    if (it != g_inplace.end()) {
        if (it->second.E == E && it->second.N == N && it->second.K == K && w->type == GGML_TYPE_Q2_0) {
            return &it->second;
        }
        g_inplace.erase(it);   // another tensor lives at that address now
    }
    // the kernels in mmvq-q2split.inc read block pairs as aligned dwords
    if (!md_weights_ok(w) || (K / MD_QK) % 2 != 0 || ((uintptr_t) w->data) % 4 != 0 || w->view_src != nullptr) {
        return nullptr;
    }
    const int64_t groups      = K / MD_QK;
    const size_t  codes_bytes = (size_t) E * N * (K / 4);
    const size_t  scale_elems = (size_t) E * groups * N;
    const size_t  bytes       = codes_bytes + scale_elems * sizeof(uint16_t);
    GGML_ASSERT(bytes == (size_t) E * w->nb[2]);
    const auto t0 = std::chrono::steady_clock::now();
    uint8_t * tmp = sycl::malloc_device<uint8_t>(bytes, q);
    GGML_ASSERT(tmp != nullptr && "no device memory for the copy a re-sort needs");
    q.memcpy(tmp, w->data, bytes);
    md_split s;
    s.E = E; s.N = N; s.K = K; s.bytes = 0;
    s.codes  = (uint8_t *) w->data;
    s.scales = (uint16_t *) (s.codes + codes_bytes);
    const uint8_t * src = tmp;
    const size_t    nb1 = w->nb[1];
    const size_t    nb2 = w->nb[2];
    const size_t    kq  = (size_t) K / 4;
    uint8_t *       c   = s.codes;
    uint16_t *      sc  = s.scales;
    const size_t    Nn  = (size_t) N;
    const size_t    G   = (size_t) groups;
    q.parallel_for(sycl::range<2>((size_t) E * Nn, G), [=](sycl::id<2> id) {
        const size_t    en = id[0];
        const size_t    g  = id[1];
        const size_t    e  = en / Nn;
        const size_t    n  = en - e * Nn;
        const uint8_t * b  = src + e * nb2 + n * nb1 + g * MD_BLOCK;
        sc[(e * G + g) * Nn + n] = (uint16_t) ((uint16_t) b[0] | ((uint16_t) b[1] << 8));
        uint8_t * o = c + en * kq + g * (MD_QK / 4);
        for (int i = 0; i < MD_QK / 4; ++i) {
            o[i] = b[sizeof(ggml_half) + i];
        }
    });
    q.wait();
    sycl::free(tmp, q);
    g_inplace_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    it = g_inplace.emplace(w->data, s).first;
    if (md_dbg() || g_inplace.size() == 1 || g_inplace.size() % 48 == 0) {
        fprintf(stderr, "[SYCL-MMID-DNN] re-sorted in place: %s, %lld experts, %lld x %lld, %zu MB (%zu tensors, %.1f s so far)\n",
                w->name, (long long) E, (long long) N, (long long) K, bytes >> 20, g_inplace.size(), g_inplace_ms / 1000.0);
    }
    return &it->second;
}

// the kernel's view of one expert tensor: the tensor itself if it is re-sorted in place, else a second
// copy made on first use; nullptr when the budget for copies is used up
const md_split * md_get_split(sycl::queue & q, const ggml_tensor * src0, int64_t E, int64_t N, int64_t K) {
    if (const md_split * s = md_inplace_get(q, src0)) {
        return s;
    }
    // GGML_SYCL_MMID_DNN_NOCACHE=1: copy again on every call. For test-backend-ops, where one address
    // holds other weights in the next case; a model's weights stay where and what they are.
    static const bool nocache = md_env("GGML_SYCL_MMID_DNN_NOCACHE", 0) != 0;
    const int64_t groups      = K / MD_QK;
    const size_t  codes_bytes = (size_t) E * N * (K / 4);
    const size_t  scale_elems = (size_t) E * groups * N;
    const size_t  bytes       = codes_bytes + scale_elems * sizeof(uint16_t);
    auto it = g_split.find(src0->data);
    if (it != g_split.end()) {
        const bool same_shape = it->second.E == E && it->second.N == N && it->second.K == K;
        if (it->second.codes == nullptr || (same_shape && !nocache)) {
            return it->second.codes != nullptr ? &it->second : nullptr;
        }
        // other weights at a known address: drop the old copy once nothing queued reads it any more
        q.wait();
        sycl::free(it->second.codes, q);
        sycl::free(it->second.scales, q);
        g_split_bytes -= it->second.bytes;
        g_split.erase(it);
    }
    static const size_t max_bytes = (size_t) md_env("GGML_SYCL_MMID_DNN_MAX_MB", 0) * 1024 * 1024;
    md_split s;
    s.E = E; s.N = N; s.K = K; s.bytes = bytes;
    if (max_bytes != 0 && g_split_bytes + bytes > max_bytes) {
        if (g_split_refused++ == 0) {
            fprintf(stderr, "[SYCL-MMID-DNN] budget used up after %zu tensors (%zu MB): the others stay on the fork's path\n",
                    g_split.size(), g_split_bytes >> 20);
        }
        s.bytes = 0;
        g_split.emplace(src0->data, s);
        return nullptr;
    }
    s.codes  = sycl::malloc_device<uint8_t>(codes_bytes, q);
    s.scales = sycl::malloc_device<uint16_t>(scale_elems, q);
    if (s.codes == nullptr || s.scales == nullptr) {
        fprintf(stderr, "[SYCL-MMID-DNN] no device memory for a second copy (%zu MB)\n", bytes >> 20);
        if (s.codes) sycl::free(s.codes, q);
        if (s.scales) sycl::free(s.scales, q);
        g_split.emplace(src0->data, md_split());
        return nullptr;
    }
    const uint8_t * w    = (const uint8_t *) src0->data;
    const size_t    nb1  = src0->nb[1];
    const size_t    nb2  = src0->nb[2];
    const size_t    kq   = (size_t) K / 4;
    uint8_t *       c    = s.codes;
    uint16_t *      sc   = s.scales;
    const size_t    Nn   = (size_t) N;
    const size_t    G    = (size_t) groups;
    q.parallel_for(sycl::range<2>((size_t) E * Nn, G), [=](sycl::id<2> id) {
        const size_t    en = id[0];
        const size_t    g  = id[1];
        const size_t    e  = en / Nn;
        const size_t    n  = en - e * Nn;
        const uint8_t * b  = w + e * nb2 + n * nb1 + g * MD_BLOCK;
        sc[(e * G + g) * Nn + n] = (uint16_t) ((uint16_t) b[0] | ((uint16_t) b[1] << 8));
        uint8_t * o = c + en * kq + g * (MD_QK / 4);
        for (int i = 0; i < MD_QK / 4; ++i) {
            o[i] = b[sizeof(ggml_half) + i];
        }
    });
    g_split_bytes += bytes;
    it = g_split.emplace(src0->data, s).first;
    static bool first = true;
    if (md_dbg() || first) {
        first = false;
        fprintf(stderr, "[SYCL-MMID-DNN] second copy of %s: %lld experts, %lld x %lld, %zu MB (%zu tensors, %zu MB so far)\n",
                src0->name, (long long) E, (long long) N, (long long) K, bytes >> 20, g_split.size(), g_split_bytes >> 20);
    }
    return &it->second;
}

// swish_mul: the result goes through x * sigmoid(x) and is multiplied by a second grouped tensor of its
// shape (execute argument DNNL_ARG_ATTR_MULTIPLE_POST_OP(1) | DNNL_ARG_SRC_1), as OpenVINO's plugin does
// for the gate call: gate and up become silu(gate) * up without another pass.
md_prim & md_get_prim(const dnnl::engine & eng, int64_t rows, int64_t E, int64_t N, int64_t K, bool dst_f32,
                      bool swish_mul = false) {
    const auto key = std::make_tuple(rows, E, N, K, dst_f32, swish_mul);
    auto       it  = g_prims.find(key);
    if (it != g_prims.end()) {
        return it->second;
    }
    dnnl::primitive_attr attr;
    attr.set_fpmath_mode(dnnl::fpmath_mode::f16, true);
    attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1) | (1 << 2), {MD_QK, 1}, dt::f16);
    attr.set_host_zero_point(DNNL_ARG_WEIGHTS, dt::u8);
    md_prim p;
    p.src_md   = dnnl::memory::desc::grouped({rows, K}, dt::f16, 0, E, dt::s32);
    p.dst_md   = dnnl::memory::desc::grouped({rows, N}, dst_f32 ? dt::f32 : dt::f16, 0, E, dt::s32);
    if (swish_mul) {
        dnnl::post_ops po;
        po.append_eltwise(dnnl::algorithm::eltwise_swish, 1.0f, 0.0f);
        po.append_binary(dnnl::algorithm::binary_mul, p.dst_md);
        attr.set_post_ops(po);
    }
    p.w_md     = dnnl::memory::desc({E, K, N}, dt::u2, tag::acb);   // stored [E, N, K]
    p.scale_md = dnnl::memory::desc({E, K / MD_QK, N}, dt::f16, tag::abc);
    const dnnl::matmul::primitive_desc pd(eng, p.src_md, p.w_md, p.dst_md, attr);
    p.prim = dnnl::matmul(pd);
    if (md_dbg() || g_prims.empty()) {
        fprintf(stderr, "[SYCL-MMID-DNN] primitive %s: %lld rows, %lld experts, %lld -> %lld, results %s%s\n",
                pd.impl_info_str(), (long long) rows, (long long) E, (long long) K, (long long) N, dst_f32 ? "f32" : "f16",
                swish_mul ? ", with silu and multiply" : "");
    }
    return g_prims.emplace(key, std::move(p)).first->second;
}

bool md_is_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
}

std::vector<char>             g_ids_host;
std::vector<mmid_row_mapping> g_map_host;
bool                          g_chain_failed = false;
uint64_t                      g_chain_calls  = 0;

} // namespace

bool ggml_sycl_q2_split_enabled() {
    static const bool on = [] {
        const char * fast = getenv("GGML_SYCL_Q2_0_FAST");   // the split kernels are variants of that one
        return ggml_sycl_mmid_dnn_enabled() && md_env("GGML_SYCL_Q2_0_SPLIT", 0) != 0 && fast != nullptr &&
               atoi(fast) != 0;
    }();
    return on;
}

const uint16_t * ggml_sycl_q2_split(ggml_backend_sycl_context & ctx, const ggml_tensor * src0) {
    if (!ggml_sycl_q2_split_enabled()) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    const md_split * s = md_inplace_get(*ctx.stream(), src0);
    return s != nullptr ? s->scales : nullptr;
}

void ggml_sycl_q2_split_forget(const void * data) {
    if (!ggml_sycl_q2_split_enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    g_inplace.erase(data);
}

void ggml_sycl_q2_split_fatal(ggml_backend_sycl_context & ctx, const char * what) {
    // nothing may be left queued on the GPU when the process dies (4 Dec: that blocked the service)
    try {
        ctx.stream()->wait();
    } catch (...) {
    }
    fprintf(stderr, "[SYCL-MMID-DNN] expert tensor re-sorted in place (GGML_SYCL_Q2_0_SPLIT), but %s\n", what);
    fflush(stderr);
    abort();
}

bool ggml_sycl_mmid_dnn_chain_enabled() {
    static const bool on = ggml_sycl_mmid_dnn_enabled() && md_env("GGML_SYCL_MMID_DNN_CHAIN", 0) != 0;
    return on;
}

int ggml_sycl_mmid_dnn_chain(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int64_t min_tokens = md_env("GGML_SYCL_MMID_DNN_CHAIN_MIN_TOKENS", 16);
    const auto next = [&](int j) {
        for (++j; j < cgraph->n_nodes && md_is_noop(cgraph->nodes[j]); ++j) {
        }
        return j;
    };
    // the pattern: two MUL_MAT_ID over the same rows and experts, their GLU, the MUL_MAT_ID of that
    const int i2 = next(i), i3 = next(i2), i4 = next(i3);
    if (i4 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * m1   = cgraph->nodes[i];
    const ggml_tensor * m2   = cgraph->nodes[i2];
    const ggml_tensor * glu  = cgraph->nodes[i3];
    ggml_tensor *       down = cgraph->nodes[i4];
    if (m1->op != GGML_OP_MUL_MAT_ID || m2->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
        down->op != GGML_OP_MUL_MAT_ID || ggml_get_op_params_i32(glu, 0) != (int32_t) GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(glu, 1) != 0 || glu->src[1] == nullptr || down->src[1] != glu) {
        return 0;
    }
    const ggml_tensor * gate = glu->src[0];   // silu(gate) * up
    const ggml_tensor * up   = glu->src[1];
    if (!((gate == m1 && up == m2) || (gate == m2 && up == m1))) {
        return 0;
    }
    const ggml_tensor * x   = m1->src[1];
    const ggml_tensor * ids = m1->src[2];
    const ggml_tensor * x2  = m2->src[1];
    if (m2->src[2] != ids || down->src[2] != ids || x2->data != x->data || !ggml_are_same_shape(x, x2) ||
        x2->nb[2] != x->nb[2]) {
        return 0;
    }
    // nothing else may read the three intermediate results: they are never written
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i2) != 1 ||
        ggml_node_get_use_count(cgraph, i3) != 1 ||
        ((m1->flags | m2->flags | glu->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * w_down = down->src[0];
    const int64_t K = x->ne[0], T = x->ne[2], n_ids = ids->ne[0];
    const int64_t I = w_up->ne[1], E = w_up->ne[2], N = w_down->ne[1];
    const int64_t rows = T * n_ids;
    if (!md_weights_ok(w_up) || !md_weights_ok(w_gate) || !md_weights_ok(w_down) || !ggml_are_same_shape(w_up, w_gate) ||
        w_up->ne[0] != K || w_down->ne[0] != I || w_down->ne[2] != E || I % MD_QK != 0) {
        return 0;
    }
    if (x->type != GGML_TYPE_F32 || x->ne[1] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) || T < min_tokens ||
        ids->type != GGML_TYPE_I32 || ids->ne[1] != T || rows > INT32_MAX || down->type != GGML_TYPE_F32 ||
        down->ne[0] != N || down->ne[1] != n_ids || down->ne[2] != T || down->nb[0] != sizeof(float) ||
        up->ne[0] != I || up->ne[1] != n_ids || up->ne[2] != T || !ggml_are_same_shape(up, gate)) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_failed || g_chain_failed) {
        return 0;
    }
    const queue_ptr stream = ctx.stream();
    try {
        const auto       t_begin = std::chrono::steady_clock::now();
        const md_split * s_up   = md_get_split(*stream, w_up, E, I, K);
        const md_split * s_gate = s_up != nullptr ? md_get_split(*stream, w_gate, E, I, K) : nullptr;
        const md_split * s_down = s_gate != nullptr ? md_get_split(*stream, w_down, E, N, I) : nullptr;
        if (s_down == nullptr) {
            return 0;   // no second copy for this layer: the single calls decide for themselves
        }
        const dnnl::engine eng    = ctx.engine_dnnl(stream);
        md_prim &          p_up   = md_get_prim(eng, rows, E, I, K, false);
        md_prim &          p_gate = md_get_prim(eng, rows, E, I, K, false, true);
        md_prim &          p_down = md_get_prim(eng, rows, E, N, I, false);

        // the routing on the host. The wait also frees the host buffers of the call before.
        g_ids_host.resize(ggml_nbytes(ids));
        stream->memcpy(g_ids_host.data(), ids->data, g_ids_host.size()).wait();
        std::vector<int32_t> count((size_t) E, 0);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t k = 0; k < n_ids; ++k) {
                const int32_t e = *(const int32_t *) (g_ids_host.data() + t * ids->nb[1] + k * ids->nb[0]);
                GGML_ASSERT(e >= 0 && e < E);
                count[(size_t) e]++;
            }
        }
        g_offsets_host.resize((size_t) E);
        std::vector<int32_t> next_row((size_t) E);
        int32_t              max_group = 0, sum = 0;
        for (int64_t e = 0; e < E; ++e) {
            next_row[(size_t) e] = sum;
            sum += count[(size_t) e];
            g_offsets_host[(size_t) e] = sum;
            max_group = std::max(max_group, count[(size_t) e]);
        }
        g_map_host.resize((size_t) rows);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t k = 0; k < n_ids; ++k) {
                const int32_t e = *(const int32_t *) (g_ids_host.data() + t * ids->nb[1] + k * ids->nb[0]);
                g_map_host[(size_t) next_row[(size_t) e]++] = {(int32_t) k, (int32_t) t};
            }
        }

        // GGML_SYCL_MMID_DNN_CHAIN_GUARD=N (for looking only): on the first N blocks every buffer of the block
        // gets 64 guard rows in front of and behind its rows, filled with NaN (the offsets 16 entries with
        // the row count). A kernel that reads outside its rows then shows as NaN in the result, one that
        // writes outside as a changed guard; and every matmul runs twice and the two results are compared.
        static const long guard_calls = md_env("GGML_SYCL_MMID_DNN_CHAIN_GUARD", 0);
        const bool        guard       = (long) g_chain_calls < guard_calls;
        const size_t      GR          = guard ? 64 : 0;
        const size_t      GO          = guard ? 16 : 0;
        const uint16_t    NAN16       = 0x7e00;

        ggml_sycl_pool_alloc<mmid_row_mapping> map_dev(ctx.pool(), (size_t) rows);
        ggml_sycl_pool_alloc<int32_t>          offs_a(ctx.pool(), (size_t) E + 2 * GO);
        ggml_sycl_pool_alloc<sycl::half>       x16_a(ctx.pool(), ((size_t) rows + 2 * GR) * K);
        ggml_sycl_pool_alloc<sycl::half>       u16_a(ctx.pool(), ((size_t) rows + 2 * GR) * I);
        ggml_sycl_pool_alloc<sycl::half>       h16_a(ctx.pool(), ((size_t) rows + 2 * GR) * I);
        ggml_sycl_pool_alloc<sycl::half>       y16_a(ctx.pool(), ((size_t) rows + 2 * GR) * N);
        int32_t * const    offs = offs_a.get() + GO;
        sycl::half * const x16  = x16_a.get() + GR * K;
        sycl::half * const u16  = u16_a.get() + GR * I;
        sycl::half * const h16  = h16_a.get() + GR * I;
        sycl::half * const y16  = y16_a.get() + GR * N;
        if (guard) {
            stream->fill<int32_t>(offs_a.get(), (int32_t) rows, (size_t) E + 2 * GO);
            stream->fill<uint16_t>((uint16_t *) x16_a.get(), NAN16, ((size_t) rows + 2 * GR) * K);
            stream->fill<uint16_t>((uint16_t *) u16_a.get(), NAN16, ((size_t) rows + 2 * GR) * I);
            stream->fill<uint16_t>((uint16_t *) h16_a.get(), NAN16, ((size_t) rows + 2 * GR) * I);
            stream->fill<uint16_t>((uint16_t *) y16_a.get(), NAN16, ((size_t) rows + 2 * GR) * N);
        }
        stream->memcpy(map_dev.get(), g_map_host.data(), (size_t) rows * sizeof(mmid_row_mapping));
        stream->memcpy(offs, g_offsets_host.data(), (size_t) E * sizeof(int32_t));

        // GGML_SYCL_MMID_DNN_CHAIN_TIME=N: the first N blocks wait for the queue after every step and print
        // what each took (the waits cost time themselves; for looking only)
        static const long timed_calls = md_env("GGML_SYCL_MMID_DNN_CHAIN_TIME", 0);
        const bool        timed       = (long) g_chain_calls < timed_calls;
        double            t_ms[5]     = {0, 0, 0, 0, 0};
        auto              t_last      = std::chrono::steady_clock::now();
        const auto        tick        = [&](int k) {
            if (timed) {
                stream->wait();
                const auto now = std::chrono::steady_clock::now();
                if (k >= 0) {
                    t_ms[k] = std::chrono::duration<double, std::milli>(now - t_last).count();
                }
                t_last = now;
            }
        };
        tick(-1);
        // from the start of the call: weights, primitives, routing on the host (with its wait for the
        // queue, so also what was queued before), buffers
        const double t_host = std::chrono::duration<double, std::milli>(t_last - t_begin).count();

        {   // every token's row once per expert it goes to, sorted by expert, as f16
            const char *             x_base = (const char *) x->data;
            const size_t             nb12   = x->nb[2];
            sycl::half *             xo     = x16;
            const mmid_row_mapping * map    = map_dev.get();
            const size_t             Kk     = (size_t) K;
            stream->parallel_for(sycl::range<2>((size_t) rows, Kk), [=](sycl::id<2> id) {
                const size_t  r = id[0];
                const float * s = (const float *) (x_base + (size_t) map[r].i2 * nb12);
                xo[r * Kk + id[1]] = (sycl::half) s[id[1]];
            });
        }

        const auto usm = dnnl::sycl_interop::memory_kind::usm;
        const auto grouped = [&](const dnnl::memory::desc & md, void * data) {
            return dnnl::sycl_interop::make_memory(md, eng, usm, std::vector<void *> {data, offs});
        };
        const auto plain = [&](const dnnl::memory::desc & md, void * data) {
            return dnnl::sycl_interop::make_memory(md, eng, usm, data);
        };
        dnnl::memory m_x = grouped(p_up.src_md, x16);
        dnnl::memory m_u = grouped(p_up.dst_md, u16);
        dnnl::memory m_h = grouped(p_gate.dst_md, h16);
        dnnl::memory m_y = grouped(p_down.dst_md, y16);
        dnnl::memory m_zp(dnnl::memory::desc::host_scalar(dt::u8), static_cast<uint8_t>(1));
        dnnl::memory m_hint(dnnl::memory::desc::host_scalar(dt::s32), max_group);
        dnnl::stream strm = ctx.stream_dnnl(stream);
        tick(0);
        p_up.prim.execute(strm, {{DNNL_ARG_SRC, m_x},
                                 {DNNL_ARG_WEIGHTS, plain(p_up.w_md, s_up->codes)},
                                 {DNNL_ARG_DST, m_u},
                                 {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, plain(p_up.scale_md, s_up->scales)},
                                 {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, m_zp},
                                 {DNNL_ARG_HINT_MAX_GROUP_SIZE, m_hint}});
        tick(1);
        // silu(gate) * up in a kernel of ours behind a plain gate call (default): the numbers of the single
        // calls. GGML_SYCL_MMID_DNN_CHAIN_GLU=0: as post-ops of the gate call, as OpenVINO's plugin does; that
        // saves 0.5 ms per block at 2,048 tokens, but its results moved the output probabilities more than
        // any other variant on 4 Dec, although every value checked was right to f16 precision.
        static const bool own_glu = md_env("GGML_SYCL_MMID_DNN_CHAIN_GLU", 1) != 0;
        const auto gate_plain = [&](dnnl::memory & dst) {   // p_up is the plain primitive of this shape
            p_up.prim.execute(strm, {{DNNL_ARG_SRC, m_x},
                                     {DNNL_ARG_WEIGHTS, plain(p_up.w_md, s_gate->codes)},
                                     {DNNL_ARG_DST, dst},
                                     {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, plain(p_up.scale_md, s_gate->scales)},
                                     {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, m_zp},
                                     {DNNL_ARG_HINT_MAX_GROUP_SIZE, m_hint}});
        };
        if (own_glu) {
            gate_plain(m_h);
            sycl::half *       hh = h16;
            const sycl::half * uu = u16;
            stream->parallel_for(sycl::range<1>((size_t) rows * (size_t) I), [=](sycl::id<1> id) {
                const float g = (float) hh[id];
                hh[id] = (sycl::half) (g / (1.0f + sycl::exp(-g)) * (float) uu[id]);
            });
        } else {
            p_gate.prim.execute(strm, {{DNNL_ARG_SRC, m_x},
                                       {DNNL_ARG_WEIGHTS, plain(p_gate.w_md, s_gate->codes)},
                                       {DNNL_ARG_DST, m_h},
                                       {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, plain(p_gate.scale_md, s_gate->scales)},
                                       {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, m_zp},
                                       {DNNL_ARG_HINT_MAX_GROUP_SIZE, m_hint},
                                       {DNNL_ARG_ATTR_MULTIPLE_POST_OP(1) | DNNL_ARG_SRC_1, m_u}});
        }
        tick(2);
        // GGML_SYCL_MMID_DNN_CHAIN_CHECK=N: on the first N blocks, silu(gate) * up as it goes into the down
        // call against the same from a plain gate call, computed on the host (slow, for checking only)
        static const long check_calls = md_env("GGML_SYCL_MMID_DNN_CHAIN_CHECK", 0);
        if ((long) g_chain_calls < check_calls) {
            const size_t                     n = (size_t) rows * (size_t) I;
            ggml_sycl_pool_alloc<sycl::half> g16(ctx.pool(), n);
            dnnl::memory                     m_g = grouped(p_up.dst_md, g16.get());
            gate_plain(m_g);
            std::vector<uint16_t> hu(n), hg(n), hh(n);
            stream->memcpy(hu.data(), u16, n * sizeof(uint16_t));
            stream->memcpy(hg.data(), g16.get(), n * sizeof(uint16_t));
            stream->memcpy(hh.data(), h16, n * sizeof(uint16_t)).wait();
            double se = 0.0, ss = 0.0, se_noact = 0.0, se_nomul = 0.0, worst = 0.0;
            size_t worst_at = 0, n_bad = 0, n_nan = 0;
            for (size_t k = 0; k < n; ++k) {
                const double u = ggml_fp16_to_fp32(hu[k]), g = ggml_fp16_to_fp32(hg[k]), h = ggml_fp16_to_fp32(hh[k]);
                const double silu = g / (1.0 + std::exp(-g));
                const double ref  = silu * u;
                if (!(h == h) || !(ref == ref)) {
                    n_nan++;
                    continue;
                }
                const double d = std::fabs(h - ref);
                se       += d * d;
                ss       += ref * ref;
                se_noact += (h - g * u) * (h - g * u);
                se_nomul += (h - silu) * (h - silu);
                n_bad    += d > 0.02 + 0.02 * std::fabs(ref);
                if (d > worst) {
                    worst    = d;
                    worst_at = k;
                }
            }
            const size_t  wr = worst_at / (size_t) I;
            const int64_t we = std::min<int64_t>(E - 1, std::upper_bound(g_offsets_host.begin(), g_offsets_host.end(), (int32_t) wr) -
                                                                g_offsets_host.begin());
            fprintf(stderr, "[SYCL-MMID-DNN] chain check (%s): %lld tokens, %zu values: NMSE %.3g (without silu %.3g, without multiply %.3g), "
                    "%zu off by more than 2 %%, %zu not finite, worst %.4g at row %zu (expert %lld, its row %lld of %d), column %zu\n",
                    own_glu ? "own kernel" : "post-ops", (long long) T, n, ss > 0 ? se / ss : se, ss > 0 ? se_noact / ss : se_noact,
                    ss > 0 ? se_nomul / ss : se_nomul, n_bad, n_nan, worst, wr, (long long) we,
                    (long long) wr - (we > 0 ? g_offsets_host[(size_t) we - 1] : 0),
                    (int) (g_offsets_host[(size_t) we] - (we > 0 ? g_offsets_host[(size_t) we - 1] : 0)), worst_at % (size_t) I);
        }
        tick(-1);
        p_down.prim.execute(strm, {{DNNL_ARG_SRC, m_h},
                                   {DNNL_ARG_WEIGHTS, plain(p_down.w_md, s_down->codes)},
                                   {DNNL_ARG_DST, m_y},
                                   {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, plain(p_down.scale_md, s_down->scales)},
                                   {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, m_zp},
                                   {DNNL_ARG_HINT_MAX_GROUP_SIZE, m_hint}});
        tick(3);
        if (guard) {
            const size_t nI = (size_t) rows * (size_t) I, nN = (size_t) rows * (size_t) N;
            ggml_sycl_pool_alloc<sycl::half> r1(ctx.pool(), nI), r2(ctx.pool(), nI), r3(ctx.pool(), nI), r4(ctx.pool(), nN);
            dnnl::memory m_r1 = grouped(p_up.dst_md, r1.get()), m_r2 = grouped(p_up.dst_md, r2.get());
            dnnl::memory m_r3 = grouped(p_up.dst_md, r3.get()), m_r4 = grouped(p_down.dst_md, r4.get());
            const auto run = [&](md_prim & p, const md_split * s, dnnl::memory & src, dnnl::memory & dst) {
                p.prim.execute(strm, {{DNNL_ARG_SRC, src},
                                      {DNNL_ARG_WEIGHTS, plain(p.w_md, s->codes)},
                                      {DNNL_ARG_DST, dst},
                                      {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, plain(p.scale_md, s->scales)},
                                      {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, m_zp},
                                      {DNNL_ARG_HINT_MAX_GROUP_SIZE, m_hint}});
            };
            run(p_up, s_up, m_x, m_r1);       // up again: against u16
            run(p_up, s_gate, m_x, m_r2);     // gate without post-ops, twice: against each other
            run(p_up, s_gate, m_x, m_r3);
            run(p_down, s_down, m_h, m_r4);   // down again: against y16
            std::vector<uint16_t> ha, hb;
            // two results of the same call: values and rows that differ, where the first such row lies
            const auto same = [&](const char * what, const void * a, const void * b, size_t cols) {
                const size_t n = (size_t) rows * cols;
                ha.resize(n);
                hb.resize(n);
                stream->memcpy(ha.data(), a, n * sizeof(uint16_t));
                stream->memcpy(hb.data(), b, n * sizeof(uint16_t)).wait();
                size_t  diff = 0, diff_rows = 0, nan = 0;
                int64_t first = -1;
                double  worst = 0.0;
                for (size_t r = 0; r < (size_t) rows; ++r) {
                    size_t d = 0;
                    for (size_t c = 0; c < cols; ++c) {
                        const uint16_t va = ha[r * cols + c], vb = hb[r * cols + c];
                        nan += (va & 0x7c00) == 0x7c00;
                        if (va != vb) {
                            d++;
                            worst = std::max(worst, (double) std::fabs(ggml_fp16_to_fp32(va) - ggml_fp16_to_fp32(vb)));
                        }
                    }
                    diff      += d;
                    diff_rows += d != 0;
                    if (d != 0 && first < 0) {
                        first = (int64_t) r;
                    }
                }
                char where[96] = "";
                if (first >= 0) {
                    const int64_t e = std::min<int64_t>(E - 1, std::upper_bound(g_offsets_host.begin(), g_offsets_host.end(), (int32_t) first) -
                                                                   g_offsets_host.begin());
                    const int32_t b0 = e > 0 ? g_offsets_host[(size_t) e - 1] : 0;
                    snprintf(where, sizeof(where), ", first row %lld (expert %lld, its row %lld of %d), largest %.4g", (long long) first,
                             (long long) e, (long long) first - b0, (int) (g_offsets_host[(size_t) e] - b0), worst);
                }
                fprintf(stderr, "[SYCL-MMID-DNN] chain repeat %s: %lld tokens, %zu values in %zu of %lld rows differ, %zu not finite%s\n", what,
                        (long long) T, diff, diff_rows, (long long) rows, nan, where);
            };
            same("up", u16, r1.get(), (size_t) I);
            same("gate", r2.get(), r3.get(), (size_t) I);
            same("down", y16, r4.get(), (size_t) N);
            // the guard rows of the three results: still NaN?
            const auto touched = [&](const sycl::half * all, size_t cols) {
                const size_t n = GR * cols;
                ha.resize(2 * n);
                stream->memcpy(ha.data(), all, n * sizeof(uint16_t));
                stream->memcpy(ha.data() + n, all + (GR + (size_t) rows) * cols, n * sizeof(uint16_t)).wait();
                size_t k = 0;
                for (const uint16_t v : ha) {
                    k += v != NAN16;
                }
                return k;
            };
            const size_t tu = touched(u16_a.get(), (size_t) I), th = touched(h16_a.get(), (size_t) I), ty = touched(y16_a.get(), (size_t) N);
            fprintf(stderr, "[SYCL-MMID-DNN] chain guard: %lld tokens, guard values overwritten: up %zu, gate %zu, down %zu\n", (long long) T, tu, th, ty);
            tick(-1);
        }

        {   // the down results to their place, as f32; the first write to a tensor of the graph
            char *                   dst_base = (char *) down->data;
            const size_t             nb1      = down->nb[1];
            const size_t             nb2      = down->nb[2];
            const sycl::half *       yy       = y16;
            const mmid_row_mapping * map      = map_dev.get();
            const size_t             Nn       = (size_t) N;
            stream->parallel_for(sycl::range<2>((size_t) rows, Nn), [=](sycl::id<2> id) {
                const size_t r = id[0];
                float *      d = (float *) (dst_base + (size_t) map[r].i1 * nb1 + (size_t) map[r].i2 * nb2);
                d[id[1]] = (float) yy[r * Nn + id[1]];
            });
        }
        tick(4);
        if (timed) {
            int used = 0;
            for (int64_t e = 0; e < E; ++e) {
                used += count[(size_t) e] != 0;
            }
            fprintf(stderr, "[SYCL-MMID-DNN] chain time: %lld tokens, %d experts used, largest group %d: before %.2f, gather %.2f, up %.2f, "
                    "gate %.2f, down %.2f, scatter %.2f ms\n", (long long) T, used, (int) max_group, t_host, t_ms[0], t_ms[1], t_ms[2],
                    t_ms[3], t_ms[4]);
        }
        if (g_chain_calls++ == 0 || md_dbg()) {
            fprintf(stderr, "[SYCL-MMID-DNN] chain: %lld tokens, %lld rows, %lld -> %lld -> %lld, largest group %d (call %llu)\n",
                    (long long) T, (long long) rows, (long long) K, (long long) I, (long long) N, (int) max_group,
                    (unsigned long long) g_chain_calls);
        }
        return i4 - i;
    } catch (const dnnl::error & e) {
        // thrown before the scatter: no tensor of the graph was written, the single nodes run as usual
        fprintf(stderr, "[SYCL-MMID-DNN] chain: oneDNN refused (%s, status %d), chain switched off\n", e.what(), (int) e.status);
        g_chain_failed = true;
        return 0;
    }
}

bool ggml_sycl_mmid_dnn(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                        ggml_tensor * dst, const mmid_row_mapping * dev_row_mapping,
                        const int64_t * expert_row_offsets, int64_t n_as, int64_t n_routed_rows) {
    static const int64_t min_rows = md_env("GGML_SYCL_MMID_DNN_MIN_ROWS", 0);
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t E = src0->ne[2];
    if (src0->type != GGML_TYPE_Q2_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        E != n_as || K % MD_QK != 0 || N % 4 != 0 || n_routed_rows < min_rows || n_routed_rows > INT32_MAX ||
        src0->nb[1] != (size_t) (K / MD_QK) * MD_BLOCK || src0->nb[2] != src0->nb[1] * (size_t) N ||
        src1->ne[0] != K || dst->ne[0] != N) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_failed) {
        return false;
    }
    const queue_ptr stream = ctx.stream();
    try {
        const md_split * split = md_get_split(*stream, src0, E, N, K);
        if (split == nullptr) {
            return false;
        }
        const bool         dst_f32 = md_dst_f32();
        const dnnl::engine eng     = ctx.engine_dnnl(stream);
        md_prim &          p       = md_get_prim(eng, n_routed_rows, E, N, K, dst_f32);

        ggml_sycl_pool_alloc<sycl::half> x16(ctx.pool(), (size_t) n_routed_rows * K);
        ggml_sycl_pool_alloc<char>       y(ctx.pool(), (size_t) n_routed_rows * N * (dst_f32 ? sizeof(float) : sizeof(sycl::half)));
        ggml_sycl_pool_alloc<int32_t>    offs(ctx.pool(), (size_t) E);

        // the kernel's routing: where each expert's rows end
        g_offsets_host.resize((size_t) E);
        int32_t max_group = 0;
        for (int64_t e = 0; e < E; ++e) {
            g_offsets_host[(size_t) e] = (int32_t) expert_row_offsets[e + 1];
            max_group = std::max(max_group, (int32_t) (expert_row_offsets[e + 1] - expert_row_offsets[e]));
        }
        stream->memcpy(offs.get(), g_offsets_host.data(), (size_t) E * sizeof(int32_t));

        // GGML_SYCL_MMID_DNN_SKIP (measurement only, results are wrong): 1 no gather, 2 no matmul, 4 no scatter
        static const long skip = md_env("GGML_SYCL_MMID_DNN_SKIP", 0);
        // GGML_SYCL_MMID_DNN_CHUNK=1|4|16: values per work item in gather and scatter (default 1)
        static const long chunk = [] {
            const long c = md_env("GGML_SYCL_MMID_DNN_CHUNK", 1);
            return c == 4 || c == 16 ? c : 1;
        }();

        // the routed rows, sorted by expert, as f16
        // The caller made sure a token has one row for all its experts or one per expert.
        if (!(skip & 1)) {
            const char *             src1_base = (const char *) src1->data;
            const bool               one_row   = src1->ne[1] == 1;
            const size_t             nb11      = src1->nb[1];
            const size_t             nb12      = src1->nb[2];
            sycl::half *             x         = x16.get();
            const mmid_row_mapping * map       = dev_row_mapping;
            const size_t             Kk        = (size_t) K;
            const size_t             W         = (size_t) chunk;
            stream->parallel_for(sycl::range<2>((size_t) n_routed_rows, Kk / W), [=](sycl::id<2> id) {
                const size_t           r = id[0];
                const size_t           c = id[1] * W;
                const mmid_row_mapping m = map[r];
                const float * s = (const float *) (src1_base + (one_row ? 0 : (size_t) m.i1 * nb11) + (size_t) m.i2 * nb12) + c;
                sycl::half *  o = x + r * Kk + c;
                for (size_t i = 0; i < W; ++i) {
                    o[i] = (sycl::half) s[i];
                }
            });
        }

        const auto usm = dnnl::sycl_interop::memory_kind::usm;
        dnnl::memory m_src = dnnl::sycl_interop::make_memory(p.src_md, eng, usm, std::vector<void *> {x16.get(), offs.get()});
        dnnl::memory m_dst = dnnl::sycl_interop::make_memory(p.dst_md, eng, usm, std::vector<void *> {y.get(), offs.get()});
        dnnl::memory m_w   = dnnl::sycl_interop::make_memory(p.w_md, eng, usm, (void *) split->codes);
        dnnl::memory m_sc  = dnnl::sycl_interop::make_memory(p.scale_md, eng, usm, (void *) split->scales);
        dnnl::memory m_zp(dnnl::memory::desc::host_scalar(dt::u8), static_cast<uint8_t>(1));   // code 1 is zero
        dnnl::memory m_hint(dnnl::memory::desc::host_scalar(dt::s32), max_group);
        if (!(skip & 2)) {
            p.prim.execute(ctx.stream_dnnl(stream),
                           {{DNNL_ARG_SRC, m_src},
                            {DNNL_ARG_WEIGHTS, m_w},
                            {DNNL_ARG_DST, m_dst},
                            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, m_sc},
                            {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, m_zp},
                            {DNNL_ARG_HINT_MAX_GROUP_SIZE, m_hint}});
        }

        // every result row to its place in dst, as f32
        if (!(skip & 4)) {
            char *                   dst_base = (char *) dst->data;
            const size_t             nb1      = dst->nb[1];
            const size_t             nb2      = dst->nb[2];
            const char *             yy       = y.get();
            const mmid_row_mapping * map      = dev_row_mapping;
            const size_t             Nn       = (size_t) N;
            const size_t             W        = N % chunk == 0 ? (size_t) chunk : 1;
            stream->parallel_for(sycl::range<2>((size_t) n_routed_rows, Nn / W), [=](sycl::id<2> id) {
                const size_t           r = id[0];
                const size_t           c = id[1] * W;
                const mmid_row_mapping m = map[r];
                float *                d = (float *) (dst_base + (size_t) m.i1 * nb1 + (size_t) m.i2 * nb2) + c;
                if (dst_f32) {
                    const float * s = (const float *) yy + r * Nn + c;
                    for (size_t i = 0; i < W; ++i) {
                        d[i] = s[i];
                    }
                } else {
                    const sycl::half * s = (const sycl::half *) yy + r * Nn + c;
                    for (size_t i = 0; i < W; ++i) {
                        d[i] = (float) s[i];
                    }
                }
            });
        }
        return true;
    } catch (const dnnl::error & e) {
        // nothing of this call ran if the primitive could not be made; after that point errors are fatal
        fprintf(stderr, "[SYCL-MMID-DNN] oneDNN refused (%s, status %d): back to the fork's path\n", e.what(), (int) e.status);
        g_failed = true;
        return false;
    }
}

#else

bool ggml_sycl_q2_split_enabled() {
    return false;
}

const uint16_t * ggml_sycl_q2_split(ggml_backend_sycl_context &, const ggml_tensor *) {
    return nullptr;
}

void ggml_sycl_q2_split_forget(const void *) {
}

void ggml_sycl_q2_split_fatal(ggml_backend_sycl_context &, const char * what) {
    fprintf(stderr, "[SYCL-MMID-DNN] %s\n", what);
    abort();
}

bool ggml_sycl_mmid_dnn_chain_enabled() {
    return false;
}

int ggml_sycl_mmid_dnn_chain(ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

bool ggml_sycl_mmid_dnn(ggml_backend_sycl_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
                        const mmid_row_mapping *, const int64_t *, int64_t, int64_t) {
    static bool warned = false;
    if (!warned) {
        warned = true;
        fprintf(stderr, "[SYCL-MMID-DNN] this build's oneDNN has no grouped memory: the switch does nothing\n");
    }
    return false;
}

#endif
