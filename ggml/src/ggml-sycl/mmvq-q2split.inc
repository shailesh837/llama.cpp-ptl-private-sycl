// Included at the end of mmvq.cpp (4 Dec 2026, experiment): the Q2_0 expert kernels for expert tensors
// that GGML_SYCL_Q2_0_SPLIT=1 re-sorted in place into the layout of oneDNN's grouped matmul (mmid-dnn.hpp):
//   codes   [E][N][K / 4] bytes    2 bits per weight, low bits first, the qs bytes of the blocks in order
//   scales  [E][K / 64][N] f16     the d of block g of row n of expert e at (e * K / 64 + g) * N + n
// Same arithmetic, same order of the terms as the kernels above (q2v2_pair_dot); only the loads differ:
// a block pair is 8 aligned dwords of codes and two scales that lie N values apart.

// q: the 128 weights of a block pair (16 per dword), d0 / d1: the scales of its two blocks
static __dpct_inline__ float q2v2s_pair_dot(const uint32_t * __restrict__ q, const float d0, const float d1,
                                            const int8_t * __restrict__ aq, const sycl::half2 * __restrict__ ads) {
    const sycl::int4 * a4  = reinterpret_cast<const sycl::int4 *>(aq);
    float              sum = 0.0f;
#pragma unroll
    for (int hb = 0; hb < 4; ++hb) {               // the four q8_1 blocks of 32 weights
        int s = q2v2_dot16(q[2 * hb], a4[2 * hb], 0);
        s     = q2v2_dot16(q[2 * hb + 1], a4[2 * hb + 1], s);
        const sycl::float2 ds = ads[hb].convert<float, sycl::rounding_mode::automatic>();
        sum += (hb < 2 ? d0 : d1) * (s * ds.x() - ds.y());   // (q - 1) * a = q * a - a
    }
    return sum;
}

template <int LPR>
static void mul_mat_vec_q2v2s_moe(const void * __restrict__ codes_base, const uint16_t * __restrict__ scales_base,
                                  const void * __restrict__ vy_base, float * __restrict__ dst_base,
                                  const int32_t * __restrict__ ids_dev, const int ncols, const int nrows,
                                  const size_t dst_row_stride, const size_t src1_row_stride,
                                  const sycl::nd_item<3> & it) {
    constexpr int RPS        = WARP_SIZE / LPR;   // rows per sub-group
    const int     expert_idx = it.get_group(1);
    const int     i02        = ids_dev[expert_idx];

    const int    bpr = ncols / QK2_0;
    const int    ppr = bpr / 2;
    const size_t cpr = (size_t) ncols / 4;        // code bytes per row

    const uint8_t *  vx  = (const uint8_t *) codes_base + (size_t) i02 * (size_t) nrows * cpr;
    const uint16_t * sc  = scales_base + (size_t) i02 * (size_t) bpr * (size_t) nrows;
    const int8_t *   vy  = (const int8_t *) vy_base + (size_t) expert_idx * src1_row_stride;
    float *          dst = (float *) ((char *) dst_base + (size_t) expert_idx * dst_row_stride);

    const auto sg   = it.get_sub_group();
    const int  lane = sg.get_local_linear_id();
    const int  sgid = it.get_group(2) * sg.get_group_linear_range() + sg.get_group_linear_id();
    const int  row  = sgid * RPS + lane / LPR;
    const int  l    = lane % LPR;

    const sycl::half2 * ds  = reinterpret_cast<const sycl::half2 *>(vy + ncols);   // SoA: [qs (ncols)][ds]
    float               sum = 0.0f;
    if (row < nrows) {
        const uint32_t * wrow = reinterpret_cast<const uint32_t *>(vx + (size_t) row * cpr);
        const uint16_t * srow = sc + row;
        for (int p = l; p < ppr; p += LPR) {
            uint32_t q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = wrow[8 * p + i];
            }
            const float d0 = (float) sycl::bit_cast<sycl::half>(srow[(size_t) (2 * p) * (size_t) nrows]);
            const float d1 = (float) sycl::bit_cast<sycl::half>(srow[(size_t) (2 * p + 1) * (size_t) nrows]);
            sum += q2v2s_pair_dot(q, d0, d1, vy + 128 * p, ds + 4 * p);
        }
    }
    // every lane takes part in the shuffles (no early return above)
#pragma unroll
    for (int mask = LPR / 2; mask > 0; mask >>= 1) {
        sum += dpct::permute_sub_group_by_xor(sg, sum, mask);
    }
    if (l == 0 && row < nrows) {
        dst[row] = sum;
    }
}

template <int LPR>
static void launch_mul_mat_vec_q2v2s_moe(const void * codes_base, const uint16_t * scales_base, const void * vy,
                                         const int32_t * ids_dev, float * dst_base, const int ncols, const int nrows,
                                         const int n_experts_used, const size_t dst_row_stride,
                                         const size_t src1_row_stride, dpct::queue_ptr stream) {
    constexpr int        NSG    = 4;   // sub-groups per work-group
    constexpr int        RPS    = WARP_SIZE / LPR;
    const int            groups = (nrows + RPS * NSG - 1) / (RPS * NSG);
    const sycl::range<3> block_nums(1, (unsigned) n_experts_used, (unsigned) groups);
    const sycl::range<3> block_dims(1, 1, NSG * WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q2v2s_moe<LPR>(codes_base, scales_base, vy, dst_base, ids_dev, ncols, nrows,
                                                        dst_row_stride, src1_row_stride, it);
                         });
    });
}

// As ggml_sycl_mul_mat_vec_q2_0_fast_id, for a re-sorted expert tensor: codes_base = the tensor's data,
// scales_base = its scales behind the codes. Caller checks: (ncols / QK2_0) even, codes 4-byte aligned.
void ggml_sycl_mul_mat_vec_q2_0_split_id(const void * codes_base, const uint16_t * scales_base, const void * vy,
                                         const int32_t * ids_dev, float * dst_base, int ncols, int nrows,
                                         int n_experts_used, size_t dst_row_stride, size_t src1_row_stride,
                                         dpct::queue_ptr stream) {
    const int ppr = ncols / QK2_0 / 2;
    int       lpr = 1;
    while (lpr * 2 <= WARP_SIZE && ppr % (lpr * 2) == 0 && ppr / (lpr * 2) >= 2) {
        lpr *= 2;
    }
#define Q2V2(L) launch_mul_mat_vec_q2v2s_moe<L>(codes_base, scales_base, vy, ids_dev, dst_base, ncols, nrows, \
                                                n_experts_used, dst_row_stride, src1_row_stride, stream)
    switch (lpr) {
        case 1:  Q2V2(1);  break;
        case 2:  Q2V2(2);  break;
        case 4:  Q2V2(4);  break;
        case 8:  Q2V2(8);  break;
        case 16: Q2V2(16); break;
        default: Q2V2(WARP_SIZE); break;
    }
#undef Q2V2
}

// The shared kernel (mul_mat_vec_q2v2_moe_shared) for a re-sorted expert tensor.
template <int LPR>
static void mul_mat_vec_q2v2s_moe_shared(const void * __restrict__ codes_base, const uint16_t * __restrict__ scales_base,
                                         const void * __restrict__ vy_base, float * __restrict__ dst_base,
                                         const int32_t * __restrict__ ids_dev, const int ncols, const int nrows,
                                         const int n_tokens, const int n_used, const size_t ids_stride_e,
                                         const size_t ids_stride_t, const size_t dst_stride_e,
                                         const size_t dst_stride_t, const size_t vy_stride_e,
                                         const size_t vy_stride_t, const sycl::nd_item<3> & it) {
    constexpr int RPS  = WARP_SIZE / LPR;   // rows per sub-group
    const int     slot = it.get_group(1);
    const int     t0   = slot / n_used;
    const int     e0   = slot - t0 * n_used;

    const char * ids = (const char *) ids_dev;
    const int    i02 = *(const int32_t *) (ids + (size_t) t0 * ids_stride_t + (size_t) e0 * ids_stride_e);

    // Uniform over the work-group: has an earlier token picked this expert?
    bool owner = true;
    for (int t = 0; t < t0; ++t) {
        for (int e = 0; e < n_used; ++e) {
            owner = owner && *(const int32_t *) (ids + (size_t) t * ids_stride_t + (size_t) e * ids_stride_e) != i02;
        }
    }
    if (!owner) {
        return;   // whole work-group
    }

    const int8_t * mvy[Q2V2_SHARED_MAX_TOKENS];
    float *        mdst[Q2V2_SHARED_MAX_TOKENS];
    bool           mok[Q2V2_SHARED_MAX_TOKENS];
#pragma unroll
    for (int m = 0; m < Q2V2_SHARED_MAX_TOKENS; ++m) {
        const int t     = t0 + m;
        int       e_hit = m == 0 ? e0 : -1;
        if (m > 0 && t < n_tokens) {
            for (int e = 0; e < n_used; ++e) {
                if (*(const int32_t *) (ids + (size_t) t * ids_stride_t + (size_t) e * ids_stride_e) == i02) {
                    e_hit = e;
                }
            }
        }
        mok[m] = e_hit >= 0;
        // an unused member points at member 0 and is never read or written
        const int tt = mok[m] ? t : t0;
        const int ee = mok[m] ? e_hit : e0;
        mvy[m]  = (const int8_t *) vy_base + (size_t) tt * vy_stride_t + (size_t) ee * vy_stride_e;
        mdst[m] = (float *) ((char *) dst_base + (size_t) tt * dst_stride_t + (size_t) ee * dst_stride_e);
    }

    const int    bpr = ncols / QK2_0;
    const int    ppr = bpr / 2;
    const size_t cpr = (size_t) ncols / 4;   // code bytes per row

    const uint8_t *  vx = (const uint8_t *) codes_base + (size_t) i02 * (size_t) nrows * cpr;
    const uint16_t * sc = scales_base + (size_t) i02 * (size_t) bpr * (size_t) nrows;

    const auto sg   = it.get_sub_group();
    const int  lane = sg.get_local_linear_id();
    const int  sgid = it.get_group(2) * sg.get_group_linear_range() + sg.get_group_linear_id();
    const int  row  = sgid * RPS + lane / LPR;
    const int  l    = lane % LPR;

    float sum[Q2V2_SHARED_MAX_TOKENS];
#pragma unroll
    for (int m = 0; m < Q2V2_SHARED_MAX_TOKENS; ++m) {
        sum[m] = 0.0f;
    }

    if (row < nrows) {
        const uint32_t * wrow = reinterpret_cast<const uint32_t *>(vx + (size_t) row * cpr);
        const uint16_t * srow = sc + row;
        for (int p = l; p < ppr; p += LPR) {
            uint32_t q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = wrow[8 * p + i];
            }
            const float d0 = (float) sycl::bit_cast<sycl::half>(srow[(size_t) (2 * p) * (size_t) nrows]);
            const float d1 = (float) sycl::bit_cast<sycl::half>(srow[(size_t) (2 * p + 1) * (size_t) nrows]);

            // per-pair partial sums, added to the lane sums after the pair, as in the kernel above
            float psum[Q2V2_SHARED_MAX_TOKENS];
#pragma unroll
            for (int m = 0; m < Q2V2_SHARED_MAX_TOKENS; ++m) {
                psum[m] = 0.0f;
            }

#pragma unroll
            for (int hb = 0; hb < 4; ++hb) {   // the four q8_1 blocks of 32 weights
                const uint32_t qa = q[2 * hb];
                const uint32_t qb = q[2 * hb + 1];
                const int      s0 = q2v2_spread(qa & 0xFFu);
                const int      s1 = q2v2_spread((qa >> 8) & 0xFFu);
                const int      s2 = q2v2_spread((qa >> 16) & 0xFFu);
                const int      s3 = q2v2_spread(qa >> 24);
                const int      s4 = q2v2_spread(qb & 0xFFu);
                const int      s5 = q2v2_spread((qb >> 8) & 0xFFu);
                const int      s6 = q2v2_spread((qb >> 16) & 0xFFu);
                const int      s7 = q2v2_spread(qb >> 24);
                const float    d  = hb < 2 ? d0 : d1;

#pragma unroll
                for (int m = 0; m < Q2V2_SHARED_MAX_TOKENS; ++m) {
                    if (mok[m]) {
                        const sycl::int4 * a4 = reinterpret_cast<const sycl::int4 *>(mvy[m] + 128 * p);
                        const sycl::int4   u0 = a4[2 * hb];
                        const sycl::int4   u1 = a4[2 * hb + 1];
                        int                s  = dpct::dp4a(s0, u0.x(), 0);
                        s                     = dpct::dp4a(s1, u0.y(), s);
                        s                     = dpct::dp4a(s2, u0.z(), s);
                        s                     = dpct::dp4a(s3, u0.w(), s);
                        s                     = dpct::dp4a(s4, u1.x(), s);
                        s                     = dpct::dp4a(s5, u1.y(), s);
                        s                     = dpct::dp4a(s6, u1.z(), s);
                        s                     = dpct::dp4a(s7, u1.w(), s);
                        const sycl::half2 * ads = reinterpret_cast<const sycl::half2 *>(mvy[m] + ncols) + 4 * p;
                        const sycl::float2  ds  = ads[hb].convert<float, sycl::rounding_mode::automatic>();
                        psum[m] += d * (s * ds.x() - ds.y());   // (q - 1) * a = q * a - a
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < Q2V2_SHARED_MAX_TOKENS; ++m) {
                sum[m] += psum[m];
            }
        }
    }

    // every lane of a serving work-group takes part in the shuffles
#pragma unroll
    for (int m = 0; m < Q2V2_SHARED_MAX_TOKENS; ++m) {
        if (mok[m]) {
            float v = sum[m];
#pragma unroll
            for (int mask = LPR / 2; mask > 0; mask >>= 1) {
                v += dpct::permute_sub_group_by_xor(sg, v, mask);
            }
            if (l == 0 && row < nrows) {
                mdst[m][row] = v;
            }
        }
    }
}

template <int LPR>
static void launch_mul_mat_vec_q2v2s_moe_shared(const void * codes_base, const uint16_t * scales_base, const void * vy,
                                                const int32_t * ids_dev, float * dst_base, const int ncols,
                                                const int nrows, const int n_tokens, const int n_used,
                                                const size_t ids_stride_e, const size_t ids_stride_t,
                                                const size_t dst_stride_e, const size_t dst_stride_t,
                                                const size_t vy_stride_e, const size_t vy_stride_t,
                                                dpct::queue_ptr stream) {
    constexpr int        NSG    = 4;   // sub-groups per work-group
    constexpr int        RPS    = WARP_SIZE / LPR;
    const int            groups = (nrows + RPS * NSG - 1) / (RPS * NSG);
    const sycl::range<3> block_nums(1, (unsigned) (n_tokens * n_used), (unsigned) groups);
    const sycl::range<3> block_dims(1, 1, NSG * WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q2v2s_moe_shared<LPR>(codes_base, scales_base, vy, dst_base, ids_dev, ncols,
                                                               nrows, n_tokens, n_used, ids_stride_e, ids_stride_t,
                                                               dst_stride_e, dst_stride_t, vy_stride_e, vy_stride_t,
                                                               it);
                         });
    });
}

// As ggml_sycl_mul_mat_vec_q2_0_shared_id, for a re-sorted expert tensor.
void ggml_sycl_mul_mat_vec_q2_0_split_shared_id(const void * codes_base, const uint16_t * scales_base, const void * vy,
                                                const int32_t * ids_dev, float * dst_base, int ncols, int nrows,
                                                int n_tokens, int n_used, size_t ids_stride_e, size_t ids_stride_t,
                                                size_t dst_stride_e, size_t dst_stride_t, size_t vy_stride_e,
                                                size_t vy_stride_t, dpct::queue_ptr stream) {
    GGML_ASSERT(n_tokens >= 1 && n_tokens <= Q2V2_SHARED_MAX_TOKENS);
    const int ppr = ncols / QK2_0 / 2;
    int       lpr = 1;
    while (lpr * 2 <= WARP_SIZE && ppr % (lpr * 2) == 0 && ppr / (lpr * 2) >= 2) {
        lpr *= 2;
    }
#define Q2V2S(L) launch_mul_mat_vec_q2v2s_moe_shared<L>(codes_base, scales_base, vy, ids_dev, dst_base, ncols, nrows, \
                                                       n_tokens, n_used, ids_stride_e, ids_stride_t, dst_stride_e, \
                                                       dst_stride_t, vy_stride_e, vy_stride_t, stream)
    switch (lpr) {
        case 1:  Q2V2S(1);  break;
        case 2:  Q2V2S(2);  break;
        case 4:  Q2V2S(4);  break;
        case 8:  Q2V2S(8);  break;
        case 16: Q2V2S(16); break;
        default: Q2V2S(WARP_SIZE); break;
    }
#undef Q2V2S
}
