#pragma once
#include "cutlass/cutlass.h"
#include <cuda_fp16.h>

template <
    typename scalar_t_,
    typename ArchTag,
    int kKeysPerBlock_,
    int kHeadDim_
>
struct DecodeAttentionKernel {
    using scalar_t = scalar_t_;
    using accum_t  = float;
    static constexpr int kKeysPerBlock = kKeysPerBlock_;
    static constexpr int kHeadDim      = kHeadDim_;

    struct Params {
        scalar_t* query_ptr;
        scalar_t* key_ptr;
        scalar_t* value_ptr;
        accum_t*  partial_o;
        accum_t*  partial_mi;
        accum_t*  partial_s;

        int num_batches, num_heads, num_keys, head_dim;
        accum_t scale;

        int q_strideB, q_strideH;
        int k_strideB, k_strideM, k_strideH;
        int v_strideB, v_strideM, v_strideH;
    };
};

template <typename Kernel>
__global__ void decode_attention_kernel(typename Kernel::Params p) {
    using accum_t = typename Kernel::accum_t;
    constexpr int kHeadDim      = Kernel::kHeadDim;
    constexpr int kKeysPerBlock = Kernel::kKeysPerBlock;
    constexpr int kUnroll       = 4;  // 每次处理4个key

    // 向量化：每个thread处理2个维度
    // 线程数减半：kHeadDim/2
    constexpr int kThreads  = kHeadDim / 2;
    constexpr int kNumWarps = kThreads / 32;

    // smem需要存kUnroll个warp结果
    __shared__ accum_t warp_sums[kNumWarps * kUnroll];

    int block_id = blockIdx.x;
    int head_id  = blockIdx.y;
    int batch_id = blockIdx.z;
    int tid      = threadIdx.x;  // tid ∈ [0, kThreads)
    int warp_id  = tid / 32;
    int lane_id  = tid % 32;

    int key_start = block_id * kKeysPerBlock;
    int key_end   = min(key_start + kKeysPerBlock, p.num_keys);

    // 用half2加载Q的两个维度
    const __half2* q_ptr = reinterpret_cast<const __half2*>(
        p.query_ptr +
        batch_id * p.q_strideB +
        head_id  * p.q_strideH);
    __half2 q2 = q_ptr[tid];

    // 转成float2方便计算
    float2 qf = __half22float2(q2);

    accum_t mi      = -1e9f;
    accum_t s_prime = 0.0f;
    float2  acc2    = {0.0f, 0.0f};

    // 主循环：每次处理kUnroll个key
    int ki = key_start;
    for (; ki + kUnroll <= key_end; ki += kUnroll) {

        // 同时load kUnroll个key，每个用half2
        accum_t prods[kUnroll];
        for (int u = 0; u < kUnroll; u++) {
            const __half2* k_ptr = reinterpret_cast<const __half2*>(
                p.key_ptr +
                batch_id   * p.k_strideB +
                (ki + u)   * p.k_strideM +
                head_id    * p.k_strideH);
            __half2 k2 = k_ptr[tid];
            float2  kf = __half22float2(k2);

            // 两个维度的乘积求和
            prods[u] = (qf.x * kf.x + qf.y * kf.y) * p.scale;
        }

        // warp内规约
        for (int u = 0; u < kUnroll; u++)
            for (int offset = 16; offset > 0; offset >>= 1)
                prods[u] += __shfl_down_sync(0xffffffff, prods[u], offset);

        // lane 0写入smem，只需一次sync
        if (lane_id == 0)
            for (int u = 0; u < kUnroll; u++)
                warp_sums[warp_id * kUnroll + u] = prods[u];
        __syncthreads();

        // thread 0跨warp规约得到kUnroll个完整score
        if (tid == 0)
            for (int u = 0; u < kUnroll; u++) {
                accum_t s = 0;
                for (int w = 0; w < kNumWarps; w++)
                    s += warp_sums[w * kUnroll + u];
                warp_sums[u] = s;  // 写回前kUnroll个slot
            }
        __syncthreads();

        // 处理kUnroll个key的softmax和V累加
        for (int u = 0; u < kUnroll; u++) {
            accum_t score = warp_sums[u];

            // 用half2加载V
            const __half2* v_ptr = reinterpret_cast<const __half2*>(
                p.value_ptr +
                batch_id   * p.v_strideB +
                (ki + u)   * p.v_strideM +
                head_id    * p.v_strideH);
            __half2 v2 = v_ptr[tid];
            float2  vf = __half22float2(v2);

            accum_t mi_new  = fmaxf(mi, score);
            accum_t rescale = expf(mi - mi_new);
            accum_t exp_s   = expf(score - mi_new);

            s_prime  = s_prime  * rescale + exp_s;
            acc2.x   = acc2.x   * rescale + exp_s * vf.x;
            acc2.y   = acc2.y   * rescale + exp_s * vf.y;
            mi = mi_new;
        }
    }

    // 处理剩余不足kUnroll个key的尾部
    for (; ki < key_end; ki++) {
        const __half2* k_ptr = reinterpret_cast<const __half2*>(
            p.key_ptr +
            batch_id * p.k_strideB +
            ki       * p.k_strideM +
            head_id  * p.k_strideH);
        float2 kf = __half22float2(k_ptr[tid]);

        accum_t prod = (qf.x * kf.x + qf.y * kf.y) * p.scale;

        // warp内规约
        for (int offset = 16; offset > 0; offset >>= 1)
            prod += __shfl_down_sync(0xffffffff, prod, offset);

        // 每个warp的lane 0写入smem
        if (lane_id == 0)
            warp_sums[warp_id] = prod;
        __syncthreads();

        // thread 0跨warp规约得到完整score
        accum_t score = 0.0f;
        if (tid == 0) {
            for (int w = 0; w < kNumWarps; w++)
                score += warp_sums[w];
            warp_sums[0] = score;
        }
        __syncthreads();

        score = warp_sums[0];

        const __half2* v_ptr = reinterpret_cast<const __half2*>(
            p.value_ptr +
            batch_id * p.v_strideB +
            ki       * p.v_strideM +
            head_id  * p.v_strideH);
        float2 vf = __half22float2(v_ptr[tid]);

        // online softmax更新
        accum_t mi_new  = fmaxf(mi, score);
        accum_t rescale = expf(mi - mi_new);
        accum_t exp_s   = expf(score - mi_new);

        s_prime = s_prime * rescale + exp_s;
        acc2.x  = acc2.x  * rescale + exp_s * vf.x;
        acc2.y  = acc2.y  * rescale + exp_s * vf.y;
        mi = mi_new;
    }

    // 写出局部结果（两个维度）
    int base = batch_id * p.num_heads * gridDim.x * kHeadDim
             + head_id  * gridDim.x * kHeadDim
             + block_id * kHeadDim
             + tid * 2;
    p.partial_o[base]     = acc2.x;
    p.partial_o[base + 1] = acc2.y;

    if (tid == 0) {
        int s_offset = batch_id * p.num_heads * gridDim.x
                     + head_id  * gridDim.x
                     + block_id;
        p.partial_mi[s_offset] = mi;
        p.partial_s[s_offset]  = s_prime;
    }
}
