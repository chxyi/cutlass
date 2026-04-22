#pragma once
#include "cutlass/cutlass.h"

template< 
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
    constexpr int kNumWarps     = kHeadDim / 32;
    constexpr int kUnroll       = 4;  // 每次处理4个key

    // smem需要存kUnroll个warp结果
    __shared__ accum_t warp_sums[kNumWarps * kUnroll];

    int block_id = blockIdx.x;
    int head_id  = blockIdx.y;
    int batch_id = blockIdx.z;
    int tid      = threadIdx.x;
    int warp_id  = tid / 32;
    int lane_id  = tid % 32;

    int key_start = block_id * kKeysPerBlock;
    int key_end   = min(key_start + kKeysPerBlock, p.num_keys);

    // 加载Q的tid维度
    accum_t q_i = accum_t(p.query_ptr[
        batch_id * p.q_strideB +
        head_id  * p.q_strideH + tid]);

    accum_t mi      = -1e9f;
    accum_t s_prime = 0.0f;
    accum_t acc_i   = 0.0f;

    // 主循环：每次处理kUnroll个key
    int ki = key_start;
    for (; ki + kUnroll <= key_end; ki += kUnroll) {

        // 1. 同时计算kUnroll个key的dot product
        accum_t prods[kUnroll];
        for (int u = 0; u < kUnroll; u++) {
            accum_t k_i = accum_t(p.key_ptr[
                batch_id * p.k_strideB +
                (ki + u) * p.k_strideM +
                head_id  * p.k_strideH + tid]);
            prods[u] = q_i * k_i * p.scale;
        }

        // 2. warp内规约kUnroll个score
        for (int u = 0; u < kUnroll; u++)
            for (int offset = 16; offset > 0; offset >>= 1)
                prods[u] += __shfl_down_sync(0xffffffff, prods[u], offset);

        // 3. lane 0写入smem，只需一次sync
        if (lane_id == 0)
            for (int u = 0; u < kUnroll; u++)
                warp_sums[warp_id * kUnroll + u] = prods[u];
        __syncthreads();

        // 4. thread 0跨warp规约得到kUnroll个完整score
        if (tid == 0)
            for (int u = 0; u < kUnroll; u++) {
                accum_t s = 0;
                for (int w = 0; w < kNumWarps; w++)
                    s += warp_sums[w * kUnroll + u];
                warp_sums[u] = s;  // 写回前kUnroll个slot
            }
        __syncthreads();

        // 5. 处理kUnroll个key的softmax和V累加
        for (int u = 0; u < kUnroll; u++) {
            accum_t score = warp_sums[u];

            accum_t v_i = accum_t(p.value_ptr[
                batch_id * p.v_strideB +
                (ki + u) * p.v_strideM +
                head_id  * p.v_strideH + tid]);

            accum_t mi_new  = fmaxf(mi, score);
            accum_t rescale = expf(mi - mi_new);
            s_prime = s_prime * rescale + expf(score - mi_new);
            acc_i   = acc_i   * rescale + expf(score - mi_new) * v_i;
            mi = mi_new;
        }
    }

    // 处理剩余不足kUnroll个key的尾部
    for (; ki < key_end; ki++) {
        accum_t k_i = accum_t(p.key_ptr[
            batch_id * p.k_strideB +
            ki       * p.k_strideM +
            head_id  * p.k_strideH + tid]);

        accum_t prod = q_i * k_i * p.scale;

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

        // online softmax更新
        accum_t mi_new  = fmaxf(mi, score);
        accum_t rescale = expf(mi - mi_new);
        s_prime = s_prime * rescale + expf(score - mi_new);

        // 累加V的tid维度
        accum_t v_i = accum_t(p.value_ptr[
            batch_id * p.v_strideB +
            ki       * p.v_strideM +
            head_id  * p.v_strideH + tid]);

        acc_i = acc_i * rescale + expf(score - mi_new) * v_i;
        mi = mi_new;
    }

    // 写出局部结果
    int out_offset = batch_id * p.num_heads * gridDim.x * kHeadDim
                   + head_id  * gridDim.x * kHeadDim
                   + block_id * kHeadDim
                   + tid;
    p.partial_o[out_offset] = acc_i;

    if (tid == 0) {
        int s_offset = batch_id * p.num_heads * gridDim.x
                     + head_id  * gridDim.x
                     + block_id;
        p.partial_mi[s_offset] = mi;
        p.partial_s[s_offset]  = s_prime;
    }
}
