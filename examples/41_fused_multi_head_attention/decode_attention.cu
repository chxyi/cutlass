#include <stdio.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/arch/arch.h"
#include "cutlass/half.h"
#include "kernel_forward.h"
#include "kernel_decode.h"
#include "decode_reduce.h"

using scalar_t = cutlass::half_t;
using accum_t  = float;

static constexpr int kKeysPerBlock = 64;
static constexpr int kHeadDim      = 128;
static constexpr int kBatch        = 2;
static constexpr int kHeads        = 8;
static constexpr int kSeqLen       = 4096;

using Decode = DecodeAttentionKernel<
    scalar_t,
    cutlass::arch::Sm80,
    kKeysPerBlock,
    kHeadDim
>;

using Prefill = AttentionKernel<
    scalar_t,
    cutlass::arch::Sm80,
    true,
    64,        // kQueriesPerBlock
    64,        // kKeysPerBlock
    kHeadDim,  // kMaxK
    false,
    false
>;

void fill_random(scalar_t* d_ptr, size_t count) {
    std::vector<scalar_t> h(count);
    for (size_t i = 0; i < count; i++) {
        float v = (float(rand()) / float(RAND_MAX)) * 2.0f - 1.0f;
        h[i] = scalar_t(v);
    }
    cudaMemcpy(d_ptr, h.data(),
               count * sizeof(scalar_t),
               cudaMemcpyHostToDevice);
}

// 复用prefill的launch逻辑
void launch_prefill(
    scalar_t* Q, scalar_t* K, scalar_t* V, scalar_t* O,
    int batch, int heads, int seq_len, int head_dim)
{
    typename Prefill::Params pp;
    pp.query_ptr        = Q;
    pp.key_ptr          = K;
    pp.value_ptr        = V;
    pp.output_ptr       = O;
    pp.logsumexp_ptr    = nullptr;
    pp.scale            = 1.0f / sqrtf(float(head_dim));
    pp.num_batches      = batch;
    pp.num_heads        = heads;
    pp.num_queries      = 1;
    pp.num_keys         = seq_len;
    pp.head_dim         = head_dim;
    pp.head_dim_value   = head_dim;
    pp.q_strideH        = head_dim;
    pp.k_strideH        = head_dim;
    pp.v_strideH        = head_dim;
    pp.q_strideM        = heads * head_dim;
    pp.k_strideM        = heads * head_dim;
    pp.v_strideM        = heads * head_dim;
    pp.o_strideM        = heads * head_dim;
    pp.q_strideB        = 1       * pp.q_strideM;
    pp.k_strideB        = seq_len * pp.k_strideM;
    pp.v_strideB        = seq_len * pp.v_strideM;

    // kHeadDim=128时需要accum buffer
    typename Prefill::output_accum_t* output_accum = nullptr;
    if (Prefill::kNeedsOutputAccumulatorBuffer) {
        cudaMalloc(&output_accum,
                   size_t(batch) * heads * 1 * head_dim
                   * sizeof(typename Prefill::output_accum_t));
    }
    pp.output_accum_ptr = output_accum;

    int smem_bytes = sizeof(typename Prefill::SharedStorage);
    auto kernel_fn = attention_kernel_batched_impl<Prefill>;
    if (smem_bytes > 0xc000) {
        cudaFuncSetAttribute(
            kernel_fn,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes);
    }
    kernel_fn<<<pp.getBlocksGrid(), pp.getThreadsGrid(), smem_bytes>>>(pp);

    if (output_accum) cudaFree(output_accum);
}

// decode的launch逻辑
void launch_decode(
    scalar_t* Q, scalar_t* K, scalar_t* V, scalar_t* O,
    accum_t* partial_o, accum_t* partial_mi, accum_t* partial_s,
    int batch, int heads, int seq_len, int head_dim, int num_blocks)
{
    typename Decode::Params dp;
    dp.query_ptr   = Q;
    dp.key_ptr     = K;
    dp.value_ptr   = V;
    dp.partial_o   = partial_o;
    dp.partial_mi  = partial_mi;
    dp.partial_s   = partial_s;
    dp.num_batches = batch;
    dp.num_heads   = heads;
    dp.num_keys    = seq_len;
    dp.head_dim    = head_dim;
    dp.scale       = 1.0f / sqrtf(float(head_dim));
    dp.q_strideH   = head_dim;
    dp.q_strideB   = heads * head_dim;
    dp.k_strideH   = head_dim;
    dp.k_strideM   = heads * head_dim;
    dp.k_strideB   = seq_len * dp.k_strideM;
    dp.v_strideH   = head_dim;
    dp.v_strideM   = heads * head_dim;
    dp.v_strideB   = seq_len * dp.v_strideM;

    dim3 grid(num_blocks, heads, batch);
    dim3 block(kHeadDim / 2);
    decode_attention_kernel<Decode><<<grid, block>>>(dp);

    dim3 grid2(heads, batch);
    dim3 block2(head_dim);
    decode_reduce_kernel<<<grid2, block2>>>(
        partial_o, partial_mi, partial_s,
        O, num_blocks, head_dim);
}

int main() {
    srand(42);

    const int batch    = kBatch;
    const int heads    = kHeads;
    const int seq_len  = kSeqLen;
    const int head_dim = kHeadDim;
    const int num_blocks = (seq_len + kKeysPerBlock - 1) / kKeysPerBlock;

    const size_t q_count  = batch * 1       * heads * head_dim;
    const size_t kv_count = batch * seq_len * heads * head_dim;
    const size_t q_bytes  = q_count  * sizeof(scalar_t);
    const size_t kv_bytes = kv_count * sizeof(scalar_t);

    // 分配Q/K/V
    scalar_t *Q, *K, *V;
    cudaMalloc(&Q, q_bytes);
    cudaMalloc(&K, kv_bytes);
    cudaMalloc(&V, kv_bytes);
    fill_random(Q, q_count);
    fill_random(K, kv_count);
    fill_random(V, kv_count);

    // 分配输出
    scalar_t *O_ref, *O;
    cudaMalloc(&O_ref, q_bytes);
    cudaMalloc(&O,     q_bytes);
    cudaMemset(O_ref, 0, q_bytes);
    cudaMemset(O,     0, q_bytes);

    // 分配decode中间buffer
    accum_t *partial_o, *partial_mi, *partial_s;
    cudaMalloc(&partial_o,
               batch * heads * num_blocks * head_dim * sizeof(accum_t));
    cudaMalloc(&partial_mi,
               batch * heads * num_blocks * sizeof(accum_t));
    cudaMalloc(&partial_s,
               batch * heads * num_blocks * sizeof(accum_t));

    // 正确性验证
    launch_prefill(Q, K, V, O_ref, batch, heads, seq_len, head_dim);
    cudaDeviceSynchronize();
    printf("Prefill kernel done\n");

    launch_decode(Q, K, V, O,
                  partial_o, partial_mi, partial_s,
                  batch, heads, seq_len, head_dim, num_blocks);
    cudaDeviceSynchronize();
    printf("Decode kernel done\n");

    std::vector<scalar_t> h_ref(q_count);
    std::vector<scalar_t> h_out(q_count);
    cudaMemcpy(h_ref.data(), O_ref, q_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.data(), O,     q_bytes, cudaMemcpyDeviceToHost);

    float max_diff = 0.0f, sum_diff = 0.0f;
    for (size_t i = 0; i < q_count; i++) {
        float diff = fabsf(float(h_out[i]) - float(h_ref[i]));
        max_diff = fmaxf(max_diff, diff);
        sum_diff += diff;
    }
    printf("max diff: %.6f\n", max_diff);
    printf("avg diff: %.6f\n", sum_diff / float(q_count));
    printf(max_diff < 0.01f ? "Passed\n" : "Failed\n");

    // Benchmark
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    const int warmup = 10;
    const int iters  = 100;

    // prefill benchmark
    for (int i = 0; i < warmup; i++)
        launch_prefill(Q, K, V, O_ref, batch, heads, seq_len, head_dim);
    cudaDeviceSynchronize();
    cudaEventRecord(start);
    for (int i = 0; i < iters; i++)
        launch_prefill(Q, K, V, O_ref, batch, heads, seq_len, head_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float prefill_ms = 0;
    cudaEventElapsedTime(&prefill_ms, start, stop);
    prefill_ms /= iters;

    // decode benchmark
    for (int i = 0; i < warmup; i++)
        launch_decode(Q, K, V, O,
                      partial_o, partial_mi, partial_s,
                      batch, heads, seq_len, head_dim, num_blocks);
    cudaDeviceSynchronize();
    cudaEventRecord(start);
    for (int i = 0; i < iters; i++)
        launch_decode(Q, K, V, O,
                      partial_o, partial_mi, partial_s,
                      batch, heads, seq_len, head_dim, num_blocks);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float decode_ms = 0;
    cudaEventElapsedTime(&decode_ms, start, stop);
    decode_ms /= iters;

    // 带宽
    size_t bytes_accessed = q_bytes + kv_bytes + kv_bytes + q_bytes;
    float prefill_bw = bytes_accessed / (prefill_ms * 1e-3f) / 1e9f;
    float decode_bw  = bytes_accessed / (decode_ms  * 1e-3f) / 1e9f;

    printf("\nPrefill kernel (num_queries=1):\n");
    printf("  avg latency: %.3f us\n", prefill_ms * 1000.0f);
    printf("  bandwidth:   %.1f GB/s\n", prefill_bw);

    printf("\nDecode kernel (Flash-Decoding baseline):\n");
    printf("  avg latency: %.3f us\n", decode_ms * 1000.0f);
    printf("  bandwidth:   %.1f GB/s\n", decode_bw);

    printf("\nSpeedup: %.2fx\n", prefill_ms / decode_ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(Q); cudaFree(K); cudaFree(V);
    cudaFree(O_ref); cudaFree(O);
    cudaFree(partial_o); cudaFree(partial_mi); cudaFree(partial_s);
    return 0;
}