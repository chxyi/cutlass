#pragma once
#include "cutlass/half.h"

__global__ void decode_reduce_kernel(
    float*           partial_o,
    float*           partial_mi,
    float*           partial_s,
    cutlass::half_t* output,
    int num_blocks,
    int head_dim
) {
    int head_id   = blockIdx.x;
    int batch_id  = blockIdx.y;
    int d         = threadIdx.x;
    int num_heads = gridDim.x;

    float mi_global = -1e9f;
    float s_global  = 0.0f;
    float o_global  = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        int s_idx = batch_id * num_heads * num_blocks
                  + head_id  * num_blocks + b;
        int o_idx = batch_id * num_heads * num_blocks * head_dim
                  + head_id  * num_blocks * head_dim
                  + b * head_dim + d;

        float mi_b = partial_mi[s_idx];
        float s_b  = partial_s[s_idx];
        float o_b  = partial_o[o_idx];

        float mi_new         = fmaxf(mi_global, mi_b);
        float rescale_global = expf(mi_global - mi_new);
        float rescale_b      = expf(mi_b      - mi_new);

        s_global = s_global * rescale_global + s_b * rescale_b;
        o_global = o_global * rescale_global + o_b * rescale_b;
        mi_global = mi_new;
    }

    int out_idx = batch_id * num_heads * head_dim
                + head_id  * head_dim + d;
    output[out_idx] = cutlass::half_t(o_global / s_global);
}