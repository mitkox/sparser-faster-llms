#include <ATen/ATen.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <unordered_map>

namespace TWELL_D2T {

namespace {

constexpr int T_N = 256;

struct D2TLayerCache {
    at::BFloat16* B_d = nullptr;
    int K = 0;
    int N = 0;
    int M = 0;
    int compression_factor = 8;
};

std::unordered_map<int, D2TLayerCache> CACHED_D2T_LAYERS;

__device__ __forceinline__ uint32_t pack_twell_entry(float value, int index) {
    const __nv_bfloat16 bf16_value = __float2bfloat16_rn(value);
    return (static_cast<uint32_t>(__bfloat16_as_ushort(bf16_value)) << 16)
           | static_cast<uint32_t>(index & 0xFFFF);
}

template <int COMPRESSION_FACTOR>
__global__ void d2t_cuda_core_kernel(
    const __nv_bfloat16* __restrict__ A_d,
    const __nv_bfloat16* __restrict__ B_d,
    uint32_t* __restrict__ C_packed_d,
    const int M,
    const int K,
    const int N
) {
    constexpr int T_N_COMPRESSED = T_N / COMPRESSION_FACTOR;
    constexpr int PAYLOAD_SLOTS = T_N_COMPRESSED - 1;

    const int row = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int lane_n = static_cast<int>(threadIdx.x);
    const int n = tile * T_N + lane_n;

    __shared__ unsigned int nonzero_count;
    if (threadIdx.x == 0) {
        nonzero_count = 0;
    }
    __syncthreads();

    float acc = 0.0f;
    if (row < M && n < N) {
        const __nv_bfloat16* a_row = A_d + row * K;
        const __nv_bfloat16* b_row = B_d + n * K;
        for (int k = 0; k < K; ++k) {
            acc += __bfloat162float(a_row[k]) * __bfloat162float(b_row[k]);
        }
    }

    if (acc > 0.0f) {
        const unsigned int slot = atomicAdd(&nonzero_count, 1u);
        if (slot < PAYLOAD_SLOTS) {
            const int packed_width = N / COMPRESSION_FACTOR;
            const int packed_base = row * packed_width + tile * T_N_COMPRESSED;
            C_packed_d[packed_base + 1 + static_cast<int>(slot)] =
                pack_twell_entry(acc, n);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        const int packed_width = N / COMPRESSION_FACTOR;
        const int packed_base = row * packed_width + tile * T_N_COMPRESSED;
        C_packed_d[packed_base] =
            nonzero_count < static_cast<unsigned int>(PAYLOAD_SLOTS)
                ? nonzero_count
                : static_cast<unsigned int>(PAYLOAD_SLOTS);
    }
}

template <int COMPRESSION_FACTOR>
void launch_d2t_cuda_core(
    at::BFloat16* A_d,
    at::BFloat16* B_d,
    uint32_t* C_packed_d,
    const int M,
    const int K,
    const int N
) {
    if (M <= 0 || K <= 0 || N <= 0) {
        return;
    }
    if ((N % T_N) != 0) {
        printf("d2t_cuda_core: N must be divisible by %d (got %d)\n", T_N, N);
        return;
    }
    if ((T_N % COMPRESSION_FACTOR) != 0) {
        printf("d2t_cuda_core: invalid compression factor %d\n", COMPRESSION_FACTOR);
        return;
    }

    dim3 grid_dim(M, N / T_N, 1);
    dim3 block_dim(T_N, 1, 1);
    d2t_cuda_core_kernel<COMPRESSION_FACTOR><<<grid_dim, block_dim>>>(
        reinterpret_cast<const __nv_bfloat16*>(A_d),
        reinterpret_cast<const __nv_bfloat16*>(B_d),
        C_packed_d,
        M,
        K,
        N
    );

    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        printf("d2t_cuda_core kernel launch failed: %s\n", cudaGetErrorString(status));
    }
}

void create_d2t_layer(
    const int layer_number,
    at::BFloat16* B_d,
    const int K,
    const int N,
    const int compression_factor
) {
    if ((N % T_N) != 0) {
        printf("create_d2t_layer: N must be divisible by %d (got %d)\n", T_N, N);
        return;
    }
    CACHED_D2T_LAYERS[layer_number] = D2TLayerCache{
        B_d,
        K,
        N,
        0,
        compression_factor,
    };
}

void ensure_d2t_layer_shape(const int layer_number, const int M) {
    auto it = CACHED_D2T_LAYERS.find(layer_number);
    if (it == CACHED_D2T_LAYERS.end()) {
        printf("ensure_d2t_layer_shape called for non-existing layer %d\n", layer_number);
        return;
    }
    it->second.M = M;
}

void run_d2t_layer(const int layer_number, at::BFloat16* A_d, uint32_t* C_packed_d) {
    auto it = CACHED_D2T_LAYERS.find(layer_number);
    if (it == CACHED_D2T_LAYERS.end()) {
        printf("run_d2t_layer called for non-existing layer %d\n", layer_number);
        return;
    }

    const D2TLayerCache& cache = it->second;
    switch (cache.compression_factor) {
        case 8:
            launch_d2t_cuda_core<8>(A_d, cache.B_d, C_packed_d, cache.M, cache.K, cache.N);
            break;
        case 4:
            launch_d2t_cuda_core<4>(A_d, cache.B_d, C_packed_d, cache.M, cache.K, cache.N);
            break;
        case 2:
            launch_d2t_cuda_core<2>(A_d, cache.B_d, C_packed_d, cache.M, cache.K, cache.N);
            break;
        default:
            printf("run_d2t_layer: unsupported compression factor %d\n", cache.compression_factor);
            break;
    }
}

}  // namespace

void create_d2t_layer_128x256x64TS8(
    const int layer_number,
    at::BFloat16* B_d,
    const int K,
    const int N
) {
    create_d2t_layer(layer_number, B_d, K, N, 8);
}

void create_d2t_layer_128x256x64TS4(
    const int layer_number,
    at::BFloat16* B_d,
    const int K,
    const int N
) {
    create_d2t_layer(layer_number, B_d, K, N, 4);
}

void create_d2t_layer_128x256x64TS2(
    const int layer_number,
    at::BFloat16* B_d,
    const int K,
    const int N
) {
    create_d2t_layer(layer_number, B_d, K, N, 2);
}

void ensure_d2t_layer_shape_128x256x64TS8(const int layer_number, const int M) {
    ensure_d2t_layer_shape(layer_number, M);
}

void ensure_d2t_layer_shape_128x256x64TS4(const int layer_number, const int M) {
    ensure_d2t_layer_shape(layer_number, M);
}

void ensure_d2t_layer_shape_128x256x64TS2(const int layer_number, const int M) {
    ensure_d2t_layer_shape(layer_number, M);
}

void run_d2t_layer_128x256x64TS8(
    const int layer_number,
    at::BFloat16* A_d,
    uint32_t* C_packed_d
) {
    run_d2t_layer(layer_number, A_d, C_packed_d);
}

void run_d2t_layer_128x256x64TS4(
    const int layer_number,
    at::BFloat16* A_d,
    uint32_t* C_packed_d
) {
    run_d2t_layer(layer_number, A_d, C_packed_d);
}

void run_d2t_layer_128x256x64TS2(
    const int layer_number,
    at::BFloat16* A_d,
    uint32_t* C_packed_d
) {
    run_d2t_layer(layer_number, A_d, C_packed_d);
}

void destroy_d2t_layer(const int layer_number) {
    CACHED_D2T_LAYERS.erase(layer_number);
}

void destroy_all_d2t_layers() {
    CACHED_D2T_LAYERS.clear();
}

void mm_wgmma_nt_128x256x64TS8(
    at::BFloat16* A_d,
    at::BFloat16* B_d,
    uint32_t* C_packed_d,
    const int M,
    const int K,
    const int N
) {
    launch_d2t_cuda_core<8>(A_d, B_d, C_packed_d, M, K, N);
}

void mm_wgmma_nt_128x256x64TS4(
    at::BFloat16* A_d,
    at::BFloat16* B_d,
    uint32_t* C_packed_d,
    const int M,
    const int K,
    const int N
) {
    launch_d2t_cuda_core<4>(A_d, B_d, C_packed_d, M, K, N);
}

void mm_wgmma_nt_128x256x64TS2(
    at::BFloat16* A_d,
    at::BFloat16* B_d,
    uint32_t* C_packed_d,
    const int M,
    const int K,
    const int N
) {
    launch_d2t_cuda_core<2>(A_d, B_d, C_packed_d, M, K, N);
}

}  // namespace TWELL_D2T
