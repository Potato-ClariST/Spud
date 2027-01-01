#include <hip/hip_runtime.h>

// Two waves exchange values between neighboring lanes in each workgroup.
extern "C" __global__ void check_wave(unsigned *output, unsigned seed) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    output[i] = __shfl_xor(i ^ seed, 1) + warpSize;
    if (i == 0) {
        output[gridDim.x * blockDim.x] = HIP_VERSION;
    }
}

// The host launches exactly one thread per aligned 16-byte vector.
extern "C" __global__ void stream_copy(uint4 *dst, const uint4 *src) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}
