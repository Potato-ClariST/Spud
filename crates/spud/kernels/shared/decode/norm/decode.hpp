#pragma once

// Specialise on a whole number of 256-element stripes. Preserve the lane
// assignment, FP64 FMA chain, and XOR reduction of the dynamic RMS kernels.
// Both inputs can be overwritten once the last load has completed.
namespace spud::decode::norm {
template<U Stripes>
struct Row {
    static constexpr U width = 256 * Stripes;
    float x[Stripes];

    __device__ __forceinline__ void read(const float* src) {
#pragma unroll
        for (U i=0; i<Stripes; ++i) x[i] = src[threadIdx.x + i*256];
    }

    __device__ __forceinline__ float inverse(U eps) const {
        double sum=0;
#pragma unroll
        for (U i=0; i<Stripes; ++i) sum=fma(double(x[i]),double(x[i]),sum);
        return dense::rms_scale(sum,width,__uint_as_float(eps));
    }

    __device__ __forceinline__ void residual(const float* gain,const float* res,
                                            float* out,U eps,U offset) {
        // norm_rows rounds the gain product before the residual add.
#pragma clang fp contract(off)
        Row gain_row, skip;
        gain_row.read(gain);
        skip.read(res);
        const float inv=inverse(eps);
#pragma unroll
        for (U i=0; i<Stripes; ++i) {
            const float value=(x[i]*inv)*(gain_row.x[i]+__uint_as_float(offset));
            x[i]=value+skip.x[i];
            out[threadIdx.x + i*256]=x[i];
        }
    }

    __device__ __forceinline__ void pack(const float* gain,block_q8_1* dst,U eps,U offset) const {
        Row gain_row;
        gain_row.read(gain);
        const float inv=inverse(eps);
#pragma unroll
        for (U i=0; i<Stripes; ++i) {
            const float value=(x[i]*inv)*(gain_row.x[i]+__uint_as_float(offset));
            pack_wave(value,dst,width,0,0,0,threadIdx.x/32 + i*8);
        }
    }
};
}

#ifdef SPUD_DECODE_NORM_PROBES
KERNEL void __launch_bounds__(256) dec_norm_residual(
        const float* x,const float* gain,const float* res,float* out,
        U k,U stride,U gain_stride,U eps,U offset,U mode,const float* weights) {
    using Row=spud::decode::norm::Row<26>;
    if (blockDim.x!=256 || gridDim.x!=1 || k!=Row::width || !gain || !res || mode || weights) return;
    Row row;
    row.read(x);
    row.residual(gain,res,out,eps,offset);
}

KERNEL void __launch_bounds__(256) dec_norm_pack(
        const float* x,const float* gain,block_q8_1* dst,block_q8_1* ds,
        U k,U layout,U stride,U dual,U eps,U offset) {
    using Row=spud::decode::norm::Row<26>;
    if (blockDim.x!=256 || gridDim.x!=1 || k!=Row::width || layout || dual) return;
    Row row;
    row.read(x);
    row.pack(gain,dst,eps,offset);
}

KERNEL void __launch_bounds__(256) dec_norm_join(
        const float* x,const float* gain,const float* res,float* out,
        const float* next,block_q8_1* dst,U k,U eps,U eps_next,U offset) {
    using Row=spud::decode::norm::Row<26>;
    if (blockDim.x!=256 || gridDim.x!=1 || k!=Row::width) return;
    Row row;
    row.read(x);
    row.residual(gain,res,out,eps,offset);
    // rms_scale reuses a block-wide array of wave sums.
    __syncthreads();
    row.pack(next,dst,eps_next,offset);
}
#endif
