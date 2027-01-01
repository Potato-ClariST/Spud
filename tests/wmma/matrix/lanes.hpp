#pragma once
// Compare ordinary Q8_1 with a column of scales and eight columns of DOT4
// words. Reuse the normal round-to-nearest-away, scale and reduction tree.
// The temporary occupies exactly 36 bytes per group. GGUF is never changed.
namespace spud::decode::iq3::planes {
template<bool Planar>
__device__ __forceinline__ Input input(const block_q8_1* x, U i, U groups) {
    if constexpr (!Planar) return read_input(x,i);
    const U* words = reinterpret_cast<const U*>(x);
    Input v;
    v.scale = __half2float(__ushort_as_half(words[i] & 65535u));
#pragma unroll
    for (U j=0; j<8; ++j) v.codes[j] = words[i + (j+1)*groups];
    return v;
}

template<bool Pair, bool Planar, bool Dual, U Step>
__device__ __forceinline__ void dot(const unsigned char* w, const unsigned char* up,
                                    const block_q8_1* x, float* y, U k, U bytes) {
    if (blockDim.x != 128 || bool(up) != Pair || !k || k%256 || bytes != quant_bytes) return;
    __shared__ Tables table;
    table.init<128>();
    __syncthreads();
    const U groups = k/32;
    const U lane = threadIdx.x%32;
    const U row = (blockIdx.x*4 + threadIdx.x/32)*(Dual?2:1);
    float a = 0, b = 0, c = 0, d = 0;
#pragma unroll Step
    for (U i=lane; i<groups; i+=32) {
        const U base = row*groups + i;
        const Input v = input<Planar>(x,i,groups);
        a = accumulate(table,raw_group(w,base),v,a);
        if constexpr (Pair) b = accumulate(table,raw_group(up,base),v,b);
        if constexpr (Dual) {
            c = accumulate(table,raw_group(w,base+groups),v,c);
            if constexpr (Pair) d = accumulate(table,raw_group(up,base+groups),v,d);
        }
    }
    a = wave_sum(a);
    if constexpr (Pair) b = wave_sum(b);
    if constexpr (Dual) {
        c = wave_sum(c);
        if constexpr (Pair) d = wave_sum(d);
    }
    if (!lane) {
        y[row] = Pair ? (a*dense::sigmoid(a))*b : a;
        if constexpr (Dual) y[row+1] = Pair ? (c*dense::sigmoid(c))*d : c;
    }
}
}

KERNEL void __launch_bounds__(128) matrix_planes(const float* x, U* dst, U k) {
    const U lane = threadIdx.x%32;
    const U i = blockIdx.x*4 + threadIdx.x/32;
    if (blockDim.x!=128 || i>=k/32) return;
    const float v = x[i*32+lane];
    const float a = warp_reduce_max<32>(isfinite(v)?fabsf(v):INFINITY);
    const float d = a/127.f;
    const int q = a>0 && isfinite(a) ? int(roundf(v/d)) : 0;
    const int sum = warp_reduce_sum<32,true>(q);
    U word = 0;
#pragma unroll
    for(U t=0; t<4; ++t) word |= (U(__shfl(q,4*(lane%8)+t,32))&255u) << (8*t);
    if (lane<8) dst[i+(lane+1)*(k/32)] = word;
    if (!lane) dst[i] = __builtin_bit_cast(U,make_half2(d,d*sum));
}

#define MATRIX_TEST(label,planar,dual,step) \
KERNEL void __launch_bounds__(128) sp_iq3_decode_##label##_pair( \
    const unsigned char* w,const unsigned char* u,const block_q8_1* x,float* y,U k,U sz) { \
    spud::decode::iq3::planes::dot<true,planar,dual,step>(w,u,x,y,k,sz); \
} \
KERNEL void __launch_bounds__(128) sp_iq3_decode_##label##_single( \
    const unsigned char* w,const unsigned char* u,const block_q8_1* x,float* y,U k,U sz) { \
    spud::decode::iq3::planes::dot<false,planar,dual,step>(w,u,x,y,k,sz); \
}
MATRIX_TEST(plane,true,false,1)
MATRIX_TEST(plane2,true,false,2)
MATRIX_TEST(plane4,true,false,4)
MATRIX_TEST(doubleplane,true,true,1)
MATRIX_TEST(tworow,false,true,1)
#undef MATRIX_TEST
