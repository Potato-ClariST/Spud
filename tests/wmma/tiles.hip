// Isolated, gfx1201 only. The two controls share their original decoder and packers.
#include "reuse.hip"

namespace tiles {
using namespace reuse;
using namespace codes;
struct alignas(16) Fragment { Pair lo, hi; };
struct alignas(32) Panel {
    Fragment q[32];
    Vec scale[2], sum[2];
};
static_assert(sizeof(Fragment)==16 && sizeof(Panel)==640 && sizeof(Weight)==24);

// Make a K-major view once per distinct source. A wave quantizes one row of 32,
// using the production Q8_1 packer. This is the only global activation write.
// Stored uses the original FP16 ds.y. Exact uses the sum of the original
// integer bytes times the stored (rounded) scale, as in the INT8 reference.
template<bool Stored>
__device__ __forceinline__ void pack(const float* x, Panel* out, U k, U n) {
    __shared__ block_q8_1 rows[16];
    const U wave=threadIdx.x/32, lane=threadIdx.x%32;
    const U token=16*blockIdx.y+wave;
    const size_t i=size_t(token)*k+blockIdx.x*32+lane;
    pack_wave(token<n ? x[i] : 0.f, rows, 32, 0, 0, wave, 0);
    __syncthreads();
    const auto& row=rows[wave];
    Panel& p=out[size_t(blockIdx.x)*gridDim.y+blockIdx.y];
    if (lane<2)
        p.q[16*lane+wave]={load8(row.qs+8*lane),load8(row.qs+16+8*lane)};
    int z=0;
    if constexpr (!Stored) z=warp_reduce_sum<32,true>(int(row.qs[lane]));
    if (!lane) {
        const float d=__low2float(row.ds);
        const float s=Stored ? __high2float(row.ds) : d*float(z);
        reinterpret_cast<float*>(p.scale)[wave]=d;
        reinterpret_cast<float*>(p.sum)[wave]=s;
    }
}

// Keep the two independent half-group dot products for formats with a
// 16-element scale. Never carry an integer dot over a scale boundary.
template<bool Half> struct Product { Acc first; };
template<> struct Product<true> { Acc first, second; };
template<U Q>
__device__ __forceinline__ Product<halves<Q>> multiply(Fragment a, Weight b) {
    Acc first=dot(a.lo,b.lo,Acc{});
    if constexpr (halves<Q>) return {first,dot(a.hi,b.hi,Acc{})};
    else return {dot(a.hi,b.hi,first)};
}

template<U Q>
__device__ __forceinline__ Vec restore(Vec y, Product<halves<Q>> z, Weight b, Vec d, Vec sum) {
    Vec v=__builtin_convertvector(z.first,Vec)*b.d0;
    if constexpr (halves<Q>) v+=__builtin_convertvector(z.second,Vec)*b.d1;
    y+=v*d;
    if constexpr (affine<Q>) y+=b.d1*sum;
    return y;
}

// 2 or 4 K-groups per stage. A 64x512 tile uses 16 waves and 24 KiB double
// buffered LDS. A 32x512 tile uses 8 waves and 12 KiB. Each lane owns
// eight vectors. Publish the next panel while the old one remains live.
template<U Q, U R, bool Double, bool Paired, U Stage=4, U Tokens=32/(Stage*R)>
__device__ __forceinline__ void run(const Byte* __restrict__ w, const Panel* __restrict__ x,
                                    float* __restrict__ y, U k, U r, U n) {
    constexpr U Waves=Stage*R;
    static_assert((Stage==2 || Stage==4) && (R==2 || R==4) && R*Tokens<=8);
    __shared__ Weight cache[Double ? 2 : 1][Stage][R][32];
    const U wave=threadIdx.x/32, lane=threadIdx.x%32, h=lane/16, c=lane%16;
    const U row=blockIdx.x*16*R+c, first=blockIdx.y*Waves*Tokens+wave;
    const U tiles=(n+15)/16;
    const U u=wave%R, sub=wave/R;
    Vec yreg[Tokens][R]={};
    // Prime the first bank. All lanes, including masked token lanes, contribute.
    cache[0][sub][u][lane]=fetch<Q>(w,row+u*16,k,sub,h);
#pragma unroll 1
    for (U j=0; j<k/32; j+=Stage) {
        const U bank=Double ? ((j/Stage)&1u) : 0u;
        const bool next=j+Stage<k/32;
        __syncthreads();
        if constexpr (Double) {
            if (next) cache[bank^1][sub][u][lane]=fetch<Q>(w,row+u*16,k,j+Stage+sub,h);
        }
        // Both WMMA groups are independent. Restore them in K order,
        // operating on all eight token scales together. No dot4/shuffle here.
#pragma unroll 1
        for (U group=0; group<Stage; group+=(Paired ? 2u : 1u)) {
#pragma unroll
            for (U t=0;t<Tokens;++t) {
                const U tile=first+t*Waves;
                if (tile>=tiles) continue;
                const auto& a=x[size_t(j+group)*tiles+tile];
                Fragment ax=a.q[lane], bx{};
                Vec ad=a.scale[h], as{}, bd{}, bs{};
                if constexpr (affine<Q>) as=a.sum[h];
                if constexpr (Paired) {
                    const auto& b=x[size_t(j+group+1)*tiles+tile];
                    bx=b.q[lane]; bd=b.scale[h];
                    if constexpr (affine<Q>) bs=b.sum[h];
                }
#pragma unroll
                for (U m=0;m<R;++m) {
                    Weight wa=cache[bank][group][m][lane];
                    auto za=multiply<Q>(ax,wa);
                    Vec v=yreg[t][m];
                    if constexpr (Paired) {
                        Weight wb=cache[bank][group+1][m][lane];
                        auto zb=multiply<Q>(bx,wb);
                        v=restore<Q>(v,za,wa,ad,as);
                        v=restore<Q>(v,zb,wb,bd,bs);
                    } else {
                        v=restore<Q>(v,za,wa,ad,as);
                    }
                    yreg[t][m]=v;
                }
            }
        }
        if constexpr (!Double) {
            __syncthreads();
            if (next) cache[0][sub][u][lane]=fetch<Q>(w,row+u*16,k,j+Stage+sub,h);
        }
    }
#pragma unroll
    for(U t=0;t<Tokens;++t)
#pragma unroll
        for(U m=0;m<R;++m)
            store_result(yreg[t][m],y,16*(first+t*Waves)+8*h,row+16*m,n,r);
}
}

KERNEL __launch_bounds__(512) void tile_pack(const float* x,tiles::Panel* out,U k,U n) {
    tiles::pack<false>(x,out,k,n);
}
KERNEL __launch_bounds__(512) void tile_pack_ds(const float* x,tiles::Panel* out,U k,U n) {
    tiles::pack<true>(x,out,k,n);
}
// 16 input rows x K256. Four lanes reduce each Q8 group, once, without
// storing a second FP16 sum. The padded transpose coalesces the panel stores.
KERNEL __launch_bounds__(512) void tile_pack_vec(const float* x,tiles::Panel* out,U k,U n) {
    using namespace codes;
    __shared__ Pair bytes[16][33];
    __shared__ float ds[16][2][9];
    const U tid=threadIdx.x, wave=tid/32, lane=tid%32, token=16*blockIdx.y+wave;
    Vec v={};
    if (token<n) v=*reinterpret_cast<const Vec*>(x+size_t(token)*k+256*blockIdx.x+8*lane);
    float a=0.f;
#pragma unroll
    for (U i=0;i<8;++i) a=fmaxf(a,isfinite(v[i]) ? fabsf(v[i]) : INFINITY);
    a=fmaxf(a,__shfl_xor(a,1,32));
    a=fmaxf(a,__shfl_xor(a,2,32));
    const float step=a/127.f;
    Bytes b;
    int sum=0;
#pragma unroll
    for (U i=0;i<8;++i) {
        int q=a>0 && isfinite(a) ? int(roundf(v[i]/step)) : 0;
        sum+=q;
        b[i]=static_cast<signed char>(q);
    }
    sum+=__shfl_xor(sum,1,32);
    sum+=__shfl_xor(sum,2,32);
    bytes[wave][lane]=__builtin_bit_cast(Pair,b);
    if (lane%4==0) {
        float d=__half2float(__float2half(step));
        ds[wave][0][lane/4]=d;
        ds[wave][1][lane/4]=d*float(sum);
    }
    __syncthreads();
    const U g=wave%8,l=lane%16,h=lane/16;
    auto& p=out[size_t(8*blockIdx.x+g)*gridDim.y+blockIdx.y];
    if (wave<8) p.q[lane]={bytes[l][4*g+h],bytes[l][4*g+h+2]};
    else if (h) reinterpret_cast<float*>(p.sum)[l]=ds[l][1][g];
    else reinterpret_cast<float*>(p.scale)[l]=ds[l][0][g];
}
#define TILE(q,tag,rtiles,db,pair) \
KERNEL __launch_bounds__(128*rtiles) void tile_##tag##_##q( \
    const unsigned char* w, const tiles::Panel* x, float* y, U k,U r,U n) { \
    tiles::run<q,rtiles,db,pair>(w,x,y,k,r,n); }
#define FAMILY(q) TILE(q,full,4,true,true) TILE(q,narrow,2,true,true) \
                  TILE(q,one,4,true,false) TILE(q,single,4,false,false) \
KERNEL __launch_bounds__(256) void tile_compact_##q( \
    const unsigned char* w, const tiles::Panel* x, float* y, U k,U r,U n) { \
    tiles::run<q,4,true,true,2,1>(w,x,y,k,r,n); }
FAMILY(3)
FAMILY(4)
FAMILY(5)
FAMILY(6)
FAMILY(7)
FAMILY(10)
FAMILY(11)
FAMILY(12)
FAMILY(20)
FAMILY(21)
FAMILY(23)
#undef FAMILY
#undef TILE
