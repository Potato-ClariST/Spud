#pragma once
// For the 192-token tail, four waves each own three token fragments.
// Reuse a raw decoder without any internal cooperative table initialisation.
template<class Decoder>
struct Twin {
    Decoder a,b;
    __device__ static constexpr size_t row_bytes(U cols) {return Decoder::row_bytes(cols);}
    __device__ __forceinline__ void fetch(const p16::B *p,size_t s,U r,U n,U k,U tid){
        a.fetch(p,s,r,n,k,2*tid);
        b.fetch(p,s,r,n,k,2*tid+1);
    }
    __device__ __forceinline__ void decode(U k,U tid,p16::H (&tile)[8][64][16]){
        a.decode(k,tid*2,tile);
        b.decode(k,tid*2+1,tile);
    }
};
