#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "wave.hpp"
#include "mmvq.hpp"
#include "formats.hpp"
#define SPUD_PROJECTION_TEMPLATE_ONLY
#define SPUD_IQ_STREAM_ONLY
#include "kernels/shared/projection/projection.hpp"
#include "kernels/shared/iq/dense.hpp"
#include "kernels/shared/iq/stream.hpp"

#include "kernels/shared/iq/compact.hpp"
#include "pair.hpp"
#define PAIR(Name,T,W,K,A) \
KERNEL __launch_bounds__(32*W) void Name( \
    const unsigned char* gate,const unsigned char* up,const _Float16* x,_Float16* dst, \
    U rows,U cols,U count,U first){ \
    using D=spud_iq3_dense::Decoder<10,64,K,32*W,true>; \
    using P=spud::projection::Product<10,4,T,W,K,false,1,D>; \
    spud::projection::Gated<P>::template run<A>(gate,up,x,dst,rows,cols,count,first); \
}
PAIR(p512,4,8,128,false)
PAIR(a512,4,8,128,true)
PAIR(p384,3,8,128,false)
PAIR(p256,4,4,64,false)
PAIR(p192,3,4,64,false)
PAIR(p128,2,4,64,false)
