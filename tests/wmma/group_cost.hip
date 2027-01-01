// Never linked into Spud. The raw dot controls omit group restoration on purpose.
#include "schedule.hip"
#define COST(q,tag,mode,ahead) \
KERNEL __launch_bounds__(128) void cost_##tag##_##q( \
    const unsigned char* gate,const unsigned char* up,const tiles::Panel* x,_Float16* out, \
    U k,U rows,U n,const uint3* desc,U prior) { \
    schedule::expert<q,0,true,ahead,schedule::mode>(gate,up,x,out,k,rows,n,desc,prior); }
#define CONTROL(q) \
    COST(q,cv,Convert,true) COST(q,raw,IntegerOnly,true)
CONTROL(4)
CONTROL(5)
CONTROL(7)
CONTROL(10)
CONTROL(12)
COST(7,hcv,Convert,false)
COST(7,hraw,IntegerOnly,false)
#undef CONTROL
#undef COST
