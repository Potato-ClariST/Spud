#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "prompt16.hpp"
#include "dense_math.hpp"
#include "kernels/shared/half/pack.hpp"
#include "kernels/shared/half/norm.hpp"
#include "kernels/shared/half/glu.hpp"
