// Generic transformer device operators, isolated from the Qwen4 code path.
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "wave.hpp"
#pragma clang fp contract(off)
#include "dense_math.hpp"
#include "ops/element.hip"
#include "ops/auxiliary.hip"
#include "ops/gdp.hip"
#include "ops/attention.hip"
#include "ops/sparse.hip"
#ifdef SPUD_MATRIX_TRIAL
#include "kernels/shared/norm/rms.hpp"
#include "kernels/shared/decode/commit/commit.hpp"
#include "kernels/shared/decode/position/position.hpp"
#endif
