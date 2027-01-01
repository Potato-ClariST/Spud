// Experts of NemoChonk: an up projection with its activation and the blocks of
// the next one, then a down projection. They share the row loop of mmvq.hpp with
// Qwen4's experts in experts.hpp. The dot, the reduction and the rounding of the
// blocks stay NemoChonk's own.
namespace dense {
__device__ __forceinline__ float relu2_tanh_clamp(float a, float c) {
    if (a <= 0.f) return 0.f;
    const float v = c > 0.f ? c * tanhf(a / c) : a;
    return v * v;
}

// One lane takes a whole MXFP4 block, with one integer sum. ggml splits a block
// over two lanes, which rounds differently. The block layout and the values
// follow vec_dot_mxfp4_q8_1, llama.cpp 65c9b1582 (MIT).
__device__ __forceinline__ float dot_mxfp4_whole(const void *w, const block_q8_1 *x, U index, U) {
    const B *block = static_cast<const B *>(w) + size_t(index) * 17;
    const U e = block[0];
    const float scale = __uint_as_float(e < 2 ? 0x200000u << e : (e - 1) << 23);
    int sum = 0;
#pragma unroll
    for (U j = 0; j < 4; ++j) {
        U code, lo, hi;
        __builtin_memcpy(&code, block + 1 + 4 * j, 4);
        __builtin_memcpy(&lo, x->qs + 4 * j, 4);
        __builtin_memcpy(&hi, x->qs + 16 + 4 * j, 4);
        sum = __builtin_amdgcn_sudot4(true, fp4_bytes(code), true, lo, sum, false);
        sum = __builtin_amdgcn_sudot4(true, fp4_bytes(code >> 4), true, hi, sum, false);
    }
    return scale * __low2float(x->ds) * float(sum);
}
#define MXFP4_WHOLE GGML_TYPE_MXFP4, QI_MXFP4, dot_mxfp4_whole

// One activation row per routed expert. With `ids`, `w` holds the address of
// every expert and the workgroup's Y index is the rank. An expert outside device
// reach has a null address. It is staged later and then comes in `w` itself.
__device__ __forceinline__ const void *ranked(const void *w, const unsigned short *ids, U &rank) {
    if (!ids) return w;
    // The mixed-tier dispatcher passes a mask of ranks being copied
    // concurrently. Direct, device-routed layers always pass zero.
    const U staged = rank;
    // Stagger mapped and local rows, preserving every (rank,row) exactly
    // once. Each stripe is large enough to keep adjacent reads together.
    rank = (blockIdx.y + blockIdx.x / 4) % gridDim.y;
    if (staged & (1u << rank)) return nullptr;
    return static_cast<const void *const *>(w)[ids[rank]];
}

// A 32-lane native dot (including the scalar floating point decoders)
// cannot be split among eight lanes. Eight waves cover 32 output rows in
// four passes. Use exactly the same tree for direct and grouped jobs.
template<ggml_type T, int VDR, auto Dot>
constexpr bool wide_up = ggml_cuda_type_traits<T>::qi / VDR > 8;

template<ggml_type T, int VDR, auto Dot>
__device__ __forceinline__ void up_block(const void *w, const block_q8_1 *x, block_q8_1 &out,
                                          U k, U clamp) {
    constexpr U lanes = T == GGML_TYPE_MXFP4 ? 4 : wide_up<T,VDR,Dot> ? 32 : 8;
    constexpr U per_pass = lanes == 32 ? 8 : 32;
    const U t = threadIdx.x, lane = t % lanes;
    __shared__ float vals[32];
#pragma unroll 1
    for (U i = t / lanes; i < 32; i += per_pass) {
        const U row = blockIdx.x * 32 + i;
        float sum[1] = {};
        row_sums<T,VDR,Dot,1,lanes,2,spud_quant::affine<T>>(w, x, k, row * (k / ggml_cuda_type_traits<T>::qk),
                                      lane, [](int) { return 0u; }, sum);
#pragma unroll
        for (U step = lanes / 2; step; step /= 2) sum[0] += __shfl_xor(sum[0], step, 32);
        if (!lane) vals[i] = relu2_tanh_clamp(sum[0], __uint_as_float(clamp));
    }
    __syncthreads();
    if (t < 32) pack_even<spud_quant::affine<T>>(vals[t], out);
}

template<ggml_type T, int VDR, auto Dot>
__device__ __forceinline__ void expert_up(const void *w, const unsigned short *ids, const block_q8_1 *x, block_q8_1 *out,
                            U k, U n, U rank, U clamp) {
    w = ranked(w, ids, rank);
    if (!w) return;
    up_block<T,VDR,Dot>(w, x, out[size_t(rank) * (n / 32) + blockIdx.x], k, clamp);
}

// The result of a null address is zero, so the mix can always run.
template<ggml_type T, int VDR, auto Dot>
__device__ __forceinline__ void expert_down(const void *w, const unsigned short *ids, const block_q8_1 *x, float *out,
                              U k, U n, U rank) {
    w = ranked(w, ids, rank);
    const U row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= n) return;
    out += size_t(rank) * n;
    if (w) spud_mmvq<T, VDR, Dot>(w, x + size_t(rank) * (k / 32), out, k, n, 0);
    else if (threadIdx.x % 32 == 0) out[row] = 0.f;
}

// Every slot of a tile that chose one expert. Each job is three u64 words. The
// two pointers stay aligned even for odd slot counts. A nonzero direct count
// denotes a staged expert.
struct ExpertJob { const B *up, *down; U offset, count; };
static_assert(sizeof(ExpertJob) == 24);

// Every block copies one page. No other grid reads these tables until
// completion on the same stream. Read both sources from the immutable
// mapping, never from a table that block zero is updating.
KERNEL void promote_pair(const B **up, const B **down, U old, U id,
                         const B *home_up, const B *home_down,
                         const uint4 *src_up, const uint4 *src_down,
                         uint4 *dst_up, uint4 *dst_down, U nu, U nd) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nu) dst_up[i] = src_up[i];
    else if (i - nu < nd) dst_down[i - nu] = src_down[i - nu];
    if (i == 0) {
        up[old] = home_up; down[old] = home_down;
        up[id] = reinterpret_cast<const B *>(dst_up);
        down[id] = reinterpret_cast<const B *>(dst_down);
    }
}

// Short verification windows use at most 5 x 16 ranks. Give each distinct
// expert one job and reuse its weights across rows. Empty jobs do no work.
KERNEL void nc_verify_jobs(const unsigned short *ids, const B *const *up, const B *const *down,
                           ExpertJob *jobs, U *slots, U n) {
    U i = threadIdx.x;
    if (i >= n) return;
    U id = ids[i], start = 0, count = 0;
    for (U j = 0; j < n; ++j) {
        U v = ids[j];
        start += v < id;
        if (j < i && v == id) {
            jobs[i] = {nullptr, nullptr, 0, 0};
            return;
        }
    }
    for (U j = i; j < n; ++j)
        if (ids[j] == id) slots[start + count++] = j;
    jobs[i] = {up[id], down[id], start, count};
}

// N slots share each weight block. With a panel, the workgroup first copies its
// contiguous 32 up or 4 down rows and reuses them for the whole slot list. A
// panel of up rows leaves each row to one thread, which is the serial order of
// the prompt. Verification keeps the four threads per row of expert_up_mxfp4.
template<bool Up, int N, bool Panel = false, ggml_type T = GGML_TYPE_MXFP4,
         int VDR = QI_MXFP4, auto Dot = dot_mxfp4_whole>
__device__ __forceinline__ void expert_tile(const B *w, const block_q8_1 *x, const U *slots, block_q8_1 *packed,
                                            float *out, U k, U n, U top, U count, U clamp) {
    constexpr U height = Up ? 32 : 4;
    static_assert(!Panel || T == GGML_TYPE_MXFP4);
    constexpr int Lanes = !Up ? 32 : Panel ? 1 : T == GGML_TYPE_MXFP4 ? 4 : 8;
    constexpr bool serial = Up && Panel;
    const U t = threadIdx.x, lane = t % Lanes, local = t / Lanes % height;
    const U row = blockIdx.x * height + local, blocks = k / 32;
    if (blockIdx.x * height >= n || (Up && n % 32)) return;
    __shared__ float vals[N][32];
    constexpr U capacity = Up ? 32 * 24 * 17 : 4 * 128 * 17;
    __shared__ uint4 panel[Panel ? capacity / 16 : 1];
    if constexpr (Panel) {
        const U bytes = min(height, n - blockIdx.x * height) * blocks * 17;
        const B *src = w + size_t(blockIdx.x) * bytes;
        for (U i = t; i < bytes / 16; i += 128) __builtin_memcpy(panel + i, src + i * 16, 16);
        __syncthreads();
    }
    // Down tiles assign a complete wave per output. Return only after
    // the cooperative load. Up tiles are always full groups of 32 rows.
    if constexpr (!Up) if (row >= n) return;
    for (U base = serial ? t / 32 * N : 0; base < count; base += serial ? 4 * N : N) {
        const U m = min(U(N), count - base);
        float sums[N] = {};
        U first[N];
#pragma unroll
        for (U r = 0; r < N; ++r) {
            const U slot = slots[base + min(r, m - 1)];
            first[r] = (Up ? slot / top : slot) * blocks;
        }
        const auto at = [&](int r) { return first[r]; };
        if constexpr (Panel) row_sums<MXFP4_WHOLE, N, Lanes, 1>(panel, x, k, local * blocks, lane, at, sums);
        else row_sums<T, VDR, Dot, N, Lanes, 1, Up && spud_quant::affine<T>>(
            w, x, k, row * (k / ggml_cuda_type_traits<T>::qk), lane, at, sums);
#pragma unroll
        for (U r = 0; r < N; ++r) {
            float v = sums[r];
            if constexpr (serial) {
                if (r < m) pack_even(relu2_tanh_clamp(v, __uint_as_float(clamp)),
                                     packed[size_t(slots[base + r]) * (n / 32) + blockIdx.x]);
            } else if constexpr (Up) {
                if constexpr (Lanes == 8) v += __shfl_xor(v, 4, 32);
                v += __shfl_xor(v, 2, 32);
                v += __shfl_xor(v, 1, 32);
                if (!lane) vals[r][local] = relu2_tanh_clamp(v, __uint_as_float(clamp));
            } else {
                v = wave_sum(v);
                if (!lane && r < m) out[size_t(slots[base + r]) * n + row] = v;
            }
        }
        if constexpr (Up && !Panel) {
            __syncthreads();
            if (t < 32)
                for (U r = 0; r < m; ++r)
                    pack_even<spud_quant::affine<T>>(vals[r][t], packed[size_t(slots[base + r]) * (n / 32) + blockIdx.x]);
            __syncthreads();
        }
    }
}
KERNEL void expert_tile_up_mxfp4(const B *w, const block_q8_1 *x, const U *slots, block_q8_1 *out, U k, U n, U top,
                                 U count, U clamp, U prefill) {
    if (!count) {
        const U job_id = gridDim.y <= 80 ? (blockIdx.y + blockIdx.x / 4) % gridDim.y : blockIdx.y;
        const ExpertJob job = reinterpret_cast<const ExpertJob *>(w)[job_id];
        w = job.up; slots += job.offset; count = job.count;
        if (!count) return;
    }
    if (prefill && k <= 768) expert_tile<true, 4, true>(w, x, slots, out, nullptr, k, n, top, count, clamp);
    else if (count <= 2) expert_tile<true, 2>(w, x, slots, out, nullptr, k, n, top, count, clamp);
    else expert_tile<true, 8>(w, x, slots, out, nullptr, k, n, top, count, clamp);
}
KERNEL void expert_tile_down_mxfp4(const B *w, const block_q8_1 *x, const U *slots, float *out, U k, U n, U count) {
    if (!count) {
        const U job_id = gridDim.y <= 80 ? (blockIdx.y + blockIdx.x / 4) % gridDim.y : blockIdx.y;
        const ExpertJob job = reinterpret_cast<const ExpertJob *>(w)[job_id];
        w = job.down; slots += job.offset; count = job.count;
        if (!count) return;
    }
    if (count > 8 && k <= 4096 && k % 128 == 0 && n % 4 == 0)
        expert_tile<false, 8, true>(w, x, slots, nullptr, out, k, n, 1, count, 0);
    else if (count <= 2) expert_tile<false, 2>(w, x, slots, nullptr, out, k, n, 1, count, 0);
    else expert_tile<false, 8>(w, x, slots, nullptr, out, k, n, 1, count, 0);
}

// Device tables can contain different formats in the two directions. The
// host selects each symbol once per layer. A direct job uses a staged matrix.
#define NC_SINGLE(name, ...) \
KERNEL void expert_up_##name(const void *w, const unsigned short *ids, const block_q8_1 *x, block_q8_1 *out, \
                             U k, U n, U rank, U clamp) { \
    expert_up<__VA_ARGS__>(w, ids, x, out, k, n, rank, clamp); \
} \
KERNEL void expert_down_##name(const void *w, const unsigned short *ids, const block_q8_1 *x, float *out, U k, U n, U rank) { \
    expert_down<__VA_ARGS__>(w, ids, x, out, k, n, rank); \
}

template<bool Up, ggml_type T, int VDR, auto Dot>
__device__ __forceinline__ void expert_slots(const B *w, const block_q8_1 *x, const U *slots, block_q8_1 *packed,
                                         float *out, U k, U n, U top, U count, U clamp) {
    if (!count) {
        const U job_id = gridDim.y <= 80 ? (blockIdx.y + blockIdx.x / 4) % gridDim.y : blockIdx.y;
        const ExpertJob job = reinterpret_cast<const ExpertJob *>(w)[job_id];
        w = Up ? job.up : job.down;
        slots += job.offset;
        count = job.count;
        if (!count) return;
    }
    if constexpr (Up && wide_up<T,VDR,Dot>) {
        for (U i = 0; i < count; ++i) {
            const U slot = slots[i];
            up_block<T,VDR,Dot>(w, x + size_t(slot / top) * (k / 32),
                                packed[size_t(slot) * (n / 32) + blockIdx.x], k, clamp);
            __syncthreads(); // finish reading vals before the next slot
        }
    } else if (count == 1)
        expert_tile<Up, 1, false, T, VDR, Dot>(w, x, slots, packed, out, k, n, top, count, clamp);
    else if (count == 2)
        expert_tile<Up, 2, false, T, VDR, Dot>(w, x, slots, packed, out, k, n, top, count, clamp);
    else
        expert_tile<Up, 4, false, T, VDR, Dot>(w, x, slots, packed, out, k, n, top, count, clamp);
}

#define NC_FORMAT(name, type, dot) \
NC_SINGLE(name, GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1) \
KERNEL void expert_tile_up_##name(const B *w, const block_q8_1 *x, const U *slots, block_q8_1 *out, \
                                  U k, U n, U top, U count, U clamp, U) { \
    expert_slots<true, GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1>( \
        w, x, slots, out, nullptr, k, n, top, count, clamp); \
} \
KERNEL void expert_tile_down_##name(const B *w, const block_q8_1 *x, const U *slots, float *out, U k, U n, U count) { \
    expert_slots<false, GGML_TYPE_##type, VDR_##type##_Q8_1_MMVQ, vec_dot_##dot##_q8_1>( \
        w, x, slots, nullptr, out, k, n, 1, count, 0); \
}

NC_SINGLE(mxfp4, MXFP4_WHOLE)
SPUD_FLOATS(NC_FORMAT) SPUD_TUNED(NC_FORMAT) SPUD_PACKED(NC_FORMAT) SPUD_OTHER_EXCEPT_MX(NC_FORMAT)
#undef NC_FORMAT
#undef NC_SINGLE
#undef MXFP4_WHOLE
}
