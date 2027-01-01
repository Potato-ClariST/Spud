// Standalone native Windows probe. No Spud runtime or model dependencies.
// Build against the installed rocPRIM headers (MIT, Advanced Micro Devices).
#include <hip/hip_runtime.h>
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/device/device_reduce.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

template<class F> static double median_us(F run) {
    using clock = std::chrono::steady_clock;
    std::array<double, 11> samples;
    for (int i = 0; i < 8; ++i) run();
    check(hipDeviceSynchronize());
    for (auto &t : samples) {
        auto start = clock::now();
        for (int j = 0; j < 50; ++j) run();
        check(hipDeviceSynchronize());
        t = std::chrono::duration<double, std::micro>(clock::now() - start).count() / 50;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size()/2];
}

static void probe(unsigned n) {
    constexpr unsigned k = 512;
    std::vector<float> scores(n);
    std::vector<unsigned> ids(n), expected(n), got(k);
    std::iota(ids.begin(), ids.end(), 0u);
    const size_t bytes = 2*n*sizeof(float) + (2*n+k)*sizeof(unsigned);
    void *arena = nullptr, *scratch = nullptr;
    check(hipMalloc(&arena, bytes));
    auto *in = static_cast<float *>(arena), *sorted = in+n;
    auto *indices = reinterpret_cast<unsigned *>(sorted+n);
    auto *ranked = indices+n, *selected = ranked+n;
    check(hipMemcpy(indices, ids.data(), n*sizeof(unsigned), hipMemcpyHostToDevice));
    size_t pairs = 0, keys = 0, red = 0;
    auto select = [&] {
        check(rocprim::radix_sort_pairs_desc(scratch, pairs, in, sorted, indices, ranked, n));
        check(rocprim::radix_sort_keys(scratch, keys, ranked, selected, k, 0, 16));
    };
    auto reduce = [&] {
        check(rocprim::reduce(scratch, red, in, sorted, 0.f, n, rocprim::maximum<float>()));
    };
    select();
    reduce();
    const auto temporary = std::max({pairs, keys, red});
    check(hipMalloc(&scratch, temporary));
    for (bool ties : {true, false}) {
        for (unsigned i = 0; i < n; ++i)
            scores[i] = ties ? 0.f : float((i*2654435761u >> 16) % 137);
        check(hipMemcpy(in, scores.data(), n*sizeof(float), hipMemcpyHostToDevice));
        expected = ids;
        std::stable_sort(expected.begin(), expected.end(),
                         [&](unsigned i, unsigned j) { return scores[i] > scores[j]; });
        std::sort(expected.begin(), expected.begin()+k);
        select();
        check(hipMemcpy(got.data(), selected, k*sizeof(unsigned), hipMemcpyDeviceToHost));
        if (!std::equal(got.begin(), got.end(), expected.begin())) std::exit(2);
        reduce();
        float maximum;
        check(hipMemcpy(&maximum, sorted, sizeof(float), hipMemcpyDeviceToHost));
        if (maximum != *std::max_element(scores.begin(), scores.end())) std::exit(3);
    }
    const double selection = median_us(select);
    const double reduction = median_us(reduce);
    std::printf("n=%u buffers=%zu pairs=%zu keys=%zu max=%zu select_us=%.3f max_us=%.3f\n",
                n, bytes, pairs, keys, red, selection, reduction);
    check(hipFree(scratch));
    check(hipFree(arena));
}

#ifndef __HIP_DEVICE_COMPILE__
int main() {
    hipDeviceProp_t info{};
    check(hipGetDeviceProperties(&info, 0));
    std::printf("%s %s\n", info.name, info.gcnArchName);
    for (unsigned n : {513u, 8192u, 65536u}) probe(n);
    return 0;
}
#endif
