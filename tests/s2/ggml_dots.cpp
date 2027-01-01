// Standalone precision check using the same ggml build as Build-Oracle.ps1.
// Spud never links this executable or its libraries.
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <vector>
#include <fstream>

static bool check(ggml_type type, int k, int n, std::ofstream &out) {
    const auto *cpu = ggml_get_type_traits_cpu(type);
    const auto *weights = ggml_get_type_traits(type);
    if (cpu->vec_dot_type != GGML_TYPE_Q8_K || !cpu->vec_dot || !weights->to_float) return false;
    std::vector<float> x(k), w(k);
    for (int i = 0; i < k; ++i) x[i] = float(i * 19 % 41 - 20) / 31;
    std::vector<unsigned char> q(ggml_row_size(cpu->vec_dot_type, k));
    ggml_get_type_traits_cpu(cpu->vec_dot_type)->from_float(x.data(), q.data(), k);
    std::vector<unsigned char> row(ggml_row_size(type, k));
    double err = 0, norm = 0;
    for (int r = 0; r < n; ++r) {
        for (int i = 0; i < k / 256; ++i) {
            auto *block = row.data() + i * weights->type_size;
            for (size_t j = 0; j < weights->type_size; ++j)
                block[j] = (r * (k / 256) + i) * 83 + j * 41 + 31;
            block[1] = type == GGML_TYPE_Q4_K ? 0x20 : 0x24;
            if (type == GGML_TYPE_Q4_K) block[3] = 0x28;
        }
        weights->to_float(row.data(), w.data(), k);
        double ref = 0;
        for (int i = 0; i < k; ++i) ref += double(w[i]) * x[i];
        float dot;
        cpu->vec_dot(k, &dot, 0, row.data(), 0, q.data(), 0, 1);
        if (out.is_open() && !out.write(reinterpret_cast<const char *>(&dot), sizeof(dot))) return false;
        err += (dot - ref) * (dot - ref);
        norm += ref * ref;
    }
    double l2 = std::sqrt(err / norm);
    std::printf("%s %dx%d Q8_K bytes=%zu vs FP32 relative L2=%.9g (diagnostic)\n",
                weights->type_name, k, n, q.size(), l2);
    return std::isfinite(l2);
}

int main(int argc, char **argv) {
    if (argc > 2) return 1;
    std::ofstream out;
    if (argc == 2) {
        out.open(argv[1], std::ios::binary);
        if (!out) return 1;
    }
    ggml_cpu_init();
    bool ok = check(GGML_TYPE_IQ4_XS, 2048, 512, out) && check(GGML_TYPE_Q4_K, 512, 2048, out);
    if (out.is_open()) out.close();
    if (!out) return 1;
    return ok ? 0 : 1;
}
