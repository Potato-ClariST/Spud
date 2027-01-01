// Standalone CPU overflow control for grouped expert replay. Build against
// the pinned S2 ggml CPU libraries. No linkage to the Spud executable.
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <omp.h>
#include <vector>

struct Matrix {
    const ggml_type_traits_cpu *traits;
    int cols, rows;
    size_t pitch;
    std::vector<unsigned char> data;

    Matrix(ggml_type type, int k, int n, int seed)
        : traits(ggml_get_type_traits_cpu(type)), cols(k), rows(n),
          pitch(ggml_row_size(type, k)), data(256 * n * pitch) {
        if (!traits->vec_dot || traits->vec_dot_type != GGML_TYPE_Q8_K) std::abort();
        const size_t bytes = ggml_type_size(type);
        for (size_t i = 0; i < data.size() / bytes; ++i) {
            auto *b = data.data() + i * bytes;
            for (size_t j = 0; j < bytes; ++j) b[j] = i * 43 + i / 4096 + j * 37 + seed * 71;
            if (type == GGML_TYPE_Q6_K) {
                b[209] = 0x0c;
            } else {
                b[1] = 0x0c;
                if (type != GGML_TYPE_IQ4_XS) b[3] = 0x10;
            }
        }
    }

    void project(int id, const void *q, float *out) const {
        for (int row = 0; row < rows; ++row) {
            const auto *w = data.data() + (id * rows + row) * pitch;
            traits->vec_dot(cols, out + row, 0, w, 0, q, 0, 1);
        }
    }
};

static void measure(ggml_type gu, ggml_type d, const int ids[128][8]) {
    const Matrix gate(gu, 2048, 512, 0), up(gu, 2048, 512, 1), down(d, 512, 2048, 2);
    const auto pack = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    std::vector<unsigned char> input(ggml_row_size(GGML_TYPE_Q8_K, 2048));
    std::vector<unsigned char> hidden(8 * ggml_row_size(GGML_TYPE_Q8_K, 512));
    std::vector<float> x(128 * 2048), y(128 * 8 * 2048);
    for (int i = 0; i < 128 * 2048; ++i)
        x[i] = float((i * 53 + i / 2048 * 23) % 255 - 127) / 128;
    std::printf("%s/%s eight Q8_K experts us", ggml_type_name(gu), ggml_type_name(d));
    for (int round = 0; round <= 5; ++round) {
        const auto start = std::chrono::steady_clock::now();
        for (int t = 0; t < 128; ++t) {
            pack(x.data() + t * 2048, input.data(), 2048);
            #pragma omp parallel for num_threads(8) schedule(static)
            for (int j = 0; j < 8; ++j) {
                if (omp_get_num_threads() != 8) std::abort();
                const int id = ids[t][j];
                float a[512], b[512];
                gate.project(id, input.data(), a);
                up.project(id, input.data(), b);
                for (int i = 0; i < 512; ++i) a[i] *= b[i] / (1.f + std::exp(-a[i]));
                auto *q = hidden.data() + j * (hidden.size() / 8);
                pack(a, q, 512);
                down.project(id, q, y.data() + (8 * t + j) * 2048);
            }
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (round) std::printf(" %.1f", std::chrono::duration<double, std::micro>(elapsed).count() / 128);
        for (float v : y) if (!std::isfinite(v)) std::abort();
    }
    std::puts("");
}

int main() {
    int ids[128][8];
    for (auto &token : ids) for (int &id : token)
        if (std::scanf("%d", &id) != 1 || id < 0 || id > 255) return 1;
    ggml_cpu_init();
    measure(GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, ids);
    measure(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, ids);
    measure(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, ids);
    measure(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, ids);
}
