// Public llama.cpp inference API, no precision overrides. The separate
// --trace-layers diagnostic uses a read-only callback. Never time that mode.
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("stock quality evaluation failed");
}

constexpr int vocab = 248320;

struct ResidualTrace {
    std::ofstream file;
    std::ofstream ffn;
    int layer = 0;
    bool attention = false;

    static bool capture(ggml_tensor *t, bool ask, void *user) {
        auto &s = *static_cast<ResidualTrace *>(user);
        const std::string name(t->name);
        if (s.layer == 23 && s.attention && name != "l_last-23") {
            if (ask) {
                return name == "hc_mixed-23" || name == "hc_gate-23" ||
                       name == "hc_inject-23" || name == "ffn_moe_logits-23" ||
                       name == "ffn_moe_topk-23" || name == "ffn_moe_out-23" ||
                       name == "ffn_shexp_gated-23" || name == "ffn_out-23";
            }
            check(t->nb[0] == 4 && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32));
            s.ffn << name << " " << ggml_nelements(t) << "\n";
            for (int64_t k=0; k<t->ne[3]; ++k)
                for (int64_t j=0; j<t->ne[2]; ++j)
                    for (int64_t i=0; i<t->ne[1]; ++i)
                        s.ffn.write(static_cast<const char *>(t->data) + k*t->nb[3] + j*t->nb[2] +
                                    i*t->nb[1], t->ne[0]*4);
            check(s.ffn.good());
            return true;
        }
        // Layer 23 had the largest same-input residual discrepancy. Also
        // capture its post-attention residual, ignoring reshaped aliases.
        const bool split = s.layer == 23 && !s.attention;
        const std::string wanted = split ? "hc_combine-23" : "l_last-" + std::to_string(s.layer);
        if (ask) return name == wanted;
        check(name == wanted && t->type == GGML_TYPE_F32 &&
              ggml_is_contiguous(t) && ggml_nelements(t) == 256 * 8192);
        if (split) s.attention = true;
        else ++s.layer;
        s.file.write(static_cast<const char *>(t->data), 256 * 8192 * sizeof(float));
        check(s.file.good());
        return true;
    }
};

static double loss(const float *l, llama_token target) {
    check(l && std::all_of(l, l+vocab, [](float f){ return std::isfinite(f); }));
    const float top = *std::max_element(l, l+vocab);
    double sum = 0;
    for (int k=0; k<vocab; ++k) sum += std::exp(double(l[k])-top);
    return std::log(sum) + top - l[target];
}

int main(int argc, char **argv) {
    const bool long_q8 = argc >= 6 && std::string(argv[5]) == "--256k-q8";
    const bool trace = argc == 8 && long_q8 && std::string(argv[6]) == "--trace-layers";
    const bool rows = trace || (argc == 7 && long_q8 && std::string(argv[6]) == "--prefill-rows");
    check(argc == 5 || (argc == 6 && long_q8) || rows);
    std::ifstream inputs(argv[3]);
    std::ofstream report(argv[4]);
    check(inputs.good() && report.good());
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    const char *paths[] = {argv[1], argv[2]};
    auto *model = llama_model_load_from_splits(paths, 2, mp);
    check(model && llama_vocab_n_tokens(llama_model_get_vocab(model)) == vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = long_q8 ? 262144 : 8192;
    cp.n_batch = cp.n_ubatch = 256;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = long_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
    cp.flash_attn_type = long_q8 ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ResidualTrace residual;
    if (trace) {
        residual.file.open(argv[7], std::ios::binary);
        residual.ffn.open(std::string(argv[7]) + ".ffn", std::ios::binary);
        check(residual.file.good() && residual.ffn.good());
        cp.cb_eval = ResidualTrace::capture;
        cp.cb_eval_user_data = &residual;
    }
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx);
    auto *batch = llama_batch_ext_init(ctx);
    std::string name;
    int generate, n;
    report.precision(14);
    while (inputs >> name >> generate >> n) {
        check(n >= 2 && generate >= 0 && n <= int(cp.n_ctx) - generate);
        check(!rows || (generate == 0 && n == 257));
        std::vector<llama_token> ids(n);
        for (auto &id : ids) check((inputs >> id) && id >= 0 && id < vocab);
        if (trace) {
            residual.layer = 0;
            residual.attention = false;
            residual.file.write(reinterpret_cast<const char *>(ids.data()), n * sizeof(llama_token));
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        double nll = 0;
        using clock = std::chrono::steady_clock;
        auto start = clock::now();
        double first = 0;
        for (int p = 0; !rows && p < n + generate - 1;) {
            // Score one next token at a time as in S2 and Spud. Keep normal
            // batched prompt processing for the free-running generation cases.
            const int end = !generate || p >= n ? p+1 : std::min(n, p+256);
            llama_batch_ext_clear(batch);
            for (int j=p; j<end; ++j) {
                llama_pos pos = j;
                int i = llama_batch_ext_add_token(batch, 0, ids[j]);
                check(i >= 0 && llama_batch_ext_set_pos(batch, i, &pos) &&
                    llama_batch_ext_set_output_logits(batch, i, j+1 == end));
            }
            check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
            if (long_q8 && generate && end <= n && end % 4096 == 0)
                std::fprintf(stderr, "stock %s: %d/%d input tokens\n", name.c_str(), end, n);
            if (!generate || end >= n) {
                const float *l = llama_get_logits_ith(ctx, -1);
                if (generate) {
                    check(l && std::all_of(l, l+vocab, [](float f){ return std::isfinite(f); }));
                    auto top = std::max_element(l, l+vocab);
                    ids.push_back(int(top-l));
                    if (end == n) first = std::chrono::duration<double>(clock::now()-start).count();
                    if (ids.back() == 248044 || ids.back() == 248046) break;
                } else {
                    nll += loss(l, ids[end]);
                }
            }
            p = end;
        }
        double elapsed = std::chrono::duration<double>(clock::now()-start).count();
        // Independently score the same targets as one causal prefill tile.
        // Exclude this second pass from the single-step runtime above.
        double prefill_nll = 0;
        std::vector<double> losses;
        std::vector<int> tops;
        if (!generate) {
            check(n-1 <= int(cp.n_ubatch));
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch_ext_clear(batch);
            for (int j=0; j<n-1; ++j) {
                llama_pos pos = j;
                int i = llama_batch_ext_add_token(batch, 0, ids[j]);
                check(i >= 0 && llama_batch_ext_set_pos(batch, i, &pos) &&
                    llama_batch_ext_set_output_logits(batch, i, true));
            }
            check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
            if (trace) check(residual.layer == 40);
            for (int j=0; j<n-1; ++j) {
                const auto * logits = llama_get_logits_ith(ctx, j);
                const auto value = loss(logits, ids[j+1]);
                prefill_nll += value;
                if (rows) {
                    losses.push_back(value);
                    tops.push_back(int(std::max_element(logits, logits+vocab)-logits));
                }
            }
        }
        PROCESS_MEMORY_COUNTERS memory{};
        check(GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)));
        report << "{\"name\":\"" << name << "\",\"tokens\":" << n;
        if (rows) {
            report << ",\"rows\":[";
            for (size_t j=0; j<losses.size(); ++j)
                report << (j ? "," : "") << "[" << losses[j] << "," << tops[j] << "]";
            report << "]";
            elapsed = std::chrono::duration<double>(clock::now()-start).count();
        } else {
            report << ",\"nll\":" << nll;
        }
        if (long_q8) report << ",\"ctx\":262144,\"kv_k\":\"q8\",\"kv_v\":\"q8\"";
        if (!generate) report << ",\"prefill_nll\":" << prefill_nll;
        report << ",\"seconds\":" << elapsed << ",\"ttft\":" << first << ",\"generated\":[";
        for (int i=n;i<int(ids.size());++i) report << (i==n?"":",") << ids[i];
        report << "],\"peak_working_set\":" << memory.PeakWorkingSetSize << "}" << std::endl;
        check(report.good());
    }
    check(inputs.eof());
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
