// Opt-in diagnostic for the pinned CPU build in docs/numerical-validation.md.
// Read the active graph via the public scheduler hook. Never link it into Spud.
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

static void require(bool ok, const char *why) {
    if (!ok) {
        std::fprintf(stderr, "trace failure: %s\n", why);
        std::exit(1);
    }
}

static char *row(const ggml_tensor *t, int64_t i, int64_t j = 0, int64_t k = 0) {
    return static_cast<char *>(t->data) + i*t->nb[1] + j*t->nb[2] + k*t->nb[3];
}

// Optional precision control. After a one-token quantized projection, re-evaluate
// just that node with ggml's own dequantizer and the original float activations.
// The CPU scheduler has synchronized the node and has not run consumers yet.
static void project(ggml_tensor *dst) {
    const auto *w = dst->src[0], *x = dst->src[1];
    const auto unpack = ggml_get_type_traits(w->type)->to_float;
    const bool routed = dst->op == GGML_OP_MUL_MAT_ID;
    require(unpack && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        x->nb[0] == 4 && dst->nb[0] == 4 && x->ne[0] == w->ne[0] &&
        dst->ne[0] == w->ne[1] && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        x->ne[2] == 1 && x->ne[3] == 1 && w->ne[3] == 1, "projection shape");
    const int32_t *ids = nullptr;
    if (routed) {
        auto *s = dst->src[2];
        require(s->type == GGML_TYPE_I32 && s->nb[0] == 4 && s->ne[0] == dst->ne[1] &&
            (x->ne[1] == 1 || x->ne[1] == dst->ne[1]), "route shape");
        ids = static_cast<int32_t *>(s->data);
    } else {
        require(w->ne[2] == 1 && x->ne[1] == 1 && dst->ne[1] == 1, "dense shape");
    }
    std::vector<float> tmp(w->ne[0]);
    for (int64_t i = 0; i < dst->ne[1]; ++i) {
        const int e = ids ? ids[i] : 0;
        require(e >= 0 && e < w->ne[2], "expert index");
        const auto *input = reinterpret_cast<const float *>(row(x, i % x->ne[1]));
        auto *out = reinterpret_cast<float *>(row(dst, i));
        for (int64_t r = 0; r < w->ne[1]; ++r) {
            unpack(row(w, r, e), tmp.data(), w->ne[0]);
            double dot = 0;
            for (size_t j = 0; j < tmp.size(); ++j) dot += double(input[j])*tmp[j];
            out[r] = float(dot);
        }
    }
}

struct Trace {
    std::ofstream out;
    bool aligned, bf16, active = false, checked = false;
    int pos = 0, projections = 0;

    void save(const std::string &name, const ggml_tensor *t) {
        require((t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32) && t->nb[0] == 4, name.c_str());
        out << pos << ' ' << name << (t->type == GGML_TYPE_F32 ? " f " : " i ") << ggml_nelements(t) << '\n';
        for (int64_t k = 0; k < t->ne[3]; ++k)
            for (int64_t j = 0; j < t->ne[2]; ++j)
                for (int64_t i = 0; i < t->ne[1]; ++i)
                    out.write(row(t, i, j, k), t->ne[0]*4);
    }

    static bool visit(ggml_tensor *t, bool ask, void *user) {
        auto &s = *static_cast<Trace *>(user);
        if (!s.active) return false;
        static const std::set<std::string> names = {
            "hc_gate", "hc_inject", "hc_mixed", "hc_combine", "l_last", "ple_embd", "ple_gate",
            "ple_conv_out", "beta_alpha", "q_conv_predelta", "k_conv_predelta", "final_output",
            "Qcur_reshaped", "gate_reshaped", "attn_gated", "indexer_k_raw", "indexer_pool_k_new",
            "kq_mask_qsa", "ffn_moe_logits", "ffn_moe_topk", "ffn_moe_weights_norm",
            "shared_expert_gate_sigmoid", "ffn_out"
        };
        const std::string name(t->name);
        const bool ple = t->op == GGML_OP_GET_ROWS &&
            std::strcmp(t->src[0]->name, "per_layer_token_embd.weight") == 0;
        const bool redo = s.aligned && (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) &&
            (ggml_is_quantized(t->src[0]->type) || (s.bf16 && t->src[0]->type == GGML_TYPE_BF16));
        const auto op = name.substr(0, name.find('-'));
        const bool wanted = names.count(op) != 0 ||
            (s.pos >= 2050 && (op == "indexer_q" || op == "indexer_k" || op == "indexer_score"));
        if (ask) return wanted || ple || redo;
        if (redo) {
            project(t);
            ++s.projections;
        }
        if (ple) {
            require(t->src[0]->type == GGML_TYPE_Q8_0 && t->src[0]->ne[0] == 128 &&
                t->src[0]->ne[1] == 160003584 && ggml_nelements(t->src[1]) == 16, "external Q8_0 PLE");
            s.save("ple_rows", t->src[1]);
            s.checked = true;
        }
        if (wanted) s.save(name, t);
        return true;
    }
};

int main(int argc, char **argv) {
    require(argc == 7, "decoder.gguf ple.gguf_file ids.txt output.bin stock|aligned|float|score threads");
    const std::string mode(argv[5]);
    const bool score = mode == "score";
    require(score || mode == "stock" || mode == "aligned" || mode == "float", "mode");
    Trace trace{std::ofstream(argv[4], std::ios::binary), mode == "aligned" || mode == "float", mode == "float"};
    require(trace.out.good(), "output");
    std::ifstream file(argv[3]);
    std::vector<llama_token> ids;
    std::vector<int> take;
    int id, capture;
    while (file >> id >> capture) {
        require(id >= 0 && id < 248320 && (capture == 1 || (mode == "stock" && capture == 0)), "token");
        ids.push_back(id);
        take.push_back(capture);
    }
    require(file.eof() && !ids.empty() && ids.size() <= 4096, "fixture");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    const char *paths[] = {argv[1], argv[2]};
    auto *model = llama_model_load_from_splits(paths, 2, mp);
    require(model && llama_vocab_n_tokens(llama_model_get_vocab(model)) == 248320, "UD model");
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 256;
    cp.n_threads = cp.n_threads_batch = std::atoi(argv[6]);
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (!score) {
        cp.cb_eval = Trace::visit;
        cp.cb_eval_user_data = &trace;
    }
    auto *ctx = llama_init_from_model(model, cp);
    require(ctx, "context");
    auto *batch = llama_batch_ext_init(ctx);
    for (size_t p = 0; p < ids.size();) {
        llama_batch_ext_clear(batch);
        trace.active = take[p] != 0;
        trace.pos = int(p);
        trace.checked = false;
        size_t end = p+1;
        while (!trace.active && end < ids.size() && !take[end] && end-p < cp.n_batch) ++end;
        for (size_t j = p; j < end; ++j) {
            llama_pos pos = int(j);
            const int i = llama_batch_ext_add_token(batch, 0, ids[j]);
            require(i >= 0 && llama_batch_ext_set_pos(batch, i, &pos) &&
                llama_batch_ext_set_output_logits(batch, i, j+1 == end), "batch");
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode");
        if (trace.active) {
            const auto *logits = llama_get_logits_ith(ctx, 0);
            require((score || trace.checked) && logits, "missing PLE or logits");
            trace.out << p << " logits f 248320\n";
            trace.out.write(reinterpret_cast<const char *>(logits), 248320*4);
            trace.out.flush();
            require(trace.out.good(), "output write");
        }
        std::fprintf(stderr, "through %zu, aligned projections %d\n", end, trace.projections);
        p = end;
    }
    require(!trace.aligned || trace.projections > 0, "missing precision control");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
