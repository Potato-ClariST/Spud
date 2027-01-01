// Independent, test-only runner for the pinned llama.cpp mtmd library.
// Arguments: BF16 projector GGUF, PNG/JPEG, raw FP32 embedding output, decoder GGUF.
#include "mtmd-helper.h"
#include <fstream>
#include <vector>
#include <algorithm>
#include <cstring>

static bool snapshot(ggml_tensor *t, bool ask, void *data) {
    if (ask) return !std::strcmp(t->name,"inp_pos_emb") || !std::strcmp(t->name,"layer_out-0")
        || !std::strcmp(t->name,"layer_out-26");
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    std::ofstream out(std::string(static_cast<const char*>(data))+"."+t->name, std::ios::binary);
    out.write(static_cast<const char*>(t->data),ggml_nbytes(t));
    return out.good();
}

// Replay the exact chat IDs around the image, letting mtmd supply its
// positions and embeddings. The final text row predicts the first answer ID.
static bool predict(llama_model *model, mtmd_context *ctx, const mtmd_input_chunk *image,
                    const char *ids_path, const char *output) {
    std::ifstream in(ids_path);
    std::vector<llama_token> ids;
    for (int id; in >> id;) ids.push_back(id);
    auto begin = std::find(ids.begin(),ids.end(),248056);
    auto end = std::find_if(begin,ids.end(),[](int id){return id != 248056;});
    if (end == ids.end() || size_t(end-begin) != mtmd_input_chunk_get_n_tokens(image)) return false;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    auto decoder = llama_init_from_model(model,cp);
    if (!decoder) return false;
    auto batch = llama_batch_ext_init(decoder);
    llama_pos pos = 0;
    auto text = [&](auto first, auto last) {
        llama_batch_ext_clear(batch);
        for (auto it=first; it!=last; ++it,++pos) {
            int row = llama_batch_ext_add_token(batch,0,*it);
            if (row<0 || !llama_batch_ext_set_pos(batch,row,&pos) ||
                !llama_batch_ext_set_output_logits(batch,row,it+1==ids.end())) return false;
        }
        return llama_process(decoder, LLAMA_PROCESS_TYPE_DECODE, batch)==0;
    };
    if (!text(ids.begin(),begin) ||
        mtmd_helper_eval_chunk_single(ctx,decoder,image,pos,0,512,false,&pos) ||
        !text(end,ids.end())) return false;
    auto values = llama_get_logits_ith(decoder,-1);
    if (!values) return false;
    std::ofstream out(output,std::ios::binary);
    out.write(reinterpret_cast<const char*>(values),sizeof(float)*llama_vocab_n_tokens(llama_model_get_vocab(model)));
    llama_batch_ext_free(batch);
    llama_free(decoder);
    return out.good();
}

int main(int argc, char **argv) {
    // Optional trailing arguments: external Q8 PLE, ids.txt, FP32 logits.
    if (argc != 5 && argc != 8) return 1;
    ggml_backend_load_all();
    auto opts = mtmd_context_params_default();
    opts.use_gpu = false;
    opts.warmup = false;
    opts.image_min_tokens = 8;
    opts.image_max_tokens = 256;
    opts.n_threads = 8;
    opts.cb_eval = snapshot;
    opts.cb_eval_user_data = argv[3];
    auto params = llama_model_default_params();
    params.vocab_only = argc == 5;
    params.n_gpu_layers = 0;
    params.use_extra_bufts = false;
    const char *paths[] = {argv[4],argc==8 ? argv[5] : nullptr};
    auto model = argc==5 ? llama_model_load_from_file(argv[4],params)
                         : llama_model_load_from_splits(paths,2,params);
    if (!model) return 7;
    auto ctx = mtmd_init_from_file(argv[1], model, opts);
    if (!ctx) return 2;
    auto bitmap = mtmd_helper_bitmap_init_from_file(ctx, argv[2], false, {}).bitmap;
    if (!bitmap) return 3;
    auto chunks = mtmd_input_chunks_init();
    mtmd_input_part part{nullptr, bitmap};
    const mtmd_input_part *parts[] = {&part};
    if (mtmd_tokenize_from_parts(ctx, chunks, parts, 1, false)) return 4;
    std::ofstream out(argv[3], std::ios::binary);
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const auto chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (mtmd_encode_chunk(ctx, chunk)) return 5;
        out.write(reinterpret_cast<const char *>(mtmd_get_output_embd(ctx)),
                  mtmd_input_chunk_get_n_tokens(chunk)*2048*sizeof(float));
        if (argc==8 && !predict(model,ctx,chunk,argv[6],argv[7])) return 8;
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    mtmd_free(ctx);
    llama_model_free(model);
    return out.good() && out.tellp() > 0 ? 0 : 6;
}
