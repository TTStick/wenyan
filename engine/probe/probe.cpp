// 临时排查：前缀快照恢复之后，输入那一步的 logits 是否还在。
#include "llama.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static llama_context * g_ctx = nullptr;
static llama_batch_ext * g_batch = nullptr;
static const llama_vocab * g_vocab = nullptr;

static std::vector<llama_token> tok(const std::string & text, bool special) {
    int n = -llama_tokenize(g_vocab, text.data(), (int) text.size(), nullptr, 0, false, special);
    std::vector<llama_token> out((size_t) n);
    llama_tokenize(g_vocab, text.data(), (int) text.size(), out.data(), n, false, special);
    return out;
}

static bool feed(const std::vector<llama_seq_id> & seqs, const std::vector<llama_token> & toks, llama_pos pos0,
                 bool want) {
    llama_batch_ext_clear(g_batch);
    for (size_t t = 0; t < toks.size(); ++t) {
        const bool last = want && t + 1 == toks.size();
        for (llama_seq_id seq : seqs) {
            int32_t idx = llama_batch_ext_add_token(g_batch, seq, toks[t]);
            llama_pos p = pos0 + (llama_pos) t;
            llama_batch_ext_set_pos(g_batch, idx, &p);
            llama_batch_ext_set_output_logits(g_batch, idx, last);
        }
    }
    return llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, g_batch) == 0;
}

int main(int argc, char ** argv) {
    const int mode = argc > 2 ? atoi(argv[2]) : 0;  // 0: 无快照 1: 快照恢复
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    g_vocab = llama_model_get_vocab(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_batch = 512;
    cp.n_seq_max = 8;
    cp.n_threads = 8;
    g_ctx = llama_init_from_model(model, cp);
    g_batch = llama_batch_ext_init(g_ctx);
    llama_memory_t mem = llama_get_memory(g_ctx);

    std::vector<llama_token> pre = tok("<|im_start|>user\n你好，请介绍一下你自己。<|im_end|>\n<|im_start|>assistant\n今天有点累", true);
    const size_t base = pre.size();
    printf("prefix %zu tokens\n", base);
    if (!feed({0}, pre, 0, false)) {
        printf("prefill failed\n");
        return 1;
    }
    printf("pos_max after prefill = %d\n", (int) llama_memory_seq_pos_max(mem, 0));

    std::vector<uint8_t> snap;
    if (mode == 1) {
        size_t size = llama_state_seq_get_size(g_ctx, 0);
        snap.resize(size);
        size_t w = llama_state_seq_get_data(g_ctx, snap.data(), snap.size(), 0);
        printf("snapshot size=%zu written=%zu\n", size, w);
        snap.resize(w);
        std::vector<llama_seq_id> seqs = {1, 2};
        for (llama_seq_id s : seqs) {
            llama_memory_seq_rm(mem, s, -1, -1);
            size_t n = llama_state_seq_set_data(g_ctx, snap.data(), snap.size(), s);
            printf("restore seq %d -> %zu, pos_max=%d\n", (int) s, n, (int) llama_memory_seq_pos_max(mem, s));
        }
        if (!feed({1, 2}, {}, base, false)) {
            printf("feed noop failed\n");
        }
        // 恢复之后只喂一个新 token，要 logits
        std::vector<llama_token> one = tok("啦", false);
        if (!feed({1, 2}, one, base, true)) {
            printf("feed one failed\n");
        }
        for (int k = 0; k < 2; ++k) {
            printf("logits_ith(%d) = %p\n", k, (void *) llama_get_logits_ith(g_ctx, k));
        }
    } else {
        std::vector<llama_token> one = tok("啦", false);
        if (!feed({0}, one, base, true)) {
            printf("feed one failed\n");
        }
        printf("logits_ith(0) = %p\n", (void *) llama_get_logits_ith(g_ctx, 0));
    }
    return 0;
}
