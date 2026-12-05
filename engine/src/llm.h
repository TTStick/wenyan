#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "chat.h"
#include "llama.h"

namespace wenyan {

struct GenParams {
    int      n_max_tokens   = 48;
    float    temperature    = 0.7f;
    float    top_p          = 0.8f;
    int      top_k          = 40;
    float    repeat_penalty = 1.05f;
    uint32_t seed           = LLAMA_DEFAULT_SEED;
};

struct SampleResult {
    std::string text;         // 截断后的最终文本
    int         n_gen_tokens = 0;
    std::string stop;         // eos | limit | cancel | cut | error
};

struct RunResult {
    std::vector<SampleResult> samples;
    int    n_prompt_tokens = 0;  // 每个样本实际计算的输入 token 数，不含常驻前缀
    double prefill_ms       = 0.0;
    double decode_ms        = 0.0;
};

// 一条常驻的提示词前缀：某个"风格 × 任务"的说明文字算过一次就留在缓存里，
// 之后每个请求只在它后面接上用户这次输入的内容。
// snapshot 是前缀刚算完时的缓存状态。混合缓存（如 Qwen3.5 的注意力 + 滑动窗口）不支持
// 序列复制，只能靠它把前缀快速恢复到每个候选序列上。
struct Prefix {
    std::string              key;
    llama_seq_id             seq = -1;
    std::vector<llama_token> tokens;
    std::string              tail;      // 输入之后要补上的模板文字
    bool                     prefill = false;  // 输入是否写进助手消息的开头
    uint64_t                 last_used = 0;
    std::vector<uint8_t>     snapshot;
};

class Llm {
public:
    // 每条序列能用的上下文 = n_ctx / kMaxSeq。前缀约 500–850 token，加上最长 512 token 的输出，
    // 单条序列至少要 1400 个位置。三张风格卡各四个任务就要十几条常驻序列，
    // 所以 32k 上下文配 16 条序列，每条 2048 个位置：既放得下前缀，也不会互相挤掉。
    static constexpr int kMaxSeq = 16;

    Llm() = default;
    ~Llm();
    Llm(const Llm &) = delete;
    Llm & operator=(const Llm &) = delete;

    bool load(const std::string & model_path, int n_ctx, int n_threads, int n_gpu_layers, bool trace);

    const llama_vocab * vocab() const { return vocab_; }
    std::string model_desc() const;
    uint32_t n_ctx() const { return ctx_ ? llama_n_ctx(ctx_) : 0; }

    // 按聊天模板把消息排好版，拆成占位符之前的部分（前缀）和之后的部分（尾部）。
    // 占位符所在的消息就是放用户输入的位置。拆不开时返回 false。
    bool split_template(const std::vector<common_chat_msg> & msgs, bool continue_final, std::string & prefix,
                        std::string & tail) const;

    // 取得（必要时新建）一条前缀。新建时会把前缀算进缓存。
    Prefix * ensure_prefix(const std::string & key, const std::string & prefix_text, const std::string & tail,
                           bool prefill, std::string & err);

    // 丢掉一条前缀，释放它占的缓存。
    void drop_prefix(const std::string & key);
    void drop_prefixes_with_key_prefix(const std::string & key_prefix);
    // 按条件丢前缀（换风格卡时丢掉别的卡的动作条前缀，不然序列槽不够）。
    void drop_prefixes_where(const std::function<bool(const std::string &)> & pred);

    // 在前缀后接上 input，独立采样 n_samples 次。各样本把前缀缓存复制一份、并行解码，
    // 所以三个候选的耗时接近一个。无论成败，结束后都会撤掉这次的临时缓存，前缀保持可复用。
    //   on_delta：某个样本产生了一段完整 UTF-8 文本时回调（alt 是样本序号）。
    //   stop_at：对"某个样本到目前为止的可见文本"判断是否该停，返回 -1 表示继续，否则返回保留的长度。
    //   cancelled：每一步之间检查一次，返回 true 就停。
    RunResult run(Prefix & prefix, const std::string & input, const GenParams & params, int n_samples,
                  const std::function<void(int alt, const std::string & delta)> & on_delta,
                  const std::function<int64_t(const std::string &)> & stop_at, const std::function<bool()> & cancelled,
                  std::string & err);

    std::vector<std::pair<std::string, size_t>> prefix_sizes() const;
    uint64_t total_generated() const { return total_generated_; }
    uint64_t total_requests() const { return total_requests_; }

private:
    struct Alt;

    std::vector<llama_token> tokenize(const std::string & text, bool add_special, bool parse_special) const;
    llama_seq_id alloc_seq();
    void free_seq(llama_seq_id seq);
    bool prefill_tokens(llama_seq_id seq, const std::vector<llama_token> & toks);
    // 把一条序列的缓存状态存进 snapshot；失败（例如不支持的缓存类型）返回 false。
    bool capture_snapshot(llama_seq_id seq, std::vector<uint8_t> & snapshot);
    // 把 snapshot 恢复到一条序列上。
    bool restore_snapshot(llama_seq_id seq, const std::vector<uint8_t> & snapshot);
    // 一段输入同时喂给多个序列；want_logits 为 true 时最后一组 token 要 logits。
    // batch_rows 非空时，写入每个序列最后一个 token 的批内序号（采样时要用这个序号）。
    bool decode_shared(const std::vector<llama_seq_id> & seqs, const std::vector<llama_token> & toks, llama_pos pos0,
                       bool want_logits, std::string & err, std::vector<int32_t> * batch_rows = nullptr);
    // 每个序列喂一个 token，全都要 logits。
    bool decode_step(const std::vector<llama_seq_id> & seqs, const std::vector<llama_token> & toks, llama_pos pos);
    size_t cached_tokens() const;
    bool make_room(size_t cells, int seqs_needed, const Prefix * keep);
    bool evict_lru(const Prefix * keep);
    llama_sampler * make_sampler(const GenParams & params, uint32_t seed);
    bool advance(Alt & alt, const std::string & piece, const std::function<int64_t(const std::string &)> & stop_at,
                 std::string & delta);

    llama_model *    model_     = nullptr;
    llama_context *  ctx_       = nullptr;
    llama_memory_t   mem_       = nullptr;
    const llama_vocab * vocab_  = nullptr;
    llama_batch_ext * batch_    = nullptr;
    common_chat_templates_ptr templates_;
    std::unordered_map<std::string, Prefix> prefixes_;
    std::vector<bool> seq_used_;
    uint64_t tick_           = 0;
    uint64_t total_generated_ = 0;
    uint64_t total_requests_  = 0;
    bool     trace_           = false;
};

}  // namespace wenyan
