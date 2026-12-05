#include "llm.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace wenyan {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point & t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool is_eog(const llama_vocab * vocab, llama_token tok) {
    return llama_vocab_is_eog(vocab, tok) || tok == llama_vocab_eot(vocab);
}

// 去掉模型可能带上的 <think>…</think>。还在思考中时返回空串。
std::string strip_think(const std::string & raw) {
    static const std::string kOpen = "<think>";
    static const std::string kClose = "</think>";
    size_t i = 0;
    while (i < raw.size() && (raw[i] == ' ' || raw[i] == '\n' || raw[i] == '\r' || raw[i] == '\t')) {
        ++i;
    }
    const size_t rest = raw.size() - i;
    if (raw.compare(i, kOpen.size(), kOpen) == 0) {
        size_t e = raw.find(kClose, i + kOpen.size());
        if (e == std::string::npos) {
            return "";
        }
        size_t s = e + kClose.size();
        while (s < raw.size() && (raw[s] == '\n' || raw[s] == '\r')) {
            ++s;
        }
        return raw.substr(s);
    }
    // "<think" 这种还没写完的开头，也先当作在思考。
    size_t common = 0;
    while (common < rest && common < kOpen.size() && raw[i + common] == kOpen[common]) {
        ++common;
    }
    if (rest < kOpen.size() && common == rest && rest > 0) {
        return "";
    }
    return raw;
}

// s 开头有多少字节是完整的 UTF-8 字符。末尾没写完的多字节字符先不发出去。
size_t utf8_complete_len(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char) s[i];
        size_t len = c < 0x80 ? 1 : ((c >> 5) == 0x6 ? 2 : ((c >> 4) == 0xE ? 3 : ((c >> 3) == 0x1E ? 4 : 0)));
        if (len == 0) {
            ++i;  // 落单的字节，当作已经完整
            continue;
        }
        if (i + len > s.size()) {
            break;
        }
        i += len;
    }
    return i;
}

}  // namespace

// 一次采样里的全部状态。
struct Llm::Alt {
    llama_sampler * smpl = nullptr;
    std::string    raw;      // 模型吐出的全部字节
    std::string    visible;  // 去掉思考块、并且 UTF-8 完整的部分
    SampleResult   result;
    bool           done = false;
};

Llm::~Llm() {
    if (batch_) {
        llama_batch_ext_free(batch_);
    }
    templates_.reset();
    if (ctx_) {
        llama_free(ctx_);
    }
    if (model_) {
        llama_model_free(model_);
    }
}

bool Llm::load(const std::string & model_path, int n_ctx, int n_threads, int n_gpu_layers, bool trace) {
    trace_ = trace;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    model_ = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model_) {
        return false;
    }
    vocab_ = llama_model_get_vocab(model_);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = 512;
    cp.n_seq_max = kMaxSeq;
    cp.n_threads = n_threads > 0 ? n_threads : 4;
    cp.n_threads_batch = cp.n_threads;
    ctx_ = llama_init_from_model(model_, cp);
    if (!ctx_) {
        return false;
    }
    mem_ = llama_get_memory(ctx_);
    batch_ = llama_batch_ext_init(ctx_);
    templates_ = common_chat_templates_init(model_, "");
    seq_used_.assign((size_t) kMaxSeq, false);
    return true;
}

std::string Llm::model_desc() const {
    char buf[512];
    if (model_ && llama_model_desc(model_, buf, sizeof(buf)) > 0) {
        return buf;
    }
    return "";
}

std::vector<llama_token> Llm::tokenize(const std::string & text, bool add_special, bool parse_special) const {
    if (text.empty()) {
        return {};
    }
    int32_t len = (int32_t) text.size();
    int n = -llama_tokenize(vocab_, text.data(), len, nullptr, 0, add_special, parse_special);
    if (n <= 0) {
        return {};
    }
    std::vector<llama_token> toks((size_t) n);
    if (llama_tokenize(vocab_, text.data(), len, toks.data(), n, add_special, parse_special) < 0) {
        return {};
    }
    return toks;
}

bool Llm::split_template(const std::vector<common_chat_msg> & msgs, bool continue_final, std::string & prefix,
                         std::string & tail) const {
    static const std::string kPlaceholder = "\xE2\x9F\xA6USER_TEXT\xE2\x9F\xA7";  // ⟦USER_TEXT⟧
    prefix.clear();
    tail.clear();
    if (!templates_) {
        return false;
    }
    common_chat_templates_inputs inputs;
    inputs.messages = msgs;
    inputs.use_jinja = true;
    inputs.enable_thinking = false;
    if (continue_final) {
        inputs.add_generation_prompt = false;
        inputs.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
    }
    common_chat_params params = common_chat_templates_apply(templates_.get(), inputs);
    bool found = false;
    for (const auto & part : params.prompt.parts) {
        if (found) {
            tail += part.text;
            continue;
        }
        // 占位符可能出现在最后一个输入部分的任意位置。
        size_t pos = part.text.find(kPlaceholder);
        if (pos == std::string::npos) {
            prefix += part.text;
            continue;
        }
        prefix += part.text.substr(0, pos);
        tail += part.text.substr(pos + kPlaceholder.size());
        found = true;
    }
    return found;
}

llama_seq_id Llm::alloc_seq() {
    for (size_t i = 0; i < seq_used_.size(); ++i) {
        if (!seq_used_[i]) {
            seq_used_[i] = true;
            return (llama_seq_id) i;
        }
    }
    return -1;
}

void Llm::free_seq(llama_seq_id seq) {
    if (seq >= 0 && (size_t) seq < seq_used_.size()) {
        llama_memory_seq_rm(mem_, seq, -1, -1);
        seq_used_[(size_t) seq] = false;
    }
}

bool Llm::decode_shared(const std::vector<llama_seq_id> & seqs, const std::vector<llama_token> & toks, llama_pos pos0,
                        bool want_logits, std::string & err, std::vector<int32_t> * batch_rows) {
    const int n = (int) seqs.size();
    const int chunk = std::max(1, 256 / n);
    int done = 0;
    while (done < (int) toks.size()) {
        const int cnt = std::min(chunk, (int) toks.size() - done);
        llama_batch_ext_clear(batch_);
        for (int t = 0; t < cnt; ++t) {
            const bool last = want_logits && (done + t == (int) toks.size() - 1);
            for (int s = 0; s < n; ++s) {
                int32_t idx = llama_batch_ext_add_token(batch_, seqs[s], toks[done + t]);
                llama_pos pos = pos0 + done + t;
                if (idx < 0 || !llama_batch_ext_set_pos(batch_, idx, &pos)
                    || !llama_batch_ext_set_output_logits(batch_, idx, last)) {
                    err = "批处理构建失败";
                    return false;
                }
                if (last && batch_rows) {
                    (*batch_rows)[(size_t) s] = idx;
                }
            }
        }
        if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
            err = "输入计算失败";
            return false;
        }
        done += cnt;
    }
    return true;
}

bool Llm::decode_step(const std::vector<llama_seq_id> & seqs, const std::vector<llama_token> & toks, llama_pos pos) {
    llama_batch_ext_clear(batch_);
    for (size_t k = 0; k < seqs.size(); ++k) {
        int32_t idx = llama_batch_ext_add_token(batch_, seqs[k], toks[k]);
        if (idx < 0 || !llama_batch_ext_set_pos(batch_, idx, &pos) || !llama_batch_ext_set_output_logits(batch_, idx, true)) {
            return false;
        }
    }
    return llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) == 0;
}

bool Llm::prefill_tokens(llama_seq_id seq, const std::vector<llama_token> & toks) {
    llama_memory_seq_rm(mem_, seq, -1, -1);
    std::string err;
    return decode_shared({seq}, toks, 0, false, err);
}

bool Llm::capture_snapshot(llama_seq_id seq, std::vector<uint8_t> & snapshot) {
    const size_t size = llama_state_seq_get_size(ctx_, seq);
    if (size == 0) {
        return false;
    }
    snapshot.resize(size);
    const size_t written = llama_state_seq_get_data(ctx_, snapshot.data(), snapshot.size(), seq);
    if (written == 0) {
        snapshot.clear();
        return false;
    }
    snapshot.resize(written);
    return true;
}

bool Llm::restore_snapshot(llama_seq_id seq, const std::vector<uint8_t> & snapshot) {
    if (snapshot.empty()) {
        return false;
    }
    llama_memory_seq_rm(mem_, seq, -1, -1);
    return llama_state_seq_set_data(ctx_, snapshot.data(), snapshot.size(), seq) > 0;
}

size_t Llm::cached_tokens() const {
    size_t used = 0;
    for (const auto & kv : prefixes_) {
        used += kv.second.tokens.size();
    }
    return used;
}

static size_t count_free_seqs(const std::vector<bool> & used) {
    size_t n = 0;
    for (bool u : used) {
        if (!u) {
            ++n;
        }
    }
    return n;
}

bool Llm::evict_lru(const Prefix * keep) {
    Prefix * victim = nullptr;
    for (auto & kv : prefixes_) {
        if (&kv.second == keep) {
            continue;
        }
        if (!victim || kv.second.last_used < victim->last_used) {
            victim = &kv.second;
        }
    }
    if (!victim) {
        return false;
    }
    if (trace_) {
        fprintf(stderr, "[llm] 缓存不够，丢掉前缀 %s\n", victim->key.c_str());
    }
    drop_prefix(victim->key);
    return true;
}

bool Llm::make_room(size_t cells, int seqs_needed, const Prefix * keep) {
    while (cached_tokens() + cells > (size_t) llama_n_ctx(ctx_) || (int) count_free_seqs(seq_used_) < seqs_needed) {
        if (!evict_lru(keep)) {
            return false;
        }
    }
    return true;
}

Prefix * Llm::ensure_prefix(const std::string & key, const std::string & prefix_text, const std::string & tail,
                            bool prefill, std::string & err) {
    auto it = prefixes_.find(key);
    if (it != prefixes_.end()) {
        it->second.last_used = ++tick_;
        return &it->second;
    }
    std::vector<llama_token> toks = tokenize(prefix_text, false, true);
    if (toks.empty()) {
        err = "前缀为空";
        return nullptr;
    }
    // 单条序列的位置数 = n_ctx / kMaxSeq；前缀加最长的输出必须放得下。
    const size_t per_seq = (size_t) llama_n_ctx(ctx_) / (size_t) kMaxSeq;
    if (toks.size() + 640 > per_seq) {
        err = "风格卡的示例太多，提示词超过单条序列的容量（" + std::to_string(toks.size()) + " / "
            + std::to_string(per_seq) + " token），请精简示例";
        return nullptr;
    }
    if (!make_room(toks.size() + 1024, 1, nullptr)) {
        err = "缓存放不下这条前缀";
        return nullptr;
    }
    llama_seq_id seq = alloc_seq();
    if (seq < 0) {
        err = "没有空闲的会话";
        return nullptr;
    }
    Prefix p;
    p.key = key;
    p.seq = seq;
    p.tokens = std::move(toks);
    p.tail = tail;
    p.prefill = prefill;
    p.last_used = ++tick_;

    auto t0 = Clock::now();
    if (!prefill_tokens(seq, p.tokens)) {
        free_seq(seq);
        err = "前缀计算失败";
        return nullptr;
    }
    // 存一份快照，之后每个候选序列都从它恢复，省得重算这段前缀。
    const bool snapped = capture_snapshot(seq, p.snapshot);
    if (trace_) {
        fprintf(stderr, "[llm] 新前缀 %s：%zu 个 token，%.0f ms，快照 %.1f MB（%s）\n", key.c_str(), p.tokens.size(),
                ms_since(t0), (double) p.snapshot.size() / 1e6, snapped ? "ok" : "不可用，改为重算");
    }
    return &prefixes_.emplace(key, std::move(p)).first->second;
}

void Llm::drop_prefix(const std::string & key) {
    auto it = prefixes_.find(key);
    if (it == prefixes_.end()) {
        return;
    }
    free_seq(it->second.seq);
    prefixes_.erase(it);
}

void Llm::drop_prefixes_where(const std::function<bool(const std::string &)> & pred) {
    std::vector<std::string> keys;
    for (const auto & kv : prefixes_) {
        if (pred(kv.first)) {
            keys.push_back(kv.first);
        }
    }
    for (const auto & k : keys) {
        drop_prefix(k);
    }
}

void Llm::drop_prefixes_with_key_prefix(const std::string & key_prefix) {
    std::vector<std::string> keys;
    for (const auto & kv : prefixes_) {
        if (kv.first.compare(0, key_prefix.size(), key_prefix) == 0) {
            keys.push_back(kv.first);
        }
    }
    for (const auto & k : keys) {
        drop_prefix(k);
    }
}

llama_sampler * Llm::make_sampler(const GenParams & p, uint32_t seed) {
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (p.temperature <= 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        return chain;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    if (p.repeat_penalty != 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(n_vocab, 64, p.repeat_penalty, 0.0f, 0.0f));
    }
    if (p.top_k > 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(p.top_k));
    }
    if (p.top_p < 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(p.top_p, 1));
    }
    llama_sampler_chain_add(chain, llama_sampler_init_temp(p.temperature));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    return chain;
}

// 把新的一段文本并入样本，更新可见文本，判断是否该停。返回 true 表示停。
bool Llm::advance(Alt & alt, const std::string & piece, const std::function<int64_t(const std::string &)> & stop_at,
                  std::string & delta) {
    delta.clear();
    alt.raw += piece;
    const std::string stripped = strip_think(alt.raw);
    const size_t complete = utf8_complete_len(stripped);
    if (complete <= alt.visible.size()) {
        return false;
    }
    std::string grown = stripped.substr(0, complete);
    size_t keep = grown.size();
    const int64_t cut = stop_at ? stop_at(grown) : -1;
    if (cut >= 0) {
        keep = std::min((size_t) cut, grown.size());
    }
    if (keep > alt.visible.size()) {
        delta = grown.substr(alt.visible.size(), keep - alt.visible.size());
    }
    alt.visible = grown.substr(0, keep);
    alt.result.text = alt.visible;
    return cut >= 0;
}

RunResult Llm::run(Prefix & prefix, const std::string & input, const GenParams & params, int n_samples,
                   const std::function<void(int alt, const std::string & delta)> & on_delta,
                   const std::function<int64_t(const std::string &)> & stop_at, const std::function<bool()> & cancelled,
                   std::string & err) {
    RunResult res;
    err.clear();
    if (!ctx_) {
        err = "模型没有加载";
        return res;
    }
    const llama_pos base = (llama_pos) prefix.tokens.size();
    if (llama_memory_seq_pos_max(mem_, prefix.seq) + 1 != base) {
        // 缓存里的前缀没了（被清过），重算一次。
        if (!prefill_tokens(prefix.seq, prefix.tokens)) {
            err = "前缀重算失败";
            return res;
        }
    }

    std::vector<llama_token> in = tokenize(input, false, false);
    if (!prefix.prefill) {
        std::vector<llama_token> tail_tokens = tokenize(prefix.tail, false, true);
        in.insert(in.end(), tail_tokens.begin(), tail_tokens.end());
    }
    if (in.empty()) {
        err = "输入为空";
        return res;
    }

    // 每个样本一条临时序列，各带一份前缀缓存的副本。
    std::vector<llama_seq_id> seqs;
    size_t reserved = 0;
    for (int i = 0; i < n_samples; ++i) {
        const size_t cells = (size_t) base + in.size() + (size_t) params.n_max_tokens + 16;
        if (!make_room(reserved + cells, 1, &prefix)) {
            break;
        }
        llama_seq_id seq = alloc_seq();
        if (seq < 0) {
            break;
        }
        seqs.push_back(seq);
        reserved += cells;
    }
    auto release = [&]() {
        for (llama_seq_id seq : seqs) {
            free_seq(seq);
        }
    };
    if (seqs.empty()) {
        err = "缓存空间不够";
        return res;
    }
    // 每个候选序列先拿到同一份前缀：优先用快照恢复，快照不可用就重算一遍这段前缀。
    auto t_prep = Clock::now();
    for (llama_seq_id seq : seqs) {
        const bool restored = restore_snapshot(seq, prefix.snapshot);
        if (trace_) {
            fprintf(stderr, "[llm] 恢复 seq %d <- 快照：%s，pos_max=%d\n", (int) seq, restored ? "ok" : "跳过",
                    (int) llama_memory_seq_pos_max(mem_, seq));
        }
        if (!restored && !prefill_tokens(seq, prefix.tokens)) {
            release();
            err = "前缀恢复失败";
            return res;
        }
    }
    if (trace_) {
        fprintf(stderr, "[llm] 输入 %zu token，base=%d，序列数 %zu\n", in.size(), (int) base, seqs.size());
    }

    ++total_requests_;
    prefix.last_used = ++tick_;

    auto t0 = Clock::now();
    std::vector<int32_t> rows(seqs.size(), 0);
    if (!decode_shared(seqs, in, base, true, err, &rows)) {
        release();
        return res;
    }
    res.prefill_ms = ms_since(t_prep);
    res.n_prompt_tokens = (int) in.size();
    if (trace_) {
        for (size_t k = 0; k < seqs.size(); ++k) {
            fprintf(stderr, "[llm] 样本 %zu 的批内序号 %d，logits = %p\n", k, rows[k],
                    (void *) llama_get_logits_ith(ctx_, rows[k]));
        }
    }
    (void) t0;

    const int n = (int) seqs.size();
    std::vector<Alt> alts((size_t) n);
    for (int i = 0; i < n; ++i) {
        const uint32_t seed = params.seed == LLAMA_DEFAULT_SEED ? LLAMA_DEFAULT_SEED : params.seed + (uint32_t) i;
        alts[i].smpl = make_sampler(params, seed);
        for (llama_token tok : in) {
            llama_sampler_accept(alts[i].smpl, tok);  // 让重复惩罚知道刚刚出现过什么
        }
    }

    auto finish = [&](int i, const char * why) {
        alts[i].done = true;
        alts[i].result.stop = why;
        total_generated_ += (uint64_t) alts[i].result.n_gen_tokens;
    };

    auto t1 = Clock::now();
    llama_pos pos = base + (llama_pos) in.size();
    std::vector<int> batch_alts((size_t) n);
    std::iota(batch_alts.begin(), batch_alts.end(), 0);
    std::vector<int32_t> batch_rows = rows;
    int remaining = n;
    while (remaining > 0) {
        if (cancelled()) {
            break;
        }
        std::vector<int> next_alts;
        std::vector<llama_token> next_toks;
        for (size_t k = 0; k < batch_alts.size(); ++k) {
            const int i = batch_alts[k];
            Alt & alt = alts[i];
            // 批内序号按"这一批里的位置"查，不是按样本编号：中途有样本停下时两者就不同了。
            const int32_t row = batch_rows[k];
            if (trace_) {
                fprintf(stderr, "[llm] 采样 样本%d 批内序号%d 第%d步\n", i, row, alt.result.n_gen_tokens);
            }
            const llama_token tok = llama_sampler_sample(alt.smpl, ctx_, row);
            if (trace_) {
                fprintf(stderr, "[llm]   得到 token %d\n", (int) tok);
            }
            if (is_eog(vocab_, tok)) {
                finish(i, "eos");
                continue;
            }
            char buf[512];
            const int len = llama_token_to_piece(vocab_, tok, buf, sizeof(buf), 0, true);
            if (len < 0) {
                finish(i, "error");
                continue;
            }
            ++alt.result.n_gen_tokens;
            std::string delta;
            const bool stop = advance(alt, std::string(buf, (size_t) len), stop_at, delta);
            if (!delta.empty() && on_delta) {
                on_delta(i, delta);
            }
            if (stop) {
                finish(i, "cut");
            } else if (alt.result.n_gen_tokens >= params.n_max_tokens) {
                finish(i, "limit");
            } else {
                next_alts.push_back(i);
                next_toks.push_back(tok);
            }
        }
        if (next_alts.empty()) {
            break;
        }
        std::vector<llama_seq_id> next_seqs;
        for (int i : next_alts) {
            next_seqs.push_back(seqs[i]);
        }
        // 下一步每个序列只喂一个 token，批内序号就是 0..n-1，与 next_alts 顺序一致。
        if (!decode_step(next_seqs, next_toks, pos)) {
            if (trace_) {
                fprintf(stderr, "[llm] 逐步解码失败\n");
            }
            for (int i : next_alts) {
                finish(i, "error");
            }
            break;
        }
        ++pos;
        batch_alts = std::move(next_alts);
        // 下一步每序列只有一个 token，批内序号就是它在 batch_alts 里的位置。
        batch_rows.resize(batch_alts.size());
        for (size_t k = 0; k < batch_alts.size(); ++k) {
            batch_rows[k] = (int32_t) k;
        }
    }

    res.decode_ms = ms_since(t1);
    for (int i = 0; i < n; ++i) {
        if (!alts[i].done) {
            finish(i, "cancel");
        }
        llama_sampler_free(alts[i].smpl);
        res.samples.push_back(alts[i].result);
    }
    release();

    if (trace_) {
        fprintf(stderr, "[llm] %s ×%d：输入 %d token %.1f ms，解码 %.1f ms，共 %d token，停止原因", prefix.key.c_str(), n,
                res.n_prompt_tokens, res.prefill_ms, res.decode_ms,
                std::accumulate(res.samples.begin(), res.samples.end(), 0,
                                [](int sum, const SampleResult & s) { return sum + s.n_gen_tokens; }));
        for (const auto & s : res.samples) {
            fprintf(stderr, " %s", s.stop.c_str());
        }
        fprintf(stderr, "\n");
    }
    return res;
}

std::vector<std::pair<std::string, size_t>> Llm::prefix_sizes() const {
    std::vector<std::pair<std::string, size_t>> out;
    for (const auto & kv : prefixes_) {
        out.emplace_back(kv.first, kv.second.tokens.size());
    }
    return out;
}

}  // namespace wenyan
