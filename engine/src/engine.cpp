#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace wenyan {

namespace {

namespace fs = std::filesystem;

const char * kPreamble =
    "你在帮一位用户把话写成她自己想要的样子，只是给建议，不是纠正她。"
    "永远只输出要建议的内容本身：不要解释，不要加引号或书名号，不要说\"好的\"\"当然\"，不要复述用户的话。";

// 输入内容在模板里的占位符，渲染后按它把提示词拆成前缀和尾部。
const char * kPlaceholder = "\xE2\x9F\xA6USER_TEXT\xE2\x9F\xA7";  // ⟦USER_TEXT⟧

// 改写类任务用"引用原文"的格式，而不是把原文当成对方说的话——否则模型会去"回复"，
// 把原文里的时间、地点当背景丢掉。
const char * kRewriteCue = "请把这句话按我的风格重说一遍（不是回复我，是改写这句话本身）：「";
const char * kRewriteTail = "」";
const char * kParagraphCue = "请把下面这段话润色一下，意思、事实和分段都不变：\n「";
const char * kParagraphTail = "」";

// 动作条上固定的几条指令。预热它们，第一次点按就不用等几秒算前缀。
const char * kBuiltinActions[] = {"更温柔", "更坚定", "更简短", "更自然"};

std::string trim(const std::string & s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) {
        return "";
    }
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

size_t min_mark(const std::string & visible, const std::initializer_list<const char *> & marks) {
    size_t best = std::string::npos;
    for (const char * m : marks) {
        const size_t p = visible.find(m);
        if (p != std::string::npos && (best == std::string::npos || p < best)) {
            best = p;
        }
    }
    return best;
}

// 整句补全：写到第一个句末标点或换行就停，标点算在结果里。
int64_t stop_at_sentence_end(const std::string & visible) {
    static const char * ends[] = {"。", "！", "？", "…", "~", "～", "!", "?"};
    size_t best = std::string::npos;
    size_t best_len = 0;
    for (const char * e : ends) {
        const size_t len = std::strlen(e);
        size_t pos = 0;
        while ((pos = visible.find(e, pos)) != std::string::npos) {
            size_t end = pos + len;
            // 标点后面如果紧跟的还是标点（比如"！？"），多带上一个。
            bool more = true;
            while (more && end < visible.size()) {
                more = false;
                for (const char * f : ends) {
                    const size_t flen = std::strlen(f);
                    if (visible.compare(end, flen, f) == 0) {
                        end += flen;
                        more = true;
                        break;
                    }
                }
            }
            if (best == std::string::npos || pos < best) {
                best = pos;
                best_len = end - pos;
            }
            pos += len;
        }
    }
    if (best != std::string::npos) {
        return (int64_t) (best + best_len);
    }
    const size_t nl = visible.find('\n');
    return nl != std::string::npos ? (int64_t) nl : -1;
}

// 联想：接到一个停顿就停（标点不算），最多 cap 个字（力度越大给得越长）。
// 开头的标点是正常的接续——「今天有点累」本来就该接「，早点睡吧」——
// 所以开头的那个标点要留着，从它后面再开始找下一个停顿。
int64_t stop_at_phrase(const std::string & visible, int cap) {
    static const char * marks[] = {"，", "。", "！", "？", "、", "；", "：", ",", ".", "!", "?", ":", "…",
                                   "～", "~", "—", "\n"};
    size_t from = 0;
    for (const char * m : marks) {
        const size_t len = std::strlen(m);
        if (len <= visible.size() && visible.compare(0, len, m) == 0) {
            from = len;
            break;
        }
    }
    const size_t mark = min_mark(visible.substr(from), {"，", "。", "！", "？", "、", "；", "：", ",", ".", "!", "?",
                                                        ":", "…", "～", "~", "—", "\n"});
    if (mark != std::string::npos) {
        return (int64_t) (from + mark);
    }
    size_t i = from;
    int chars = 0;
    while (i < visible.size()) {
        const unsigned char c = (unsigned char) visible[i];
        i += c < 0x80 ? 1 : (c < 0xE0 ? 2 : (c < 0xF0 ? 3 : 4));
        if (++chars >= cap) {
            return (int64_t) std::min(i, visible.size());
        }
    }
    return -1;
}

// 改写：只取第一行，防止模型多嘴。
int64_t stop_at_newline(const std::string & visible) {
    const size_t nl = visible.find('\n');
    return nl != std::string::npos ? (int64_t) nl : -1;
}

}  // namespace

bool Engine::load_model(const std::string & path, int n_ctx, int n_threads, int n_gpu_layers) {
    return llm_.load(path, n_ctx, n_threads, n_gpu_layers, trace_);
}

bool Engine::load_style(const json & card, std::string & err) {
    try {
        StyleCard c = style_from_json(card);
        const std::string id = c.id;
        llm_.drop_prefixes_with_key_prefix(id + "/");
        if (!styles_.count(id)) {
            style_order_.push_back(id);
        }
        styles_[id] = std::move(c);
        return true;
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
}

bool Engine::load_style_file(const std::string & path, std::string & err) {
    try {
        std::ifstream in(path);
        if (!in) {
            err = "打不开文件";
            return false;
        }
        json card;
        in >> card;
        return load_style(card, err);
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
}

void Engine::load_styles_dir(const std::string & dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        return;
    }
    std::vector<std::string> paths;
    for (const auto & entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() == ".json") {
            paths.push_back(entry.path().string());
        }
    }
    std::sort(paths.begin(), paths.end());
    for (const auto & p : paths) {
        std::string err;
        if (!load_style_file(p, err)) {
            fprintf(stderr, "[engine] 风格卡 %s 没有载入：%s\n", p.c_str(), err.c_str());
        }
    }
}

std::vector<std::string> Engine::style_ids() const {
    return style_order_;
}

const std::string & Engine::default_style() const {
    static const std::string kEmpty;
    return style_order_.empty() ? kEmpty : style_order_.front();
}

// 组装某个"风格 × 提示任务"的消息列表。风格卡里的示例和改写对会变成几轮现成的对话，
// 和真实请求的输入输出格式一模一样——小模型照着样子做，比读文字说明可靠得多。
std::vector<common_chat_msg> Engine::build_messages(const StyleCard & card, Task prompt_task_id, const std::string & strength,
                                                    const std::string & action) const {
    std::vector<common_chat_msg> msgs;
    auto add = [&msgs](const char * role, const std::string & content) {
        common_chat_msg m;
        m.role = role;
        m.content = content;
        msgs.push_back(std::move(m));
    };
    // 联想/补全/改写会把示例作为对话轮放进去；只有段落润色没有对话轮，才把示例列在风格块里。
    const bool lists_in_block = prompt_task_id == Task::RewriteParagraph;
    add("system", std::string(kPreamble) + "\n\n" + style_block(card, lists_in_block) + "\n\n"
                  + task_instruction(prompt_task_id, strength, action));
    if (task_spec(prompt_task_id).prefill) {
        for (const auto & example : card.examples) {
            add("user", kContinueCue);
            add("assistant", example);
        }
        add("user", kContinueCue);
        add("assistant", kPlaceholder);
    } else if (prompt_task_id == Task::RewriteParagraph) {
        // 段落润色是整段输入整段输出，单句的改写示例会把模型带成"只答一句"，所以不放示例。
        add("user", std::string(kParagraphCue) + kPlaceholder + kParagraphTail);
    } else {
        // 示例对最多 8 组、学到的说法最多 6 条：再多前缀就放不下了（单条序列 2048 个位置）。
        const size_t n_pairs = std::min<size_t>(card.pairs.size(), 8);
        for (size_t i = 0; i < n_pairs; ++i) {
            add("user", std::string(kRewriteCue) + card.pairs[i].from + kRewriteTail);
            add("assistant", card.pairs[i].to);
        }
        // 用户自己采纳过的改法：这是她的口味，比内置示例更有说服力。
        const size_t n_learned = std::min<size_t>(card.learned.size(), 6);
        for (size_t i = card.learned.size() - n_learned; i < card.learned.size(); ++i) {
            add("user", std::string(kRewriteCue) + card.learned[i].from + kRewriteTail);
            add("assistant", card.learned[i].to);
        }
        add("user", std::string(kRewriteCue) + kPlaceholder + kRewriteTail);
    }
    return msgs;
}

Prefix * Engine::ensure_task_prefix(const std::string & style_id, const StyleCard & card, Task prompt_task_id,
                                    const std::string & strength, const std::string & action, std::string & err) {
    const TaskSpec & spec = task_spec(prompt_task_id);
    std::string key = style_id + "/" + spec.name;
    if (prompt_task_id == Task::RewriteParagraph) {
        key += "/" + strength;
    }
    if (prompt_task_id == Task::Action) {
        key += "/" + action;
    }
    std::string prefix_text;
    std::string tail;
    if (!llm_.split_template(build_messages(card, prompt_task_id, strength, action), spec.prefill, prefix_text, tail)) {
        err = "聊天模板里找不到输入位置";
        return nullptr;
    }
    return llm_.ensure_prefix(key, prefix_text, tail, spec.prefill, err);
}

void Engine::show_prompt(const json & req, const Emit & emit) const {
    json out;
    out["id"] = req.value("id", 0);
    out["type"] = "prompt";
    Task task;
    if (!parse_task(req.value("task", ""), task)) {
        out["error"] = "未知任务";
        emit(out);
        return;
    }
    std::string style_id = req.value("style", "");
    if (style_id.empty()) {
        style_id = default_style();
    }
    auto it = styles_.find(style_id);
    if (it == styles_.end()) {
        out["error"] = "没有这张风格卡：" + style_id;
        emit(out);
        return;
    }
    const Task pt = prompt_task(task);
    const std::string strength = req.value("strength", "medium");
    const std::string action = req.value("action", "");
    out["style_block"] = style_block(it->second);
    out["instruction"] = task_instruction(pt, strength, action);
    std::string prefix_text;
    std::string tail;
    if (llm_.split_template(build_messages(it->second, pt, strength, action), task_spec(pt).prefill, prefix_text, tail)) {
        out["prefix"] = prefix_text;
        out["tail"] = tail;
    }
    emit(out);
}

void Engine::run(const json & req, const Emit & emit, const std::function<bool()> & cancelled) {
    const int64_t id = req.value("id", 0);
    auto fail = [&](const std::string & message) {
        emit(json{{"id", id}, {"type", "error"}, {"message", message}});
    };

    Task task;
    if (!parse_task(req.value("task", ""), task)) {
        fail("未知任务：" + req.value("task", ""));
        return;
    }
    std::string style_id = req.value("style", "");
    if (style_id.empty()) {
        style_id = default_style();
    }
    auto it = styles_.find(style_id);
    if (it == styles_.end()) {
        fail("没有这张风格卡：" + style_id);
        return;
    }
    const StyleCard & card = it->second;
    const TaskSpec & spec = task_spec(task);
    // 判断候选是不是在照抄：
    // - 抄「听起来像我」的示例句是问题（联想/补全里等于什么都没说）；
    // - 改写任务给出示例对里的写法，正是它该做的，不算抄。
    std::vector<std::string> references = card.examples;
    if (task != Task::RewriteLast && task != Task::Action && task != Task::RewriteParagraph) {
        for (const auto & pair : card.pairs) {
            references.push_back(pair.to);
        }
    }
    const int n = std::max(1, std::min(6, req.value("n", spec.default_n)));
    const std::string strength = req.value("strength", "medium");
    const std::string action = req.value("action", "");
    const std::string text = req.value("text", "");
    if (task == Task::Action && trim(action).empty()) {
        fail("action 任务需要 action 字段");
        return;
    }
    if (trim(text).empty()) {
        fail("text 为空");
        return;
    }

    if (cancelled()) {
        emit(json{{"id", id}, {"type", "done"}, {"task", spec.name}, {"style", style_id}, {"cancelled", true},
                  {"items", json::array()}});
        return;
    }

    std::string err;
    Prefix * prefix = ensure_task_prefix(style_id, card, prompt_task(task), strength, action, err);
    if (!prefix) {
        fail(err);
        return;
    }

    Guard guard;
    guard.set_banned(card.banned);
    // 默认不改写输入：只记下受保护的片段，生成后核对。mask=true 时才用括号包起来。
    const bool use_mask = req.value("mask", false);
    const std::string masked = use_mask ? guard.mask(text) : text;
    if (!use_mask) {
        guard.protect(text);
    }

    GenParams gp;
    gp.n_max_tokens = req.value("max_tokens", spec.default_max_tokens);
    gp.temperature = spec.default_temperature;
    if (req.contains("temperature")) {
        gp.temperature = req.at("temperature").get<float>();
    }
    if (req.contains("top_p")) {
        gp.top_p = req.at("top_p").get<float>();
    }
    if (req.contains("top_k")) {
        gp.top_k = req.at("top_k").get<int>();
    }
    if (req.contains("repeat_penalty")) {
        gp.repeat_penalty = req.at("repeat_penalty").get<float>();
    }
    if (req.contains("seed")) {
        gp.seed = req.at("seed").get<uint32_t>();
    }

    std::function<int64_t(const std::string &)> stop_at;
    // 力度越大，联想给得更长一点，别老是「呀」「～」这种一个字的候选。
    const int phrase_cap = strength == "strong" ? 12 : 8;
    switch (task) {
        case Task::Predict:
            stop_at = [phrase_cap](const std::string & v) { return stop_at_phrase(v, phrase_cap); };
            break;
        case Task::Complete:
            stop_at = stop_at_sentence_end;
            break;
        case Task::RewriteParagraph:
            stop_at = nullptr;
            break;
        case Task::RewriteLast:
        case Task::Action:
        default:
            stop_at = stop_at_newline;
            break;
    }

    emit(json{{"id", id}, {"type", "meta"}, {"task", spec.name}, {"style", style_id},
              {"prefix_tokens", prefix->tokens.size()}, {"protected_spans", guard.span_count()}, {"n", n}});

    RunResult r = llm_.run(*prefix, masked, gp, n,
                           [&](int alt, const std::string & delta) {
                               emit(json{{"id", id}, {"type", "delta"}, {"alt", alt}, {"text", delta}});
                           },
                           stop_at, cancelled, err);
    if (!err.empty()) {
        fail(err);
        return;
    }

    json done;
    done["id"] = id;
    done["type"] = "done";
    done["task"] = spec.name;
    done["style"] = style_id;
    done["usage"] = {
        {"prompt_tokens", r.n_prompt_tokens},
        {"samples", r.samples.size()},
        {"generated_tokens", std::accumulate(r.samples.begin(), r.samples.end(), 0,
                                             [](int sum, const SampleResult & s) { return sum + s.n_gen_tokens; })},
        {"prefill_ms", r.prefill_ms},
        {"decode_ms", r.decode_ms},
        {"total_ms", r.prefill_ms + r.decode_ms},
    };

    const std::string original = trim(text);
    json items = json::array();
    std::vector<std::string> seen;
    bool all_cancelled = true;
    for (const SampleResult & s : r.samples) {
        if (s.stop != "cancel") {
            all_cancelled = false;
        }
        std::string item_text = clean_item(s.text);
        const bool safe = guard.unmask(item_text);
        const bool banned = guard.has_banned(item_text);
        if (item_text.empty() || (!banned && std::find(seen.begin(), seen.end(), item_text) != seen.end())) {
            continue;
        }
        seen.push_back(item_text);
        json item;
        item["text"] = item_text;
        item["unsafe"] = !safe || guard.overflow();
        item["banned"] = banned;
        item["stop"] = s.stop;
        if (task == Task::RewriteLast) {
            item["unchanged"] = item_text == original;
        }
        item["copied"] = std::find(references.begin(), references.end(), item_text) != references.end();
        items.push_back(item);
    }
    done["items"] = items;
    if (all_cancelled && !r.samples.empty()) {
        done["cancelled"] = true;
    }
    emit(done);
}

void Engine::handle(const json & req, const Emit & emit, const std::function<bool()> & cancelled) {
    if (!req.is_object()) {
        emit(json{{"type", "error"}, {"message", "请求应该是一个 JSON 对象"}});
        return;
    }
    const std::string op = req.value("op", "run");
    const int64_t id = req.value("id", 0);
    // 预热是在后台线程里做的，它和请求共用一份模型缓存，所以统一用这把锁。
    // 只有 warmup 自己不进锁，它按前缀逐个加锁，请求可以插在中间跑。
    if (op == "warmup") {
        std::vector<std::string> styles;
        std::vector<std::string> tasks;
        if (req.contains("styles")) {
            styles = req.at("styles").get<std::vector<std::string>>();
        }
        if (req.contains("tasks")) {
            tasks = req.at("tasks").get<std::vector<std::string>>();
        }
        start_warmup(styles, tasks);
        emit(json{{"id", id}, {"type", "warmup_started"}});
        return;
    }
    // 先登记"有真实请求在等"，再抢锁：预热线程看到它就把位置让出来。
    ++requests_waiting_;
    std::lock_guard<std::mutex> lk(mu_);
    --requests_waiting_;
    if (op == "ping") {
        emit(json{{"id", id}, {"type", "pong"}});
    } else if (op == "stats") {
        json ev = stats();
        ev["id"] = id;
        ev["type"] = "stats";
        emit(ev);
    } else if (op == "load_style") {
        std::string err;
        if (!req.contains("card")) {
            err = "load_style 需要 card 字段";
        } else if (load_style(req.at("card"), err)) {
            emit(json{{"id", id}, {"type", "style_loaded"}, {"styles", style_ids()}});
            return;
        }
        emit(json{{"id", id}, {"type", "error"}, {"message", "风格卡没有载入：" + err}});
    } else if (op == "drop_style") {
        const std::string style_id = req.value("style", "");
        llm_.drop_prefixes_with_key_prefix(style_id + "/");
        styles_.erase(style_id);
        style_order_.erase(std::remove(style_order_.begin(), style_order_.end(), style_id), style_order_.end());
        emit(json{{"id", id}, {"type", "style_dropped"}, {"styles", style_order_}});
    } else if (op == "set_styles") {
        // 整份替换：App 里删掉的卡，引擎这边也要真的消失（不然换个名字又冒出来）。
        std::vector<std::string> ids;
        std::vector<json> cards;
        if (req.contains("cards") && req.at("cards").is_array()) {
            cards = req.at("cards").get<std::vector<json>>();
        }
        std::string first_err;
        for (const auto & card : cards) {
            if (!card.is_object()) {
                continue;
            }
            std::string err;
            if (load_style(card, err)) {
                ids.push_back(card.value("id", ""));
            } else if (first_err.empty()) {
                first_err = err;
            }
        }
        for (auto it = styles_.begin(); it != styles_.end();) {
            if (std::find(ids.begin(), ids.end(), it->first) == ids.end()) {
                llm_.drop_prefixes_with_key_prefix(it->first + "/");
                it = styles_.erase(it);
            } else {
                ++it;
            }
        }
        style_order_ = ids;
        // 刚换完卡就把第一张热起来，别等用户打下第一句话才现算前缀。
        if (!style_order_.empty()) {
            start_warmup({style_order_.front()}, {}, /*lock_held=*/true);
        }
        json ev = {{"id", id}, {"type", "styles_changed"}, {"styles", style_order_}};
        if (!first_err.empty()) {
            ev["message"] = first_err;
        }
        emit(ev);
    } else if (op == "prompt") {
        show_prompt(req, emit);
    } else if (op == "run") {
        run(req, emit, cancelled);
    } else {
        emit(json{{"id", id}, {"type", "error"}, {"message", "未知操作：" + op}});
    }
}

json Engine::stats() const {
    json out;
    out["version"] = version();
    out["model"] = llm_.model_desc();
    out["n_ctx"] = llm_.n_ctx();
    out["styles"] = style_order_;
    json prefixes = json::array();
    size_t total = 0;
    for (const auto & kv : llm_.prefix_sizes()) {
        prefixes.push_back({{"key", kv.first}, {"tokens", kv.second}});
        total += kv.second;
    }
    out["prefixes"] = prefixes;
    out["prefix_tokens_total"] = total;
    out["requests"] = llm_.total_requests();
    out["generated_tokens"] = llm_.total_generated();
    return out;
}

Engine::~Engine() {
    warmup_stop_ = true;
    if (warmup_thread_.joinable()) {
        warmup_thread_.join();
    }
}

void Engine::start_warmup(const std::vector<std::string> & styles, const std::vector<std::string> & tasks,
                         bool lock_held) {
    std::vector<std::string> want_styles = styles.empty() ? style_order_ : styles;
    std::vector<std::string> want_tasks = tasks;
    if (want_tasks.empty()) {
        want_tasks = {"predict", "complete", "rewrite_last", "rewrite_paragraph"};
    }
    if (want_styles.empty() || want_tasks.empty()) {
        return;
    }
    // 指定了当前卡（App 连上来时会这么发）：别的卡的动作条前缀先清掉，
    // 否则「每张卡四个动作 + 每张卡三个任务」会超过序列槽上限，互相挤。
    if (!styles.empty()) {
        const std::string keep = styles.front() + "/";
        auto prune = [&] {
            llm_.drop_prefixes_where([&](const std::string & key) {
                return key.find("/action/") != std::string::npos && key.compare(0, keep.size(), keep) != 0;
            });
        };
        if (lock_held) {
            prune();
        } else {
            std::lock_guard<std::mutex> lk(mu_);
            prune();
        }
    }
    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        // 已经有一轮在跑：记下来，它收尾时会接着排下一轮，不会把这次请求吞掉。
        if (warmup_running_) {
            pending_.push_back({want_styles, want_tasks});
            return;
        }
        warmup_running_ = true;
    }
    if (warmup_thread_.joinable()) {
        warmup_thread_.join();  // 上一轮已经结束，回收线程对象
    }
    warmup_stop_ = false;
    warmup_thread_ = std::thread([this, want_styles, want_tasks] {
        std::vector<std::string> styles_todo = want_styles;
        std::vector<std::string> tasks_todo = want_tasks;
        while (true) {
            warmup_loop(styles_todo, tasks_todo);
            std::lock_guard<std::mutex> lk(pending_mu_);
            if (pending_.empty() || warmup_stop_) {
                warmup_running_ = false;
                return;
            }
            styles_todo = pending_.front().first;
            tasks_todo = pending_.front().second;
            pending_.pop_front();
        }
    });
}

void Engine::warmup_loop(std::vector<std::string> styles, std::vector<std::string> tasks) {
    const auto t_all = std::chrono::steady_clock::now();
    int done = 0;
    int failed = 0;
    for (const auto & style_id : styles) {
        for (const auto & task_name : tasks) {
            if (warmup_stop_) {
                return;
            }
            // 有真实请求在等就把位置让出来：每次最多让 3 秒，然后继续排自己的队。
            for (int i = 0; i < 60 && requests_waiting_ > 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            Task task;
            if (!parse_task(task_name, task)) {
                continue;
            }
            std::lock_guard<std::mutex> lk(mu_);
            auto it = styles_.find(style_id);
            if (it == styles_.end()) {
                continue;
            }
            // 已经有缓存的前缀会直接命中，不会重算。
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            Prefix * p = ensure_task_prefix(style_id, it->second, prompt_task(task), "medium", "", err);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!p) {
                ++failed;
                fprintf(stderr, "[warm] %s/%s 失败：%s\n", style_id.c_str(), task_name.c_str(), err.c_str());
            } else {
                ++done;
                if (trace_) {
                    fprintf(stderr, "[warm] %s/%s 就绪：%zu token，%.0f ms\n", style_id.c_str(), task_name.c_str(),
                            p->tokens.size(), ms);
                }
            }
        }
    }
    // 动作条上固定的几条：预热过，第一次点按就不必现算前缀。
    // 只给第一张卡（启动时的默认卡，或调用方指定的当前卡）预热，不然槽位不够。
    for (const char * action : kBuiltinActions) {
        if (styles.empty() || warmup_stop_) {
            return;
        }
        const std::string & style_id = styles.front();
        for (int i = 0; i < 60 && requests_waiting_ > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto it = styles_.find(style_id);
        if (it == styles_.end()) {
            continue;
        }
        std::string err;
        if (ensure_task_prefix(style_id, it->second, Task::Action, "medium", action, err)) {
            ++done;
        } else if (trace_) {
            fprintf(stderr, "[warm] %s/action/%s 失败：%s\n", style_id.c_str(), action, err.c_str());
        }
    }
    const double total_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    fprintf(stderr, "[warm] 预热 %d 条，失败 %d 条，共 %.1f s\n", done, failed, total_s);
}

}  // namespace wenyan
