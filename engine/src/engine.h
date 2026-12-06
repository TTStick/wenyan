#pragma once

#include <atomic>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "guard.h"
#include "llm.h"
#include "style.h"
#include "tasks.h"

namespace wenyan {

using json = nlohmann::json;

// 温言引擎：风格卡 + 任务 + 常驻前缀缓存 + 护栏。
//
// 协议是每行一个 JSON 对象。请求：
//   {"id": 1, "op": "run", "task": "complete", "style": "wenrou", "text": "今天有点累"}
//   可选字段：n（采样几个候选）、strength（light|medium|strong）、action（动作说明）、
//             temperature、top_p、top_k、max_tokens、seed、mask（是否保护数字链接，默认 true）
//   {"id": 1, "op": "cancel"}                       取消还没跑完的那条请求
//   {"op": "load_style", "card": {...}}             载入或替换一张风格卡
//   {"op": "drop_style", "style": "wenrou"}
//   {"op": "prompt", "task": ..., "style": ..., "text": ...}   只看提示词，不生成（调试用）
//   {"op": "stats"}、{"op": "ping"}
// 事件（每行一个 JSON）：
//   meta → delta（流式文本，带样本序号 alt）→ done 或 error
//   done 里的 items 是候选列表，每项带 unsafe（模型弄丢了受保护的内容）和 banned（含禁词）标记。
class Engine {
public:
    using Emit = std::function<void(const json &)>;

    explicit Engine(bool trace) : trace_(trace) {}
    ~Engine();

    bool load_model(const std::string & path, int n_ctx, int n_threads, int n_gpu_layers);

    // 载入或替换风格卡。格式不对时返回 false，err 里写明原因。
    bool load_style(const json & card, std::string & err);
    bool load_style_file(const std::string & path, std::string & err);

    // 载入目录里所有 .json 文件；单个文件出错只记日志，不中断。
    void load_styles_dir(const std::string & dir);

    std::vector<std::string> style_ids() const;

    void handle(const json & req, const Emit & emit, const std::function<bool()> & cancelled);

    // 后台把「风格 × 任务」的前缀一个个算好，免得每个组合第一次用都要等几秒。
    // styles / tasks 为空表示全部。已有的前缀会跳过。
    // lock_held：调用方已经持有 mu_ 时传 true（set_styles 在锁里调用，不能再锁一次）。
    void start_warmup(const std::vector<std::string> & styles, const std::vector<std::string> & tasks,
                      bool lock_held = false);

    json stats() const;

    static const char * version() { return "0.1.0"; }

private:
    std::vector<common_chat_msg> build_messages(const StyleCard & card, Task prompt_task_id, const std::string & strength,
                                                const std::string & action) const;
    Prefix * ensure_task_prefix(const std::string & style_id, const StyleCard & card, Task prompt_task_id,
                                const std::string & strength, const std::string & action, std::string & err);
    void run(const json & req, const Emit & emit, const std::function<bool()> & cancelled);
    void warmup_loop(std::vector<std::string> styles, std::vector<std::string> tasks);
    void show_prompt(const json & req, const Emit & emit) const;
    const std::string & default_style() const;

    Llm llm_;
    std::unordered_map<std::string, StyleCard> styles_;
    std::vector<std::string> style_order_;
    bool trace_ = false;

    // 模型缓存只有一份，请求和预热共用；请求优先，预热把锁让出来。
    std::mutex mu_;
    std::atomic<int> requests_waiting_{0};
    std::atomic<bool> warmup_stop_{false};
    std::atomic<bool> warmup_running_{false};
    std::thread warmup_thread_;
    std::mutex pending_mu_;
    std::deque<std::pair<std::vector<std::string>, std::vector<std::string>>> pending_;
};

}  // namespace wenyan
