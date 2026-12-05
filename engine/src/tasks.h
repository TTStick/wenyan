#pragma once

#include <string>
#include <vector>

namespace wenyan {

// 引擎会做的几件事。每种提示任务和每张风格卡组合成一条常驻的提示词前缀。
// 联想和整句补全共用同一份提示词（都是"把这句话接着往下写"），只是停止规则不同。
enum class Task {
    Predict,           // 联想：接着往下写几个字
    Complete,          // 整句补全：把打了一半的话说完（不改已打出的字）
    RewriteLast,       // 句末改写：把刚打的这句话按风格重说
    RewriteParagraph,  // 全文润色
    Action,            // 动作改写：按指定方向重说（更温柔、更坚定……）
};

struct TaskSpec {
    Task task;
    const char * name;
    bool prefill;      // true：输入放进助手消息的开头，模型接着往下写
    int default_n;     // 默认采样几次
    int default_max_tokens;
    float default_temperature;
};

bool parse_task(const std::string & name, Task & out);

const TaskSpec & task_spec(Task t);

// 这个任务实际用哪份提示词（Predict 和 Complete 是同一份）。
Task prompt_task(Task t);

// 任务说明，会拼在风格说明后面。strength 是润色力度，action 是动作说明。
std::string task_instruction(Task t, const std::string & strength, const std::string & action);

// 整句补全里，放在用户消息里催模型接着写的那句话。
extern const char * kContinueCue;

// 把一次采样的输出整理成一个候选：去掉编号、前缀标签和包在外面的引号。
std::string clean_item(const std::string & text);

}  // namespace wenyan
