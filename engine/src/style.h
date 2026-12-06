#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace wenyan {

// 风格刻度盘，取值 0 到 1。
struct Dials {
    float gentle = 0.6f;     // 温柔度
    float formal = 0.3f;     // 正式度
    float intimate = 0.5f;   // 亲密度
    float lively = 0.5f;     // 活泼度
    float particles = 0.5f;  // 语气词密度
    float emoji = 0.2f;      // 表情密度
    std::string length = "medium";  // short | medium | long
};

struct Person {
    std::string name;
    std::string pronoun;
};

struct ExamplePair {
    std::string from;
    std::string to;
};

// 风格卡："我想怎么说话"。字段和 docs/01-产品构想.md 里的风格卡一一对应。
struct StyleCard {
    std::string id;
    std::string name;
    std::string description;
    std::vector<std::string> examples;      // 这位用户自己喜欢的说法
    std::vector<ExamplePair> pairs;         // 原句 → 想说成的样子
    std::vector<ExamplePair> learned;       // 用户采纳过的改写，越攒越像她自己的说法
    std::vector<std::string> prefer;
    std::vector<std::string> avoid;
    std::vector<std::string> banned;        // 绝对不能出现的词
    Dials dials;
    std::string self_ref = "我";
    std::string partner_ref;
    std::vector<Person> others;
};

// 解析风格卡。格式不对时抛出 std::runtime_error，说明是哪个字段。
StyleCard style_from_json(const nlohmann::json & card);

// 把风格卡写成给模型看的说明文字。
// with_lists：是否把示例句和改写对写进风格块。
// 它们已经作为对话轮放进提示词时就不用再列一遍——重复列出会让小模型照着抄。
std::string style_block(const StyleCard & card, bool with_lists = true);

}  // namespace wenyan
