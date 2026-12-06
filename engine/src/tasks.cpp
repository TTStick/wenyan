#include "tasks.h"

#include <cstring>

namespace wenyan {

namespace {

const TaskSpec kSpecs[] = {
    { Task::Predict, "predict", true, 3, 24, 0.9f },
    { Task::Complete, "complete", true, 1, 32, 0.7f },
    { Task::RewriteLast, "rewrite_last", false, 3, 72, 0.7f },
    { Task::RewriteParagraph, "rewrite_paragraph", false, 1, 512, 0.6f },
    { Task::Action, "action", false, 3, 72, 0.7f },
};

const char * kContinueCueText = "请接着说。";

std::string trim(const std::string & s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) {
        return "";
    }
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

bool at(const std::string & s, size_t i, const char * lit) {
    return s.compare(i, std::strlen(lit), lit) == 0;
}

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

size_t digits_until(const std::string & s, size_t i) {
    while (i < s.size() && is_digit(s[i])) {
        ++i;
    }
    return i;
}

// 去掉行首的"1.""2、""(3)""- "这类编号。全角符号是多字节的，只能按字符串比较。
std::string strip_list_marker(const std::string & s) {
    size_t i = 0;
    if (s.empty()) {
        return s;
    }
    if (s[0] == '(') {
        size_t j = digits_until(s, 1);
        if (j > 1 && j < s.size()) {
            if (s[j] == ')') {
                i = j + 1;
            } else if (at(s, j, "）")) {
                i = j + std::strlen("）");
            }
        }
    } else {
        size_t j = digits_until(s, 0);
        if (j > 0 && j < s.size()) {
            if (s[j] == '.') {
                i = j + 1;
            } else if (at(s, j, "、") || at(s, j, "）")) {
                i = j + std::strlen("、");
            }
        }
    }
    if (i < s.size()) {
        if (s[i] == '-') {
            ++i;
        } else if (at(s, i, "•")) {
            i += std::strlen("•");
        }
    }
    return trim(s.substr(i));
}

// 去掉包住整句的引号。
std::string strip_quotes(const std::string & s) {
    static const char * opens[] = { "\"", "“", "「", "『", "'", "`", "《" };
    static const char * closes[] = { "\"", "”", "」", "』", "'", "`", "》" };
    for (size_t k = 0; k < sizeof(opens) / sizeof(opens[0]); ++k) {
        std::string o = opens[k], c = closes[k];
        if (s.size() >= o.size() + c.size() && s.compare(0, o.size(), o) == 0
            && s.compare(s.size() - c.size(), c.size(), c) == 0) {
            std::string inner = trim(s.substr(o.size(), s.size() - o.size() - c.size()));
            if (!inner.empty()) {
                return inner;
            }
        }
    }
    return s;
}

std::string strength_text(const std::string & s) {
    if (s == "light") {
        return "微调（只动个别词，尽量保留原句）";
    }
    if (s == "strong") {
        return "大胆（可以重新组织句子）";
    }
    return "适中（可以调整句式和语气）";
}

}  // namespace

const char * kContinueCue = kContinueCueText;

bool parse_task(const std::string & name, Task & out) {
    for (const auto & spec : kSpecs) {
        if (name == spec.name) {
            out = spec.task;
            return true;
        }
    }
    return false;
}

const TaskSpec & task_spec(Task t) {
    for (const auto & spec : kSpecs) {
        if (spec.task == t) {
            return spec;
        }
    }
    return kSpecs[0];
}

Task prompt_task(Task t) {
    return t == Task::Predict ? Task::Complete : t;
}

std::string task_instruction(Task t, const std::string & strength, const std::string & action) {
    const std::string keep = "原句里的数字、时间、日期和链接必须原样保留，不要改成中文数字、不要省略、不要替换成别的说法";
    switch (t) {
        case Task::Predict:
        case Task::Complete:
            if (strength == "strong") {
                return "任务：助手消息里是用户打了一半的话，请顺着用上面她喜欢的风格把它说完。"
                       "可以大胆一点：用她平时不常说、但符合这个风格的说法，把句子带向她想要的样子。"
                       "只写接下去的部分，不要重复已有的字，说完整一点（一到两个短句），别只给一两个字。"
                       "只输出接下去的内容。";
            }
            return "任务：助手消息里是用户打了一半的话，请顺着用上面她喜欢的风格把它说完。"
                   "只写接下去的部分，不要重复已有的字。说到一个自然的停顿就收尾，不超过一句话。只输出接下去的内容。";
        case Task::RewriteLast:
            if (strength == "strong") {
                return "任务：用户会给你一句话，请按上面的风格把它重说一遍，作为助手消息回复。"
                       "可以大胆改写：换说法、换句式都行，只要意思不变。"
                       "如果原句是在命令、催促或指责，改写时先说自己这边的情况（为什么急、在意什么），再提出请求；"
                       "主语不要弄反：是用户在向别人要东西，不是别人向她要。不要只加几个语气词。" + keep
                    + "。前面几轮只是参考语气，示例里的具体时间、地点、人、事情都不能出现在结果里，"
                      "除非用户这次也提到了。只输出改写后的那一句，不要解释，不要编号。";
            }
            return "任务：用户会给你一句话，请把它按上面的风格重说一遍，作为助手消息回复。意思不能变；" + keep
                + "。前面几轮对话只是参考语气，示例里提到的具体时间、地点、人、事情都不能出现在结果里，"
                  "除非用户这次也提到了；要针对用户这次说的话来写。"
                  "只输出改写后的那一句，不要解释，不要编号。";
        case Task::RewriteParagraph:
            return "任务：用户会给你一段话，请润色之后作为助手消息回复。力度：" + strength_text(strength)
                + "。意思、事实、信息量都不能减少，原来的段落划分保持不变；" + keep
                + "。前面几轮是风格示例，只参考语气，不要照抄里面的句子，更不要把示例拼起来——"
                  "输入很短的时候，就照原意写这么短。"
                  "只输出润色后的整段文字，不要解释，不要缩写成一两句。";
        case Task::Action:
        default:
            return "任务：用户会给你一句话，请按\"" + action + "\"的方向重说一遍，同时保持上面的风格，作为助手消息回复。意思不能变；"
                   + keep + "。前面几轮对话只是参考语气，示例里提到的具体时间、地点、人、事情都不能出现在结果里，"
                     "除非用户这次也提到了；要针对用户这次说的话来写。"
                     "只输出改写后的那一句，不要解释，不要编号。";
    }
}

std::string clean_item(const std::string & text) {
    std::string s = trim(text);
    static const char * labels[] = { "改写：", "改写:", "润色：", "润色:", "接续：", "续写：", "补全：", "版本一：", "候选：", "回复：" };
    for (const char * label : labels) {
        const size_t n = std::strlen(label);
        if (s.size() > n && s.compare(0, n, label) == 0) {
            s = trim(s.substr(n));
        }
    }
    s = strip_list_marker(s);
    return strip_quotes(s);
}

}  // namespace wenyan
