#include "style.h"

#include <cmath>
#include <stdexcept>

namespace wenyan {

namespace {

float get_number(const nlohmann::json & j, const char * key, float fallback) {
    if (!j.contains(key) || j.at(key).is_null()) {
        return fallback;
    }
    const auto & v = j.at(key);
    if (!v.is_number()) {
        throw std::runtime_error(std::string("风格卡字段 ") + key + " 应该是 0 到 1 的数字");
    }
    float f = v.get<float>();
    if (!std::isfinite(f)) {
        throw std::runtime_error(std::string("风格卡字段 ") + key + " 不是有效数字");
    }
    return f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
}

std::string get_string(const nlohmann::json & j, const char * key, const std::string & fallback = "") {
    if (!j.contains(key) || j.at(key).is_null()) {
        return fallback;
    }
    const auto & v = j.at(key);
    if (!v.is_string()) {
        throw std::runtime_error(std::string("风格卡字段 ") + key + " 应该是字符串");
    }
    return v.get<std::string>();
}

std::vector<std::string> get_string_list(const nlohmann::json & j, const char * key) {
    std::vector<std::string> out;
    if (!j.contains(key) || j.at(key).is_null()) {
        return out;
    }
    const auto & v = j.at(key);
    if (!v.is_array()) {
        throw std::runtime_error(std::string("风格卡字段 ") + key + " 应该是字符串数组");
    }
    for (const auto & item : v) {
        if (item.is_string()) {
            std::string s = item.get<std::string>();
            if (!s.empty()) {
                out.push_back(s);
            }
        }
    }
    return out;
}

std::string trim(const std::string & s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) {
        return "";
    }
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

// 把刻度值翻成一句人话。小模型对这种描述的遵循，好于抽象的标签或百分比。
std::string level(float v, const char * low, const char * mid_low, const char * mid_high, const char * high) {
    if (v < 0.25f) {
        return low;
    }
    if (v < 0.5f) {
        return mid_low;
    }
    if (v < 0.75f) {
        return mid_high;
    }
    return high;
}

std::string join(const std::vector<std::string> & items, const std::string & sep) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) {
            out += sep;
        }
        out += items[i];
    }
    return out;
}

}  // namespace

StyleCard style_from_json(const nlohmann::json & card) {
    if (!card.is_object()) {
        throw std::runtime_error("风格卡应该是一个 JSON 对象");
    }
    StyleCard c;
    c.id = trim(get_string(card, "id"));
    if (c.id.empty()) {
        throw std::runtime_error("风格卡缺少 id");
    }
    c.name = trim(get_string(card, "name", c.id));
    c.description = trim(get_string(card, "description"));
    c.examples = get_string_list(card, "examples");
    c.prefer = get_string_list(card, "prefer");
    c.avoid = get_string_list(card, "avoid");
    c.banned = get_string_list(card, "banned");

    if (card.contains("pairs") && !card.at("pairs").is_null()) {
        const auto & pairs = card.at("pairs");
        if (!pairs.is_array()) {
            throw std::runtime_error("风格卡字段 pairs 应该是数组");
        }
        for (const auto & p : pairs) {
            if (p.is_object() && p.contains("from") && p.contains("to") && p.at("from").is_string()
                && p.at("to").is_string()) {
                ExamplePair pair;
                pair.from = trim(p.at("from").get<std::string>());
                pair.to = trim(p.at("to").get<std::string>());
                if (!pair.from.empty() && !pair.to.empty()) {
                    c.pairs.push_back(pair);
                }
            }
        }
    }

    if (card.contains("learned") && !card.at("learned").is_null()) {
        const auto & learned = card.at("learned");
        if (learned.is_array()) {
            for (const auto & p : learned) {
                if (p.is_object() && p.contains("from") && p.contains("to") && p.at("from").is_string()
                    && p.at("to").is_string()) {
                    ExamplePair pair;
                    pair.from = trim(p.at("from").get<std::string>());
                    pair.to = trim(p.at("to").get<std::string>());
                    if (!pair.from.empty() && !pair.to.empty()) {
                        c.learned.push_back(pair);
                    }
                }
            }
        }
        // 太多会把前缀撑长，只留最近的十条。
        if (c.learned.size() > 10) {
            c.learned.erase(c.learned.begin(), c.learned.end() - 10);
        }
    }

    if (card.contains("dials") && card.at("dials").is_object()) {
        const auto & d = card.at("dials");
        c.dials.gentle = get_number(d, "gentle", c.dials.gentle);
        c.dials.formal = get_number(d, "formal", c.dials.formal);
        c.dials.intimate = get_number(d, "intimate", c.dials.intimate);
        c.dials.lively = get_number(d, "lively", c.dials.lively);
        c.dials.particles = get_number(d, "particles", c.dials.particles);
        c.dials.emoji = get_number(d, "emoji", c.dials.emoji);
        std::string len = get_string(d, "length", c.dials.length);
        if (len == "short" || len == "medium" || len == "long") {
            c.dials.length = len;
        }
    }

    if (card.contains("addressing") && card.at("addressing").is_object()) {
        const auto & a = card.at("addressing");
        c.self_ref = get_string(a, "self", c.self_ref);
        c.partner_ref = get_string(a, "partner");
        if (a.contains("others") && a.at("others").is_array()) {
            for (const auto & o : a.at("others")) {
                if (o.is_object()) {
                    Person person;
                    person.name = trim(get_string(o, "name"));
                    person.pronoun = trim(get_string(o, "pronoun"));
                    if (!person.name.empty() && !person.pronoun.empty()) {
                        c.others.push_back(person);
                    }
                }
            }
        }
    }
    if (c.self_ref.empty()) {
        c.self_ref = "我";
    }
    return c;
}

std::string style_block(const StyleCard & c, bool with_lists) {
    const Dials & d = c.dials;
    std::string out;
    out += "【这位用户想怎么说话】\n";
    out += "风格名：" + c.name + "\n";
    if (!c.description.empty()) {
        out += c.description + "\n";
    }
    out += std::string("分寸：") + "语气" + level(d.gentle, "直接干脆，不用刻意放软", "自然平和", "比较温柔", "非常温柔，轻声细语")
        + "；" + level(d.formal, "很口语、随意", "口语为主，稍微注意分寸", "比较得体、半正式", "正式、书面、礼貌")
        + "；" + level(d.intimate, "保持一点距离感，不刻意熟络", "像熟人之间一样自然", "亲切亲近", "非常亲昵，像对最亲近的人说话")
        + "；" + level(d.lively, "安静、稳重", "平和从容", "轻快有活力", "活泼、有精神")
        + "；" + level(d.particles, "几乎不用语气词", "偶尔用语气词", "适度用语气词（呀、啦、呢、哦）", "常用语气词")
        + "；" + level(d.emoji, "不用表情和颜文字", "偶尔加一点表情", "可以适度配表情或颜文字", "常配表情或颜文字")
        + "；" + (d.length == "short" ? "句子偏短，一次只说一两句"
                                      : (d.length == "long" ? "可以把话说得完整充分一些" : "长短适中"))
        + "。\n";

    if (!c.prefer.empty()) {
        out += "希望这样：" + join(c.prefer, "；") + "\n";
    }
    if (!c.avoid.empty()) {
        out += "不要这样：" + join(c.avoid, "；") + "\n";
    }

    std::string addressing = "称呼：自称\"" + c.self_ref + "\"";
    if (!c.partner_ref.empty()) {
        addressing += "，称对方\"" + c.partner_ref + "\"";
    }
    for (const Person & p : c.others) {
        addressing += "，提到" + p.name + "用\"" + p.pronoun + "\"";
    }
    out += addressing + "。\n";

    if (with_lists && !c.examples.empty()) {
        out += "示例（这位用户自己喜欢的说法）：\n";
        for (const auto & e : c.examples) {
            out += "- " + e + "\n";
        }
    }
    if (with_lists && !c.pairs.empty()) {
        out += "改写示例：\n";
        for (const auto & p : (c.pairs.size() <= 6 ? c.pairs : std::vector<ExamplePair>(c.pairs.begin(), c.pairs.begin() + 6))) {
            out += "原：" + p.from + " → 改：" + p.to + "\n";
        }
    }
    if (with_lists && !c.learned.empty()) {
        out += "她以前采纳过的改法：\n";
        for (const auto & p : c.learned) {
            out += "原：" + p.from + " → 改：" + p.to + "\n";
        }
    }
    if (!out.empty() && out.back() == '\n') {
        out.pop_back();
    }
    return out;
}

}  // namespace wenyan
