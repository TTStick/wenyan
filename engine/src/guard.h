#pragma once

#include <string>
#include <vector>

namespace wenyan {

// 护栏：数字、时间、链接这些内容模型不能改。
// 做法是把它们换成带圈序号（①②③…）交给模型，生成后再换回原样。
// 如果模型弄丢了某个记号，unmask() 返回 false，调用方据此丢弃这条建议。
class Guard {
public:
    static constexpr size_t kMaxPlaceholders = 20;

    // 记下 text 里所有受保护的片段（数字、时间、链接），不改动文本。
    // 实测把数字换成记号模型更容易丢，所以默认只记录、不替换。
    void protect(const std::string & text);

    // 把 text 里所有受保护片段换成〔原值〕再交给模型（可选，默认不用）。
    std::string mask(const std::string & text);

    // 把记号换回原文。记号缺失时返回 false，文本仍尽量还原。
    bool unmask(std::string & text) const;

    // 原文里受保护的片段数。
    size_t span_count() const { return spans_.size(); }

    // 超过 20 个受保护片段时，多出来的不会被保护。
    bool overflow() const { return overflow_; }

    void set_banned(std::vector<std::string> words) { banned_ = std::move(words); }
    const std::vector<std::string> & banned() const { return banned_; }

    // 输出里是否出现了禁词（英文不区分大小写）。
    bool has_banned(const std::string & text) const;

private:
    std::string protect_and_mask(const std::string & text, bool replace);

    std::vector<std::string> spans_;
    std::vector<std::string> banned_;
    bool overflow_ = false;
};

}  // namespace wenyan
