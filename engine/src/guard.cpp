#include "guard.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <regex>
#include <utility>

namespace wenyan {

namespace {

using Range = std::pair<size_t, size_t>;  // [begin, end)

// 用〔原值〕把受保护的片段包起来（U+3014 / U+3015）。
// 比换成圈码更稳：模型能看见原值，不容易把它整个丢掉；括号丢了但原值还在，也算安全。
const char * kOpen = "\xE3\x80\x94";   // 〔
const char * kClose = "\xE3\x80\x95";  // 〕

bool is_ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

// 全角数字 ０-９：EF BC 90 到 EF BC 99。
bool is_fullwidth_digit(const std::string & s, size_t i) {
    return i + 2 < s.size() && (unsigned char) s[i] == 0xEF && (unsigned char) s[i + 1] == 0xBC
        && (unsigned char) s[i + 2] >= 0x90 && (unsigned char) s[i + 2] <= 0x99;
}

// 数字之间的连接符：小数点、时间、日期、区间。
size_t connector_len(const std::string & s, size_t i) {
    if (i >= s.size()) {
        return 0;
    }
    switch (s[i]) {
        case '.':
        case ':':
        case '/':
        case '-':
        case '~':
            return 1;
        default:
            break;
    }
    static const char * wide[] = {"\xEF\xBC\x9A", "\xEF\xBC\x8D", "\xEF\xBC\x8F", "\xEF\xBD\x9E"};  // ：－／～
    for (const char * w : wide) {
        size_t n = std::strlen(w);
        if (s.compare(i, n, w) == 0) {
            return n;
        }
    }
    return 0;
}

size_t percent_len(const std::string & s, size_t i) {
    if (i >= s.size()) {
        return 0;
    }
    if (s[i] == '%') {
        return 1;
    }
    return s.compare(i, 3, "\xEF\xBC\x85") == 0 ? 3 : 0;  // ％
}

// 从 i 起是一段数字（可以带小数点、冒号、日期分隔），返回它的字节长度；不是数字返回 0。
size_t number_len(const std::string & s, size_t i) {
    size_t j = i;
    while (j < s.size()) {
        if (is_ascii_digit(s[j])) {
            j += 1;
        } else if (is_fullwidth_digit(s, j)) {
            j += 3;
        } else {
            break;
        }
        size_t cl = connector_len(s, j);
        if (cl == 0) {
            break;
        }
        size_t k = j + cl;
        if (k < s.size() && (is_ascii_digit(s[k]) || is_fullwidth_digit(s, k))) {
            j = k;
        }
    }
    if (j == i) {
        return 0;
    }
    return j - i + percent_len(s, j);
}

bool overlaps(const std::vector<Range> & ranges, size_t i) {
    for (const auto & r : ranges) {
        if (i >= r.first && i < r.second) {
            return true;
        }
    }
    return false;
}

std::string lower(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

}  // namespace

std::string Guard::mask(const std::string & text) {
    return protect_and_mask(text, true);
}

void Guard::protect(const std::string & text) {
    protect_and_mask(text, false);
}

std::string Guard::protect_and_mask(const std::string & text, bool replace) {
    spans_.clear();
    overflow_ = false;

    std::vector<Range> ranges;

    // 链接和邮箱先保护，里面的数字就不再单独处理。
    static const std::regex re_link(R"((?:https?://|www\.)[^\s，。！？、；：）】」’]+)",
                                    std::regex::ECMAScript | std::regex::icase);
    static const std::regex re_mail(R"([A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+)",
                                    std::regex::ECMAScript);
    for (const auto * re : { &re_link, &re_mail }) {
        for (auto it = std::sregex_iterator(text.begin(), text.end(), *re); it != std::sregex_iterator(); ++it) {
            ranges.emplace_back((size_t) it->position(), (size_t) it->position() + it->length());
        }
    }
    std::sort(ranges.begin(), ranges.end());
    ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());

    // 再扫描剩下的数字。
    std::vector<Range> numbers;
    size_t i = 0;
    while (i < text.size()) {
        if (overlaps(ranges, i)) {
            ++i;
            continue;
        }
        size_t n = number_len(text, i);
        if (n > 0) {
            numbers.emplace_back(i, i + n);
            i += n;
        } else {
            ++i;
        }
    }
    ranges.insert(ranges.end(), numbers.begin(), numbers.end());
    std::sort(ranges.begin(), ranges.end());

    std::string out;
    size_t prev = 0;
    for (const auto & r : ranges) {
        if (r.first < prev) {
            continue;  // 与前一段重叠
        }
        if (spans_.size() >= kMaxPlaceholders) {
            overflow_ = true;
            break;
        }
        out += text.substr(prev, r.first - prev);
        const std::string span = text.substr(r.first, r.second - r.first);
        if (replace) {
            out += kOpen;
            out += span;
            out += kClose;
        } else {
            out += span;
        }
        spans_.push_back(span);
        prev = r.second;
    }
    out += text.substr(prev);
    return out;
}

bool Guard::unmask(std::string & text) const {
    if (spans_.empty()) {
        return true;
    }
    const size_t open_len = std::strlen(kOpen);
    const size_t close_len = std::strlen(kClose);
    std::string out;
    bool ok = true;
    size_t i = 0;
    while (i < text.size()) {
        if (text.compare(i, open_len, kOpen) == 0) {
            const size_t end = text.find(kClose, i + open_len);
            if (end != std::string::npos) {
                // 括号里的内容就是原值，直接放回（去掉括号）。
                out += text.substr(i + open_len, end - i - open_len);
                i = end + close_len;
                continue;
            }
        }
        out += text[i++];
    }
    text.swap(out);
    // 括号丢了也没关系，只要原值还在文本里就算保留住了。
    for (const auto & span : spans_) {
        if (text.find(span) == std::string::npos) {
            ok = false;
        }
    }
    return ok;
}

bool Guard::has_banned(const std::string & text) const {
    if (banned_.empty()) {
        return false;
    }
    std::string hay = lower(text);
    for (const auto & w : banned_) {
        if (!w.empty() && hay.find(lower(w)) != std::string::npos) {
            return true;
        }
    }
    return false;
}

}  // namespace wenyan
