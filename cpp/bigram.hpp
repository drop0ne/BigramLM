#ifndef BIGRAM_LM_HPP
#define BIGRAM_LM_HPP
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bigram {
class Model {
    using Word = std::uint32_t;
    Word v_;
    std::vector<Word> cells_, totals_;

    void check(Word id) const {
        if (id >= v_ || totals_.size() != v_) throw std::invalid_argument("invalid token ID");
    }
    static Word crc(std::string_view s) {
        Word value = 0xffffffffu;
        for (char c : s) {
            value ^= static_cast<unsigned char>(c);
            for (int i = 0; i < 8; ++i)
                value = (value >> 1) ^ ((value & 1u) ? 0xedb88320u : 0u);
        }
        return ~value;
    }
public:
    explicit Model(Word vocab) : v_(vocab) {
        if (v_ < 2 || v_ > 512) throw std::invalid_argument("invalid vocabulary size");
        cells_.resize(v_ * v_);
        totals_.resize(v_);
    }
    Word vocab() const noexcept { return v_; }

    void observe(Word from, Word to) {
        check(from);
        check(to);
        if (totals_[from] == UINT32_MAX - v_) throw std::overflow_error("row full");
        ++cells_[from * v_ + to];
        ++totals_[from];
    }
    double loss(Word from, Word to) const {
        check(from);
        check(to);
        const Word weight = cells_[from * v_ + to] + 1;
        return std::log(static_cast<double>(totals_[from] + v_) / weight);
    }
    Word greedy(Word from) const {
        check(from);
        const auto start = cells_.begin() + from * v_;
        return static_cast<Word>(std::max_element(start, start + v_) - start);
    }
    Word sample(Word from, Word &state) const {
        check(from);
        state = static_cast<Word>(1664525ULL * state + 1013904223ULL);
        const auto target = (std::uint64_t{state} * (totals_[from] + v_)) >> 32;
        Word cumulative = 0;
        for (Word id = 0; id < v_; ++id) {
            cumulative += cells_[from * v_ + id] + 1;
            if (cumulative > target) return id;
        }
        throw std::logic_error("inconsistent counts");
    }
    std::string dump() const {
        check(0);
        std::string s = "BGM1";
        s.reserve(12 + 4 * cells_.size());
        auto append = [&](Word x) {
            for (unsigned i = 0; i < 4; ++i)
                s.push_back(static_cast<char>((x >> (8 * i)) & 255u));
        };
        append(v_);
        for (Word x : cells_) append(x);
        append(crc(s));
        return s;
    }
    static Model load(std::string_view s) {
        if (s.size() < 12 || s.substr(0, 4) != "BGM1")
            throw std::invalid_argument("invalid header");
        auto get = [&](std::size_t pos) {
            Word value = 0;
            for (unsigned i = 0; i < 4; ++i)
                value |= Word{static_cast<unsigned char>(s[pos + i])} << (8 * i);
            return value;
        };
        const auto v = get(4);
        if (v < 2 || v > 512 || s.size() != 12 + 4 * v * v ||
            get(s.size() - 4) != crc(s.substr(0, s.size() - 4)))
            throw std::invalid_argument("invalid length, vocabulary or checksum");
        Model result(v);
        for (std::size_t i = 0; i < result.cells_.size(); ++i) {
            const auto x = get(8 + 4 * i);
            auto &total = result.totals_[i / v];
            if (x > UINT32_MAX - v - total) throw std::invalid_argument("row overflow");
            result.cells_[i] = x;
            total += x;
        }
        return result;
    }
};
}  // namespace bigram
#endif
