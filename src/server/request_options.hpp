#pragma once

#include "nlohmann/json.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace flm::http_guard {

inline nlohmann::ordered_json error_body(const std::string& message, int code,
                                        const char* param,
                                        const char* type = "invalid_request_error") {
    return {{"error", {{"message", message}, {"type", type}, {"param", param}, {"code", code}}}};
}

inline bool query_has(std::string_view target, std::string_view parameter) {
    target = target.substr(0, target.find('#'));
    const auto start = target.find('?');
    if (start == std::string_view::npos) return false;
    auto query = target.substr(start + 1);
    while (!query.empty()) {
        const auto separator = query.find('&');
        if (query.substr(0, separator) == parameter) return true;
        if (separator == std::string_view::npos) break;
        query.remove_prefix(separator + 1);
    }
    return false;
}

inline std::optional<nlohmann::ordered_json> parse_num_ctx(
    const nlohmann::ordered_json& fields, const char* param, std::optional<int>& num_ctx) {
    num_ctx.reset();
    const auto it = fields.find("num_ctx");
    if (it == fields.end()) return std::nullopt;
    constexpr int max = std::numeric_limits<int>::max();
    const bool valid = it->is_number_unsigned() ? it->get<std::uint64_t>() <= max && *it != 0
        : it->is_number_integer() && it->get<std::int64_t>() > 0 && it->get<std::int64_t>() <= max;
    if (!valid)
        return error_body(std::string("'") + param + "' must be a positive integer no greater than " +
                          std::to_string(max) + ".", 400, param);
    num_ctx = it->get<int>();
    return std::nullopt;
}

using KeepAlive = std::chrono::milliseconds;
inline constexpr KeepAlive default_keep_alive = std::chrono::minutes(5);

inline std::optional<KeepAlive> keep_alive_duration(const nlohmann::ordered_json& value) {
    if (value.is_number()) {
        const double seconds = value.get<double>();
        if (std::isfinite(seconds) && seconds <= std::numeric_limits<int>::max())
            return seconds < 0 ? KeepAlive(-1) : KeepAlive(static_cast<std::int64_t>(std::ceil(seconds * 1000)));
        return std::nullopt;
    }
    if (!value.is_string()) return std::nullopt;
    std::string_view text = value.get_ref<const std::string&>();
    const bool negative = !text.empty() && text.front() == '-';
    if (!text.empty() && (negative || text.front() == '+')) text.remove_prefix(1);
    if (text == "0") return KeepAlive::zero();
    if (text.empty()) return std::nullopt;

    double milliseconds = 0;
    while (!text.empty()) {
        const auto count = text.find_first_not_of("0123456789.");
        if (count == 0 || count == std::string_view::npos) return std::nullopt;
        double amount = 0;
        const auto end = text.data() + count;
        const auto [ptr, ec] = std::from_chars(text.data(), end, amount);
        if (ptr != end || ec != std::errc{}) return std::nullopt;
        text.remove_prefix(count);
        if (text.starts_with("ms")) {
            milliseconds += amount;
            text.remove_prefix(2);
            continue;
        }
        switch (text.front()) {
        case 's': milliseconds += amount * 1'000; break;
        case 'm': milliseconds += amount * 60'000; break;
        case 'h': milliseconds += amount * 3'600'000; break;
        default: return std::nullopt;
        }
        text.remove_prefix(1);
    }
    if (!std::isfinite(milliseconds) || milliseconds > 1000.0 * std::numeric_limits<int>::max())
        return std::nullopt;
    return negative && milliseconds > 0
        ? KeepAlive(-1) : KeepAlive(static_cast<std::int64_t>(std::ceil(milliseconds)));
}

inline std::optional<nlohmann::ordered_json> parse_keep_alive(
    const nlohmann::ordered_json& fields, KeepAlive& keep_alive) {
    const auto it = fields.find("keep_alive");
    const auto duration = it == fields.end() ? std::optional{default_keep_alive} : keep_alive_duration(*it);
    if (!duration)
        return error_body("'keep_alive' must be seconds or a duration such as '5m' (units: h, m, s, ms).",
                          400, "keep_alive");
    keep_alive = *duration;
    return std::nullopt;
}

}  // namespace flm::http_guard
