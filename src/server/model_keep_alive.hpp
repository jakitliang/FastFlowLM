#pragma once

#include <nlohmann/json.hpp>
#include <charconv>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <string_view>

namespace flm::server {

using KeepAlive = std::chrono::milliseconds;
inline constexpr KeepAlive default_keep_alive = std::chrono::minutes(5);
inline constexpr auto keep_alive_error =
    "'keep_alive' must be seconds or a duration such as '5m' (units: h, m, s, ms).";

inline std::optional<KeepAlive> parse_keep_alive(const nlohmann::ordered_json& request) {
    const auto it = request.find("keep_alive");
    if (it == request.end()) return default_keep_alive;
    const auto milliseconds_to_duration = [](double ms) -> std::optional<KeepAlive> {
        if (!std::isfinite(ms) || ms > 1000.0 * std::numeric_limits<int>::max()) return std::nullopt;
        return ms < 0 ? KeepAlive(-1) : KeepAlive(static_cast<KeepAlive::rep>(std::ceil(ms)));
    };
    if (it->is_number()) return milliseconds_to_duration(it->get<double>() * 1000.0);
    if (!it->is_string()) return std::nullopt;

    std::string_view text = it->get_ref<const std::string&>();
    const bool negative = !text.empty() && text.front() == '-';
    if (!text.empty() && (negative || text.front() == '+')) text.remove_prefix(1);
    if (text == "0") return KeepAlive::zero();
    if (text.empty()) return std::nullopt;
    double ms = 0;
    while (!text.empty()) {
        const auto count = text.find_first_not_of("0123456789.");
        if (count == 0 || count == std::string_view::npos) return std::nullopt;
        double amount = 0;
        const auto end = text.data() + count;
        const auto [ptr, ec] = std::from_chars(text.data(), end, amount);
        if (ptr != end || ec != std::errc{}) return std::nullopt;
        text.remove_prefix(count);
        if (text.starts_with("ms")) {
            ms += amount;
            text.remove_prefix(2);
            continue;
        }
        switch (text.front()) {
        case 's': ms += amount * 1000; break;
        case 'm': ms += amount * 60000; break;
        case 'h': ms += amount * 3600000; break;
        default: return std::nullopt;
        }
        text.remove_prefix(1);
    }
    const auto duration = milliseconds_to_duration(ms);
    if (duration && negative && duration->count() > 0) return KeepAlive(-1);
    return duration;
}

} // namespace flm::server
