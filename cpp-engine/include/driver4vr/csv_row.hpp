#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace driver4vr {

// Reports and annotations use one physical line per row.
inline std::string csv_field(std::string_view value) {
    if (value.find_first_of("\r\n") != std::string_view::npos) {
        throw std::invalid_argument("CSV fields cannot contain line breaks");
    }
    if (value.find_first_of(",\"") == std::string_view::npos) {
        return std::string(value);
    }
    std::string encoded(1, '"');
    for (const char ch : value) {
        if (ch == '"') encoded += '"';
        encoded += ch;
    }
    encoded += '"';
    return encoded;
}

inline std::optional<std::vector<std::string>> parse_csv_row(std::string_view line) {
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.find_first_of("\r\n") != std::string_view::npos) return std::nullopt;

    std::vector<std::string> fields;
    std::size_t pos = 0;
    for (;;) {
        std::string field;
        if (pos < line.size() && line[pos] == '"') {
            ++pos;
            for (;;) {
                if (pos == line.size()) return std::nullopt;
                const char ch = line[pos++];
                if (ch == '"') {
                    if (pos == line.size() || line[pos] != '"') break;
                    ++pos;
                }
                field += ch;
            }
            if (pos != line.size() && line[pos] != ',') return std::nullopt;
        } else {
            const auto comma = line.find(',', pos);
            const auto value = line.substr(pos, comma - pos);
            if (value.find('"') != std::string_view::npos) return std::nullopt;
            field = value;
            pos = comma == std::string_view::npos ? line.size() : comma;
        }
        fields.push_back(std::move(field));
        if (pos == line.size()) return fields;
        ++pos;
    }
}

} // namespace driver4vr
