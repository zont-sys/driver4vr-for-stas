#include "driver4vr/depth_frame.hpp"
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
namespace driver4vr {
namespace {
std::string read_token(std::istream& input) {
    std::string token;
    char ch{};
    while (input.get(ch)) {
        if (ch == '#') { input.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); continue; }
        if (ch > ' ') { token.push_back(ch); break; }
    }
    while (input.get(ch)) {
        if (ch <= ' ') {
            if (ch == '\r' && input.peek() == '\n') input.get();
            break;
        }
        token.push_back(ch);
    }
    if (token.empty()) throw std::runtime_error("Unexpected end of PGM header");
    return token;
}
std::size_t parse_size(const std::string& token, const char* field) {
    try {
        std::size_t used = 0;
        const auto value = std::stoull(token, &used);
        if (used != token.size() || value == 0 || value > 100000U) throw std::out_of_range("range");
        return static_cast<std::size_t>(value);
    } catch (...) { throw std::runtime_error(std::string("Invalid PGM ") + field); }
}
}
bool DepthFrame::valid() const noexcept {
    return width > 0 && height > 0 &&
           width <= std::numeric_limits<std::size_t>::max() / height &&
           depth_mm.size() == width * height;
}
std::uint16_t DepthFrame::at(std::size_t x, std::size_t y) const {
    if (!valid() || x >= width || y >= height) throw std::out_of_range("DepthFrame pixel outside frame");
    return depth_mm[y * width + x];
}
DepthFrame load_pgm_depth(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open depth image: " + path.string());
    const auto magic = read_token(input);
    if (magic != "P5" && magic != "P2") throw std::runtime_error("Expected PGM P2 or P5");
    const auto width = parse_size(read_token(input), "width");
    const auto height = parse_size(read_token(input), "height");
    const auto max_value = parse_size(read_token(input), "maximum value");
    if (max_value > 65535U || width > 100000000U / height)
        throw std::runtime_error("PGM dimensions or maximum value exceed supported limits");
    DepthFrame frame{width, height, std::vector<std::uint16_t>(width * height)};
    if (magic == "P2") {
        for (auto& pixel : frame.depth_mm) {
            const auto token = read_token(input);
            std::size_t used = 0; unsigned long value{};
            try { value = std::stoul(token, &used); } catch (...) { throw std::runtime_error("Invalid P2 pixel"); }
            if (used != token.size() || value > max_value) throw std::runtime_error("P2 pixel out of range");
            pixel = static_cast<std::uint16_t>(value);
        }
    } else {
        const bool wide = max_value > 255U;
        for (auto& pixel : frame.depth_mm) {
            const int high = input.get();
            if (high == std::char_traits<char>::eof()) throw std::runtime_error("Truncated P5 image");
            unsigned value = static_cast<unsigned char>(high);
            if (wide) {
                const int low = input.get();
                if (low == std::char_traits<char>::eof()) throw std::runtime_error("Truncated 16-bit P5 image");
                value = (value << 8U) | static_cast<unsigned char>(low);
            }
            if (value > max_value) throw std::runtime_error("P5 pixel out of range");
            pixel = static_cast<std::uint16_t>(value);
        }
    }
    return frame;
}
} // namespace driver4vr
