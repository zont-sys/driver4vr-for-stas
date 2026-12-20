#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>
namespace driver4vr {
struct DepthFrame {
    std::size_t width{};
    std::size_t height{};
    std::vector<std::uint16_t> depth_mm; // 0 = invalid/no return
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] std::uint16_t at(std::size_t x, std::size_t y) const;
};
[[nodiscard]] DepthFrame load_pgm_depth(const std::filesystem::path& path);
} // namespace driver4vr
