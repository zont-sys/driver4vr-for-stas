#pragma once

#include "driver4vr/depth_frame.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace driver4vr {

struct RecordedDepthFrameMetadata {
    std::uint64_t frame_index{};
    // Raw Kinect v1 device-clock ticks (60 MHz), not milliseconds.
    std::uint32_t sensor_timestamp_ticks{};
    std::uint64_t arrival_monotonic_ns{};
};

// Deterministic, offline playback of a directory containing PGM depth frames.
// Files are read in lexicographical filename order. Use zero-padded frame names
// (for example depth_000001.pgm) to preserve numeric capture order.
class PgmSequenceSource {
public:
    explicit PgmSequenceSource(std::filesystem::path directory, bool loop = false);

    // Returns the next frame, or std::nullopt after the final frame when loop=false.
    // Throws if a frame cannot be decoded or its dimensions differ from the sequence.
    [[nodiscard]] std::optional<DepthFrame> next();

    void rewind() noexcept;

    [[nodiscard]] std::size_t frame_count() const noexcept { return files_.size(); }
    [[nodiscard]] std::size_t frames_read() const noexcept { return frames_read_; }
    [[nodiscard]] const std::filesystem::path& current_path() const noexcept { return current_path_; }
    [[nodiscard]] const std::filesystem::path& directory() const noexcept { return directory_; }
    [[nodiscard]] const std::optional<RecordedDepthFrameMetadata>& current_metadata() const noexcept {
        return current_metadata_;
    }

private:
    std::filesystem::path directory_;
    std::vector<std::filesystem::path> files_;
    std::vector<std::optional<RecordedDepthFrameMetadata>> metadata_;
    std::filesystem::path current_path_;
    std::optional<RecordedDepthFrameMetadata> current_metadata_;
    std::size_t next_index_{0};
    std::size_t frames_read_{0};
    bool loop_{false};
    std::optional<std::size_t> expected_width_;
    std::optional<std::size_t> expected_height_;
};

} // namespace driver4vr
