#include "driver4vr/pgm_sequence.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace driver4vr {
namespace {

bool is_pgm_file(const std::filesystem::path& path) {
    auto extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return extension == ".pgm";
}

} // namespace

PgmSequenceSource::PgmSequenceSource(std::filesystem::path directory, bool loop)
    : directory_(std::move(directory)), loop_(loop) {
    std::error_code error;
    if (!std::filesystem::is_directory(directory_, error) || error) {
        throw std::invalid_argument("Depth sequence path is not a readable directory: " +
                                    directory_.string());
    }

    std::filesystem::directory_iterator iterator(directory_, error);
    if (error) {
        throw std::runtime_error("Cannot enumerate depth sequence directory: " +
                                 directory_.string() + ": " + error.message());
    }

    const std::filesystem::directory_iterator end;
    while (iterator != end) {
        std::error_code entry_error;
        if (iterator->is_regular_file(entry_error) && !entry_error &&
            is_pgm_file(iterator->path())) {
            files_.push_back(iterator->path());
        }

        iterator.increment(error);
        if (error) {
            throw std::runtime_error("Error while enumerating depth sequence directory: " +
                                     error.message());
        }
    }

    std::sort(files_.begin(), files_.end());
    if (files_.empty()) {
        throw std::invalid_argument("No .pgm depth frames found in: " + directory_.string());
    }
}

std::optional<DepthFrame> PgmSequenceSource::next() {
    if (next_index_ >= files_.size()) {
        if (!loop_) {
            return std::nullopt;
        }
        next_index_ = 0;
    }

    const auto& path = files_[next_index_];
    auto frame = load_pgm_depth(path);

    if (expected_width_ && expected_height_ &&
        (frame.width != *expected_width_ || frame.height != *expected_height_)) {
        throw std::runtime_error(
            "Depth sequence frame dimensions changed at " + path.filename().string() +
            "; expected " + std::to_string(*expected_width_) + "x" +
            std::to_string(*expected_height_) + ", received " +
            std::to_string(frame.width) + "x" + std::to_string(frame.height));
    }

    if (!expected_width_) {
        expected_width_ = frame.width;
        expected_height_ = frame.height;
    }

    current_path_ = path;
    ++next_index_;
    ++frames_read_;
    return frame;
}

void PgmSequenceSource::rewind() noexcept {
    next_index_ = 0;
    frames_read_ = 0;
    current_path_.clear();
}

} // namespace driver4vr
