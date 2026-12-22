#include "driver4vr/pgm_sequence.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>

namespace driver4vr {
namespace {

bool is_pgm_file(const std::filesystem::path& path) {
    auto extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return extension == ".pgm";
}

std::uint64_t parse_u64(const std::string& value, const char* field) {
    std::uint64_t parsed{};
    const char* const end = value.data() + value.size();
    const auto [next, error] = std::from_chars(value.data(), end, parsed);
    if (error != std::errc{} || next != end) {
        throw std::runtime_error(std::string("Invalid recording metadata field: ") + field);
    }
    return parsed;
}

std::unordered_map<std::string, RecordedDepthFrameMetadata> load_recording_metadata(
    const std::filesystem::path& path) {
    std::unordered_map<std::string, RecordedDepthFrameMetadata> result;
    std::error_code error;
    const bool exists = std::filesystem::exists(path, error);
    if (error) {
        throw std::runtime_error("Cannot inspect recording metadata: " + path.string() +
                                 ": " + error.message());
    }
    if (!exists) {
        return result;
    }

    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open recording metadata: " + path.string());
    }

    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("Unsupported recording metadata header: " + path.string());
    }
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    // Older recordings used the misleading *_ms name for the same raw 60 MHz ticks.
    const bool supported_header =
        line == "filename,frame_index,sensor_timestamp_ticks,arrival_monotonic_ns" ||
        line == "filename,frame_index,sensor_timestamp_ms,arrival_monotonic_ns";
    if (!supported_header) {
        throw std::runtime_error("Unsupported recording metadata header: " + path.string());
    }

    std::size_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }

        std::stringstream row(line);
        std::string filename;
        std::string frame_index;
        std::string sensor_timestamp;
        std::string arrival_timestamp;
        if (!std::getline(row, filename, ',') ||
            !std::getline(row, frame_index, ',') ||
            !std::getline(row, sensor_timestamp, ',') ||
            !std::getline(row, arrival_timestamp, ',') ||
            !row.eof()) {
            throw std::runtime_error("Malformed recording metadata at line " +
                                     std::to_string(line_number));
        }

        const auto sensor_value = parse_u64(sensor_timestamp, "sensor_timestamp_ticks");
        if (sensor_value > 0xffffffffULL || filename.empty()) {
            throw std::runtime_error("Recording metadata value out of range at line " +
                                     std::to_string(line_number));
        }

        RecordedDepthFrameMetadata metadata{
            parse_u64(frame_index, "frame_index"),
            static_cast<std::uint32_t>(sensor_value),
            parse_u64(arrival_timestamp, "arrival_monotonic_ns")
        };
        if (!result.emplace(filename, metadata).second) {
            throw std::runtime_error("Duplicate recording metadata at line " +
                                     std::to_string(line_number));
        }
    }

    if (input.bad()) {
        throw std::runtime_error("Cannot read recording metadata: " + path.string());
    }
    return result;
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

    const auto metadata_by_filename = load_recording_metadata(directory_ / "recording.csv");
    metadata_.reserve(files_.size());
    for (const auto& file : files_) {
        const auto found = metadata_by_filename.find(file.filename().string());
        if (found == metadata_by_filename.end()) {
            metadata_.push_back(std::nullopt);
        } else {
            metadata_.push_back(found->second);
        }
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
    current_metadata_ = metadata_[next_index_];
    ++next_index_;
    ++frames_read_;
    return frame;
}

void PgmSequenceSource::rewind() noexcept {
    next_index_ = 0;
    frames_read_ = 0;
    current_path_.clear();
    current_metadata_.reset();
}

} // namespace driver4vr
