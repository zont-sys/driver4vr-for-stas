#ifndef KINECTFRAMES_H
#define KINECTFRAMES_H

#include <cmath>
#include <memory>
#include <vector>
#include <cstdint>

struct DepthFrame {
    int width = 0;
    int height = 0;
    std::vector<float> data;

    bool isKinectV2 = false;

    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;

    std::shared_ptr<const std::vector<uint8_t>> color;

    float GetDepthAt(int x, int y) const {
        if (x < 0 || y < 0 || x >= width || y >= height) return 0.0f;
        return data[y * width + x];
    }
};

struct Intrinsics {
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    int width = 0;
    int height = 0;
};

inline Intrinsics IntrinsicsOf(const DepthFrame& frame) {
    Intrinsics k;
    k.width = frame.width;
    k.height = frame.height;
    const double pi = 3.14159265358979323846;
    const double horizontal = (frame.isKinectV2 ? 70.0 : 57.0) * pi / 180.0;
    const double vertical = (frame.isKinectV2 ? 60.0 : 43.5) * pi / 180.0;
    k.fx = frame.fx > 0.0f ? frame.fx : static_cast<float>(frame.width * 0.5 / std::tan(horizontal * 0.5));
    k.fy = frame.fy > 0.0f ? frame.fy : static_cast<float>(frame.height * 0.5 / std::tan(vertical * 0.5));
    k.cx = frame.cx > 0.0f ? frame.cx : (frame.width - 1) * 0.5f;
    k.cy = frame.cy > 0.0f ? frame.cy : (frame.height - 1) * 0.5f;
    return k;
}

struct ColorFrame {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<uint8_t> data;

    void GetPixelAt(int x, int y, uint8_t& r, uint8_t& g, uint8_t& b) const {
        if (x < 0 || y < 0 || x >= width || y >= height || channels < 3) {
            r = g = b = 0;
            return;
        }

        int i = (y * width + x) * channels;
        r = data[i + 0];
        g = data[i + 1];
        b = data[i + 2];
    }
};

struct IrFrame {
    int width = 0;
    int height = 0;
    std::vector<float> data;

    float GetIrAt(int x, int y) const {
        if (x < 0 || y < 0 || x >= width || y >= height) return 0.0f;
        return data[y * width + x];
    }
};

#endif