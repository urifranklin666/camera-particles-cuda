#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace camera_particles {

struct Point {
    float x;
    float y;
};

struct HandObservation {
    Point wrist;
    std::array<Point, 5> fingertips;
};

struct FaceObservation {
    // Eyes and mouth corners are named from the subject's point of view.
    Point right_eye;
    Point left_eye;
    Point nose;
    Point mouth_right;
    Point mouth_left;
};

struct Frame {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba;
    bool mask = false;
    bool hands = false;
    unsigned generation = 0;
    std::chrono::steady_clock::time_point captured_at{};
    bool clean_edges = false;
    bool face = false;
};

struct TrackingResult {
    std::vector<uint8_t> mask;
    std::vector<uint8_t> foreground;
    std::vector<HandObservation> hands;
    std::optional<FaceObservation> face;
    int mask_width = 0;
    int mask_height = 0;

    bool has_mask() const { return !mask.empty(); }
    unsigned generation = 0;
    std::chrono::steady_clock::time_point captured_at{};
};

class Tracker {
public:
    Tracker(const std::string &model_dir, const std::string &runtime_dir);
    ~Tracker();
    TrackingResult run(const Frame &frame);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
