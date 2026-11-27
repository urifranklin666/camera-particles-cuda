#pragma once

#include "tracking.hpp"

namespace camera_particles {

struct HandEmitter {
    Point position;
    Point velocity; // Measured in short sides of the frame per second.
    float weight;
};

class HandMotion {
public:
    using Clock = std::chrono::steady_clock;

    void observe(const std::vector<HandObservation> &hands, Clock::time_point captured_at, Point scale);
    size_t emitters(Clock::time_point now, std::array<HandEmitter, 10> &output) const;

private:
    struct Landmark {
        Point measured{};
        Point position{};
        Point velocity{};

        void update(Point sample, float seconds, bool fresh);
        Point predict(float seconds) const;
    };

    struct Track {
        Landmark wrist;
        std::array<Landmark, 5> fingertips;
        Clock::time_point seen{};
        bool active = false;
    };

    std::array<Track, 2> tracks;
    Point scale{1, 1};
};
}
