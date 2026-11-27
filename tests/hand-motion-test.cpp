#include "hand-motion.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>

using namespace camera_particles;
using namespace std::chrono_literals;

static HandObservation hand(float x)
{
    HandObservation result{};
    result.wrist = {x, 0.6f};
    result.fingertips.fill({x, 0.5f});
    return result;
}

int main()
{
    const auto start = HandMotion::Clock::now();
    const Point scale{16.0f / 9, 1.0f};
    std::array<HandEmitter, 10> emitters;
    HandMotion motion;
    motion.observe({hand(0.25f), hand(0.75f)}, start, scale);
    motion.observe({hand(0.751f), hand(0.251f)}, start + 50ms, scale);
    if (motion.emitters(start + 50ms, emitters) != 10 ||
        !std::all_of(emitters.begin(), emitters.end(), [](auto item) {
            return std::abs(item.velocity.x) < 0.08f;
        }) || emitters[0].position.x >= 0.251f || emitters[5].position.x >= 0.751f) {
        std::cerr << "Jitter must be smoothed and changing detection order must preserve hand identity\n";
        return 1;
    }

    motion.observe({hand(0.75f), hand(0.34f)}, start + 100ms, scale);
    if (motion.emitters(start + 118ms, emitters) != 10 ||
        emitters.front().velocity.x < 1.0f || std::abs(emitters.back().velocity.x) >= 0.08f) {
        std::cerr << "Fast motion must create a directional velocity for the moving hand only\n";
        return 1;
    }

    motion.observe({}, start + 160ms, scale);
    if (motion.emitters(start + 290ms, emitters) != 10 ||
        emitters.front().weight >= 0.6f || motion.emitters(start + 370ms, emitters) != 0) {
        std::cerr << "A lost hand must fade and then stop spawning sparks\n";
        return 1;
    }

    motion.observe({hand(0.6f)}, start + 500ms, scale);
    if (motion.emitters(start + 500ms, emitters) != 5 ||
        std::abs(emitters.front().position.x - 0.6f) > 0.001f || emitters.front().velocity.x != 0) {
        std::cerr << "A new detection must start with no velocity inherited from a lost hand\n";
        return 1;
    }
}
