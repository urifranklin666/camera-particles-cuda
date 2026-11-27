#include "hand-motion.hpp"

#include <algorithm>
#include <cmath>

namespace camera_particles {
namespace {
float elapsed(HandMotion::Clock::time_point end, HandMotion::Clock::time_point start)
{
    return std::chrono::duration<float>(end - start).count();
}

Point mix(Point a, Point b, float weight)
{
    return {a.x + (b.x - a.x) * weight, a.y + (b.y - a.y) * weight};
}

constexpr float stop_emitting_after = 0.26f;
}

void HandMotion::Landmark::update(Point sample, float seconds, bool fresh)
{
    if (!fresh) {
        measured = position = sample;
        velocity = {};
        return;
    }
    const float dt = std::max(seconds, 0.006f);
    Point motion{(sample.x - measured.x) / dt, (sample.y - measured.y) / dt};
    const float speed = std::hypot(motion.x, motion.y);
    if (speed > 3.5f) {
        motion.x *= 3.5f / speed;
        motion.y *= 3.5f / speed;
    }
    const float response = 8.0f + 22.0f * std::clamp((speed - 0.08f) / 1.5f, 0.0f, 1.0f);
    position = mix(position, sample, 1.0f - std::exp(-response * dt));
    velocity = mix(velocity, motion, 1.0f - std::exp(-16.0f * dt));
    measured = sample;
}

Point HandMotion::Landmark::predict(float seconds) const
{
    const float lead = std::clamp(seconds, 0.0f, 0.045f);
    return {position.x + velocity.x * lead, position.y + velocity.y * lead};
}

void HandMotion::observe(const std::vector<HandObservation> &hands, Clock::time_point captured_at, Point frame_scale)
{
    scale = frame_scale;
    const auto scaled = [&](Point point) { return Point{point.x * scale.x, point.y * scale.y}; };
    const size_t count = std::min(hands.size(), tracks.size());
    std::array<bool, 2> matched{};
    std::array<int, 2> assignments{-1, -1};

    // Pair by predicted wrist location so a change in detector order cannot swap fingers.
    for (size_t match = 0; match < count; ++match) {
        float nearest = 1.0f;
        int chosen_hand = -1, chosen_track = -1;
        for (size_t hand = 0; hand < count; ++hand) {
            if (assignments[hand] >= 0)
                continue;
            const auto wrist = scaled(hands[hand].wrist);
            for (size_t track = 0; track < tracks.size(); ++track) {
                const auto &previous = tracks[track];
                const float age = elapsed(captured_at, previous.seen);
                if (matched[track] || !previous.active || age > stop_emitting_after)
                    continue;
                const auto predicted = previous.wrist.predict(age);
                const float distance = std::hypot(wrist.x - predicted.x, wrist.y - predicted.y);
                if (distance < nearest && distance < 0.19f + 0.7f * age) {
                    nearest = distance;
                    chosen_track = int(track);
                    chosen_hand = int(hand);
                }
            }
        }
        if (chosen_hand < 0)
            break;
        assignments[chosen_hand] = chosen_track;
        matched[chosen_track] = true;
    }

    for (size_t hand = 0; hand < count; ++hand) {
        int slot = assignments[hand];
        const bool continuing = slot >= 0;
        if (!continuing) {
            // A distant detection starts a new track with zero velocity.
            for (size_t i = 0; i < tracks.size(); ++i) {
                if (!matched[i] && (slot < 0 || tracks[i].seen < tracks[slot].seen))
                    slot = int(i);
            }
            matched[slot] = true;
        }
        auto &track = tracks[slot];
        const float seconds = continuing ? elapsed(captured_at, track.seen) : 0.0f;
        track.wrist.update(scaled(hands[hand].wrist), seconds, continuing);
        for (size_t i = 0; i < track.fingertips.size(); ++i)
            track.fingertips[i].update(scaled(hands[hand].fingertips[i]), seconds, continuing);
        track.seen = captured_at;
        track.active = true;
    }
}

size_t HandMotion::emitters(Clock::time_point now, std::array<HandEmitter, 10> &output) const
{
    size_t count = 0;
    for (const auto &track : tracks) {
        const float age = elapsed(now, track.seen);
        if (!track.active || age >= stop_emitting_after)
            continue;
        // Ease out the emitter during a short dropout. Existing sparks keep their own lifetimes.
        const float weight = std::clamp((stop_emitting_after - age) / 0.16f, 0.0f, 1.0f);
        for (const auto &tip : track.fingertips) {
            const auto predicted = tip.predict(age);
            const Point position{predicted.x / scale.x, predicted.y / scale.y};
            if (position.x >= 0 && position.x < 1 && position.y >= 0 && position.y < 1)
                output[count++] = {position, tip.velocity, weight};
        }
    }
    return count;
}
}
