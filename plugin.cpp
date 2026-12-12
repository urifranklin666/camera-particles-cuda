#include "hand-motion.hpp"
#include "spectrum-source.hpp"
#include "tracking.hpp"

#include <obs-module.h>
#include <graphics/vec2.h>
#include <graphics/vec4.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>

OBS_DECLARE_MODULE()

namespace {
using namespace camera_particles;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

std::string runtime_dir;

enum class Mode { Camera, Cutout, Mask };
enum class Kind { Hands, Outline, Embers, Dissolve };
enum class DissolveAction { None, Play, Dissolve, Rebuild };

struct Settings {
    Mode mode = Mode::Camera;
    float threshold = 0.5f;
    float cleanup_floor = 0;
    float softness_power = 1;
    float intensity = 1.0f;
    int fps = 18;
    bool hands = true;
    bool outline = true;
    bool embers = true;
    bool echoes = false;
    bool halftone = false;
    float halftone_spacing = 8;
    float echo_strength = 0.65f;
    bool smoke = false;
    float smoke_strength = 0.6f;
    uint32_t smoke_color = 0xffc4c2c9;
    bool eye_glow = false;
    float eye_strength = 0.8f;
    uint32_t eye_color = 0xff1c2cff;
    bool possession = false;
    float possession_strength = 0.7f;

    bool tracks_hands() const { return hands && mode != Mode::Mask; }
    bool tracks_mask() const { return outline || embers || echoes || smoke || mode != Mode::Camera; }
    bool tracks_face() const { return (eye_glow || possession) && mode != Mode::Mask; }
};

struct Particle {
    Kind kind;
    Point position;
    Point velocity;
    float size;
    float age;
    float lifetime;
    float trail_seconds;
    uint32_t color;
};

struct EmissionPoint {
    Point position;
    Point motion{};
};

class Filter {
public:
    Filter(obs_source_t *source, const char *effect_path, const char *model_dir)
        : source(source)
    {
        particles.reserve(750);
        edges.reserve(500);
        obs_enter_graphics();
        effect = gs_effect_create_from_file(effect_path, nullptr);
        if (effect) {
            camera = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
            small = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
        }
        obs_leave_graphics();
        if (!camera || !small) {
            free_graphics();
            throw std::runtime_error("Could not initialize OBS graphics resources");
        }
        try {
            worker = std::thread([this, dir = std::string(model_dir)] { track(dir); });
        } catch (...) {
            free_graphics();
            throw;
        }
    }

    void register_hotkey(obs_source_t *parent)
    {
        if (!parent || hotkeys[0] != OBS_INVALID_HOTKEY_ID)
            return;

        // OBS treats filters as private sources. Save the bindings with the owning camera.
        const auto add = [&](const char *id, const char *label, obs_hotkey_func callback) {
            const auto name = std::string(id) + obs_source_get_uuid(source);
            const auto description = std::string(label) + " (" + obs_source_get_name(source) + ")";
            return obs_hotkey_register_source(parent, name.c_str(), description.c_str(), callback, this);
        };
        hotkeys[0] = add("camera_particles_dissolve.", "Dissolve and rebuild",
            [](void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed) {
                if (pressed)
                    static_cast<Filter *>(data)->request_dissolve(DissolveAction::Play);
            });
        hotkeys[1] = add("camera_particles_dissolve_hold.", "Dissolve",
            [](void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed) {
                if (pressed)
                    static_cast<Filter *>(data)->request_dissolve(DissolveAction::Dissolve);
            });
        hotkeys[2] = add("camera_particles_rebuild.", "Rebuild",
            [](void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed) {
                if (pressed)
                    static_cast<Filter *>(data)->request_dissolve(DissolveAction::Rebuild);
            });
    }

    void unregister_hotkey()
    {
        for (auto &hotkey : hotkeys) {
            if (hotkey != OBS_INVALID_HOTKEY_ID)
                obs_hotkey_unregister(hotkey);
            hotkey = OBS_INVALID_HOTKEY_ID;
        }
    }

    void request_dissolve(DissolveAction action)
    {
        std::lock_guard lock(settings_mutex);
        if (settings.mode == Mode::Cutout) {
            dissolve_action = action;
            dissolve_requested = Clock::now();
        }
    }

    ~Filter()
    {
        unregister_hotkey();
        {
            std::lock_guard lock(mailbox);
            stopping = true;
        }
        wake.notify_one();
        worker.join();
        free_graphics();
    }

    void update(obs_data_t *data)
    {
        std::lock_guard lock(settings_mutex);
        settings.mode = static_cast<Mode>(std::clamp(obs_data_get_int(data, "mode"), 0LL, 2LL));
        settings.threshold = float(std::clamp(obs_data_get_double(data, "threshold"), 0.22, 0.78));
        settings.cleanup_floor = float(std::clamp(obs_data_get_int(data, "mask_cleanup"), 0LL, 40LL)) / 50;
        const float softness = float(std::clamp(obs_data_get_int(data, "edge_softness"), -100LL, 100LL));
        settings.softness_power = std::exp2(-0.015f * softness);
        settings.intensity = float(std::clamp(obs_data_get_double(data, "intensity"), 0.25, 2.0));
        settings.fps = int(std::clamp(obs_data_get_int(data, "tracking_fps"), 5LL, 30LL));
        settings.hands = obs_data_get_bool(data, "hands");
        settings.outline = obs_data_get_bool(data, "outline");
        settings.embers = obs_data_get_bool(data, "embers");
        settings.echoes = obs_data_get_bool(data, "echoes");
        settings.halftone = obs_data_get_bool(data, "halftone");
        settings.halftone_spacing = float(std::clamp(obs_data_get_int(data, "halftone_spacing"), 3LL, 24LL));
        settings.echo_strength = float(std::clamp(obs_data_get_double(data, "echo_strength"), 0.1, 1.0));
        settings.smoke = obs_data_get_bool(data, "smoke");
        settings.smoke_strength = float(std::clamp(obs_data_get_double(data, "smoke_strength"), 0.1, 1.0));
        settings.smoke_color = uint32_t(obs_data_get_int(data, "smoke_color"));
        settings.eye_glow = obs_data_get_bool(data, "eye_glow");
        settings.eye_strength = float(std::clamp(obs_data_get_double(data, "eye_strength"), 0.1, 1.0));
        settings.eye_color = uint32_t(obs_data_get_int(data, "eye_color"));
        settings.possession = obs_data_get_bool(data, "possession");
        settings.possession_strength = float(std::clamp(obs_data_get_double(data, "possession_strength"), 0.1, 1.0));
    }

    void render()
    {
        auto *target = obs_filter_get_target(source);
        auto *parent = obs_filter_get_parent(source);
        if (!target || !parent)
            return;

        Settings current;
        {
            std::lock_guard lock(settings_mutex);
            current = settings;
        }
        const auto width = obs_source_get_base_width(target);
        const auto height = obs_source_get_base_height(target);
        const bool analyze = worker_ready.load() &&
            (current.tracks_mask() || current.tracks_hands() || current.tracks_face());
        if (!width || !height || (!analyze && (!current.halftone || current.mode == Mode::Mask))) {
            obs_source_skip_video_filter(source);
            return;
        }

        const auto now = Clock::now();
        const auto frame_time = obs_get_video_frame_time();
        if (width != video_width || height != video_height || current.tracks_mask() != mask_enabled ||
            current.tracks_hands() != hands_enabled || current.tracks_face() != face_enabled ||
            now - last_update > 500ms) {
            reset(width, height, current);
        }

        if (rendered_frame != frame_time || !gs_texrender_get_texture(camera)) {
            if (!render_camera(target, parent)) {
                obs_source_skip_video_filter(source);
                return;
            }
            rendered_frame = frame_time;
            if (analyze) {
                read_staged();
                const auto interval = std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double>(1.0 / current.fps));
                if (now >= next_capture) {
                    stage_camera(now, current.mode == Mode::Cutout);
                    next_capture = std::max(next_capture + interval, now);
                }
                const float dt = std::min(0.05f, std::chrono::duration<float>(now - last_update).count());
                update_dissolve(current, now, dt);
                echo_motion = std::max(0.0f, echo_motion - dt * 2.0f);
                apply_tracking(current);
                update_face(dt, now);
                update_echoes(current, now);
                update_particles(current, now, dt);
                possession_ready = render_possession(current, now);
            } else {
                possession_ready = false;
            }
            last_update = now;
        }
        draw(current, now, analyze);
    }

private:
    obs_source_t *source;
    std::mutex settings_mutex;
    Settings settings;
    std::array<obs_hotkey_id, 3> hotkeys{OBS_INVALID_HOTKEY_ID, OBS_INVALID_HOTKEY_ID, OBS_INVALID_HOTKEY_ID};
    DissolveAction dissolve_action = DissolveAction::None;
    Clock::time_point dissolve_requested{};
    // The cutout is fully dissolved at 1. Direction is 1 while dissolving and -1 while rebuilding.
    float dissolve_progress = 0;
    int dissolve_direction = 0;
    bool dissolve_returns = false;
    Clock::time_point dissolve_held{};

    std::thread worker;
    std::mutex mailbox;
    std::condition_variable wake;
    std::optional<Frame> pending;
    std::optional<TrackingResult> completed;
    bool stopping = false;
    std::atomic<bool> worker_ready{false};

    gs_effect_t *effect = nullptr;
    gs_texrender_t *camera = nullptr;
    gs_texrender_t *small = nullptr;
    gs_texrender_t *possessed = nullptr;
    bool possession_ready = false;
    gs_texture_t *image = nullptr;
    gs_texture_t *mask = nullptr;
    gs_texture_t *foreground = nullptr;
    gs_stagesurf_t *stage = nullptr;
    bool staged = false;
    bool staged_clean_edges = false;
    Clock::time_point captured_at{};
    uint32_t video_width = 0, video_height = 0;
    uint32_t analysis_width = 0, analysis_height = 0;
    uint64_t rendered_frame = UINT64_MAX;
    unsigned generation = 0;
    bool mask_enabled = false, hands_enabled = false, face_enabled = false;
    Clock::time_point next_capture{}, last_update{};
    const Clock::time_point created = Clock::now();
    struct Face {
        // Ordered left to right in the frame.
        std::array<Point, 2> eyes{};
        Clock::time_point seen{};
        float visibility = 0;
        bool tracked = false;
    } face;
    TrackingResult tracking;
    HandMotion hand_motion;
    std::vector<Point> edges;
    float edge_threshold = -1;
    std::vector<Particle> particles;
    struct EchoFrame {
        gs_texrender_t *texture = nullptr;
        Clock::time_point captured{};
    };
    std::array<EchoFrame, 5> history{};
    size_t next_echo = 0;
    Clock::time_point last_echo{};
    float echo_motion = 0;
    std::array<float, 4> emission{};
    std::mt19937 random{std::random_device{}()};

    void free_graphics()
    {
        obs_enter_graphics();
        gs_stagesurface_destroy(stage);
        gs_texture_destroy(mask);
        gs_texture_destroy(foreground);
        gs_texrender_destroy(small);
        gs_texrender_destroy(possessed);
        gs_texrender_destroy(camera);
        for (auto &echo : history)
            gs_texrender_destroy(echo.texture);
        gs_effect_destroy(effect);
        obs_leave_graphics();
    }

    void track(const std::string &dir)
    {
        try {
            Tracker tracker(dir, runtime_dir);
            // Warm the person and palm paths while OBS passes the camera through.
            Frame warmup{192, 108, std::vector<uint8_t>(192 * 108 * 4, 0), true, true, 0};
            tracker.run(warmup);
            worker_ready.store(true);
            blog(LOG_INFO, "[camera-particles-cuda] CUDA active for person matting, hand tracking and face detection");
            while (true) {
                Frame frame;
                {
                    std::unique_lock lock(mailbox);
                    wake.wait(lock, [this] { return stopping || pending.has_value(); });
                    if (stopping)
                        return;
                    frame = std::move(*pending);
                    pending.reset();
                }
                auto result = tracker.run(frame);
                {
                    std::lock_guard lock(mailbox);
                    completed = std::move(result);
                }
            }
        } catch (const std::exception &error) {
            worker_ready.store(false);
            blog(LOG_ERROR, "[camera-particles-cuda] Tracking unavailable: %s", error.what());
        }
    }

    void reset(uint32_t width, uint32_t height, const Settings &current)
    {
        if (!stage || width != video_width || height != video_height || current.tracks_mask() != mask_enabled) {
            const double factor = std::min(1.0, (current.tracks_mask() ? 640.0 : 384.0) / std::max(width, height));
            analysis_width = std::max(32u, uint32_t(std::lround(width * factor)));
            analysis_height = std::max(32u, uint32_t(std::lround(height * factor)));
            gs_stagesurface_destroy(stage);
            stage = gs_stagesurface_create(analysis_width, analysis_height, GS_RGBA);
        }
        video_width = width;
        video_height = height;
        mask_enabled = current.tracks_mask();
        hands_enabled = current.tracks_hands();
        face_enabled = current.tracks_face();
        face = {};
        possession_ready = false;
        ++generation;
        rendered_frame = UINT64_MAX;
        staged = false;
        last_update = Clock::now();
        next_capture = last_update;
        tracking = {};
        hand_motion = {};
        clear_echoes();
        // A held dissolve survives a hidden source or a changed effect. Anything mid-flight restarts.
        if (dissolve_direction != 0 || dissolve_progress < 1) {
            dissolve_progress = 0;
            dissolve_direction = 0;
        }
        edges.clear();
        particles.clear();
        emission.fill(0);
    }

    bool render_camera(obs_source_t *target, obs_source_t *parent)
    {
        gs_texrender_reset(camera);
        if (!gs_texrender_begin(camera, video_width, video_height))
            return false;
        vec4 clear;
        vec4_zero(&clear);
        gs_clear(GS_CLEAR_COLOR, &clear, 0, 0);
        gs_ortho(0, float(video_width), 0, float(video_height), -100, 100);
        gs_blend_state_push();
        gs_blend_function_separate(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA, GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
        if (target == parent && !(obs_source_get_output_flags(parent) & (OBS_SOURCE_CUSTOM_DRAW | OBS_SOURCE_ASYNC)))
            obs_source_default_render(target);
        else
            obs_source_video_render(target);
        gs_blend_state_pop();
        gs_texrender_end(camera);
        return true;
    }

    void stage_camera(Clock::time_point now, bool clean_edges)
    {
        if (!stage)
            return;
        gs_texrender_reset(small);
        if (!gs_texrender_begin(small, analysis_width, analysis_height))
            return;
        gs_ortho(0, float(analysis_width), 0, float(analysis_height), -100, 100);
        gs_blend_state_push();
        gs_enable_blending(false);
        draw_image("Draw", analysis_width, analysis_height);
        gs_blend_state_pop();
        gs_texrender_end(small);
        gs_stage_texture(stage, gs_texrender_get_texture(small));
        staged = true;
        captured_at = now;
        staged_clean_edges = clean_edges;
    }

    void read_staged()
    {
        if (!staged)
            return;
        staged = false;
        uint8_t *data = nullptr;
        uint32_t stride = 0;
        Frame frame;
        frame.width = int(analysis_width);
        frame.height = int(analysis_height);
        frame.mask = mask_enabled;
        frame.hands = hands_enabled;
        frame.face = face_enabled;
        frame.generation = generation;
        frame.captured_at = captured_at;
        frame.clean_edges = staged_clean_edges;
        const uint32_t row_size = analysis_width * 4;
        frame.rgba.resize(size_t(row_size) * analysis_height);
        if (!gs_stagesurface_map(stage, &data, &stride))
            return;

        for (uint32_t row = 0; row < analysis_height; ++row)
            std::memcpy(frame.rgba.data() + row * row_size, data + row * stride, row_size);
        gs_stagesurface_unmap(stage);
        {
            std::lock_guard lock(mailbox);
            pending = std::move(frame);
        }
        wake.notify_one();
    }

    static void upload_texture(gs_texture_t *&texture, gs_color_format format, uint32_t width,
                               uint32_t height, const uint8_t *bytes, uint32_t stride)
    {
        if (!texture || gs_texture_get_width(texture) != width || gs_texture_get_height(texture) != height) {
            gs_texture_destroy(texture);
            texture = gs_texture_create(width, height, format, 1, nullptr, GS_DYNAMIC);
        }
        if (texture)
            gs_texture_set_image(texture, bytes, stride, false);
    }

    void apply_tracking(const Settings &current)
    {
        std::optional<TrackingResult> next;
        {
            std::lock_guard lock(mailbox);
            next.swap(completed);
        }
        const bool refreshed = next && next->generation == generation;
        if (refreshed) {
            if (current.echoes && current.mode != Mode::Mask)
                detect_echo_motion(*next);
            tracking = std::move(*next);
            if (current.tracks_hands()) {
                const float short_side = float(std::min(video_width, video_height));
                const Point scale{video_width / short_side, video_height / short_side};
                hand_motion.observe(tracking.hands, tracking.captured_at, scale);
            }
            if (current.tracks_face() && tracking.face) {
                std::array<Point, 2> eyes{tracking.face->right_eye, tracking.face->left_eye};
                if (eyes[0].x > eyes[1].x)
                    std::swap(eyes[0], eyes[1]);
                // Light smoothing hides detector jitter without trailing a turning head.
                const float blend = face.tracked ? 0.7f : 1.0f;
                for (size_t i = 0; i < eyes.size(); ++i) {
                    face.eyes[i].x += (eyes[i].x - face.eyes[i].x) * blend;
                    face.eyes[i].y += (eyes[i].y - face.eyes[i].y) * blend;
                }
                face.seen = tracking.captured_at;
                face.tracked = true;
            }
            if (tracking.has_mask()) {
                const auto width = uint32_t(tracking.mask_width);
                const auto height = uint32_t(tracking.mask_height);
                upload_texture(mask, GS_R8, width, height, tracking.mask.data(), width);
                if (!tracking.foreground.empty())
                    upload_texture(foreground, GS_RGBA, width, height, tracking.foreground.data(), width * 4);
            }
        }
        const bool needs_edges = current.outline || dissolve_progress > 0;
        if (!tracking.has_mask() || !needs_edges ||
            (!refreshed && !edges.empty() && current.threshold == edge_threshold))
            return;

        edge_threshold = current.threshold;
        edges.clear();
        const int cutoff = int(std::ceil(255 * current.threshold));
        const int width = tracking.mask_width, height = tracking.mask_height;
        const int step = std::max(2, std::max(width, height) / 150);
        for (int y = 1; y < height - step; y += step) {
            for (int x = 1; x < width - step; x += step) {
                const int i = y * width + x;
                const bool inside = tracking.mask[i] >= cutoff;
                if (inside != (tracking.mask[i + step] >= cutoff))
                    edges.push_back({(x + step * 0.5f) / width, (y + 0.5f) / height});
                else if (inside != (tracking.mask[i + step * width] >= cutoff))
                    edges.push_back({(x + 0.5f) / width, (y + step * 0.5f) / height});
            }
        }
    }

    float uniform(float min, float max)
    {
        return std::uniform_real_distribution<float>(min, max)(random);
    }

    template<typename Position>
    void emit(Kind kind, float rate, float dt, Position position)
    {
        constexpr uint32_t palettes[][3] = {
            {0xd9f6ff, 0x80d7ff, 0x52a3ff},
            {0x77c5ff, 0x54aaff, 0x3864fa},
            {0x6bbfff, 0x3675f9, 0x2546f8},
            {0xb8e9ff, 0x5ebeff, 0x266fff},
        };
        const auto index = static_cast<size_t>(kind);
        auto &budget = emission[index];
        budget += rate * dt;
        const bool ember = kind == Kind::Embers;
        const float short_side = float(std::min(video_width, video_height));
        while (budget >= 1 && particles.size() < 750) {
            budget -= 1;
            const auto sample = position();
            const float angle = uniform(0, 6.28319f);
            const float speed = uniform(0.045f, kind == Kind::Outline ? 0.16f : 0.37f);
            const Point velocity = ember
                ? Point{uniform(-0.033f, 0.040f), uniform(-0.175f, -0.055f)}
                : Point{std::cos(angle) * speed, std::sin(angle) * speed - 0.04f};
            const float gesture = gesture_strength(sample.motion);
            const float lifetime = ember ? uniform(2.7f, 5.2f) : uniform(0.3f, 0.85f);
            particles.push_back({kind, {sample.position.x * video_width, sample.position.y * video_height},
                {(velocity.x + sample.motion.x * 0.3f * gesture) * short_side,
                 (velocity.y + sample.motion.y * 0.3f * gesture) * short_side},
                uniform(0.7f, 2.0f) * short_side / 540, 0, lifetime,
                0.032f + 0.055f * gesture, palettes[index][random() % 3]});
        }
        budget = std::min(budget, 1.0f);
    }

    static float gesture_strength(Point motion)
    {
        return std::clamp((std::hypot(motion.x, motion.y) - 0.12f) / 1.6f, 0.0f, 1.0f);
    }

    void emit_hands(const Settings &current, Clock::time_point now, float dt)
    {
        std::array<HandEmitter, 10> emitters;
        const size_t count = hand_motion.emitters(now, emitters);
        float total = 0;
        std::array<float, 10> cumulative;
        for (size_t i = 0; i < count; ++i) {
            total += emitters[i].weight * (1 + 0.6f * gesture_strength(emitters[i].velocity));
            cumulative[i] = total;
        }
        if (total <= 0)
            return;

        const float short_side = float(std::min(video_width, video_height));
        emit(Kind::Hands, 10.0f * total * current.intensity, dt, [&] {
            const auto end = cumulative.begin() + count;
            const auto found = std::upper_bound(cumulative.begin(), end, uniform(0.0f, total));
            const auto &emitter = emitters[std::min(size_t(found - cumulative.begin()), count - 1)];
            const float trail = uniform(0, 0.055f) * gesture_strength(emitter.velocity);
            const Point position{
                emitter.position.x - emitter.velocity.x * trail * short_side / video_width,
                emitter.position.y - emitter.velocity.y * trail * short_side / video_height,
            };
            return EmissionPoint{position, emitter.velocity};
        });
    }

    void update_particles(const Settings &current, Clock::time_point now, float dt)
    {
        if (current.mode == Mode::Mask) {
            particles.clear();
            return;
        }
        if (current.hands && dissolve_progress < 0.9f)
            emit_hands(current, now, dt);
        if (dissolve_progress > 0.07f && dissolve_progress < 0.94f && !edges.empty())
            emit(Kind::Dissolve, 210 * current.intensity, dt, [&] { return EmissionPoint{edges[random() % edges.size()]}; });
        if (current.outline && dissolve_progress < 0.9f && !edges.empty())
            emit(Kind::Outline, 90 * current.intensity, dt, [&] { return EmissionPoint{edges[random() % edges.size()]}; });
        if (current.embers && tracking.has_mask() && mask)
            emit(Kind::Embers, 45 * current.intensity, dt, [&] { return EmissionPoint{{uniform(0, 1), uniform(0.35f, 1)}}; });

        particles.erase(std::remove_if(particles.begin(), particles.end(), [&](Particle &p) {
            p.age += dt;
            p.position.x += p.velocity.x * dt;
            p.position.y += p.velocity.y * dt;
            if (p.kind == Kind::Hands)
                p.velocity.y += 0.18f * std::min(video_width, video_height) * dt;
            const bool enabled = p.kind == Kind::Hands ? current.hands
                : p.kind == Kind::Outline ? current.outline
                : p.kind == Kind::Embers ? current.embers : current.mode == Mode::Cutout;
            return !enabled || p.age >= p.lifetime;
        }), particles.end());
    }

    void update_face(float dt, Clock::time_point now)
    {
        const bool visible = face.tracked && now - face.seen < 400ms;
        face.visibility = std::clamp(face.visibility + (visible ? dt : -dt) * 6.0f, 0.0f, 1.0f);
        if (!visible && face.visibility <= 0)
            face.tracked = false;
    }

    float seconds(Clock::time_point now) const
    {
        // Shader noise loses precision with large inputs, so the clock wraps every ten minutes.
        return std::fmod(std::chrono::duration<float>(now - created).count(), 600.0f);
    }

    static vec4 shader_color(uint32_t color)
    {
        vec4 result;
        vec4_set(&result, (color & 0xff) / 255.0f, ((color >> 8) & 0xff) / 255.0f,
                 ((color >> 16) & 0xff) / 255.0f, 1.0f);
        return result;
    }

    bool render_possession(const Settings &current, Clock::time_point now)
    {
        if (!current.possession || current.mode == Mode::Mask || face.visibility < 0.01f)
            return false;
        if (!possessed)
            possessed = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
        if (!possessed)
            return false;
        gs_texrender_reset(possessed);
        if (!gs_texrender_begin(possessed, video_width, video_height))
            return false;

        gs_ortho(0, float(video_width), 0, float(video_height), -100, 100);
        gs_blend_state_push();
        gs_enable_blending(false);
        const vec2 size = {{float(video_width), float(video_height)}};
        const vec2 first = {{face.eyes[0].x, face.eyes[0].y}};
        const vec2 second = {{face.eyes[1].x, face.eyes[1].y}};
        gs_effect_set_vec2(gs_effect_get_param_by_name(effect, "image_size"), &size);
        gs_effect_set_vec2(gs_effect_get_param_by_name(effect, "eye_first"), &first);
        gs_effect_set_vec2(gs_effect_get_param_by_name(effect, "eye_second"), &second);
        gs_effect_set_float(gs_effect_get_param_by_name(effect, "face_amount"),
                            current.possession_strength * face.visibility);
        gs_effect_set_float(gs_effect_get_param_by_name(effect, "elapsed"), seconds(now));
        draw_image("Possession", video_width, video_height);
        gs_blend_state_pop();
        gs_texrender_end(possessed);
        return true;
    }

    void draw_smoke(const Settings &current, Clock::time_point now, bool occluded)
    {
        if (!current.smoke || !mask)
            return;
        bind_mask(current);
        const vec2 size = {{float(video_width), float(video_height)}};
        const vec4 color = shader_color(current.smoke_color);
        gs_effect_set_vec2(gs_effect_get_param_by_name(effect, "image_size"), &size);
        gs_effect_set_vec4(gs_effect_get_param_by_name(effect, "smoke_color"), &color);
        gs_effect_set_float(gs_effect_get_param_by_name(effect, "smoke_opacity"),
                            current.smoke_strength * (1.0f - dissolve_progress));
        gs_effect_set_bool(gs_effect_get_param_by_name(effect, "smoke_occluded"), occluded);
        gs_effect_set_float(gs_effect_get_param_by_name(effect, "elapsed"), seconds(now));
        draw_image("Smoke", video_width, video_height);
    }

    void draw_eye_glow(const Settings &current, Clock::time_point now)
    {
        if (!current.eye_glow || face.visibility < 0.01f)
            return;
        const Point first{face.eyes[0].x * video_width, face.eyes[0].y * video_height};
        const Point second{face.eyes[1].x * video_width, face.eyes[1].y * video_height};
        const float time = seconds(now);
        const float flicker = 0.86f + 0.09f * std::sin(time * 9.0f) + 0.05f * std::sin(time * 23.0f);
        const float strength = current.eye_strength * face.visibility * flicker * (1.0f - dissolve_progress);
        const uint32_t color = (current.eye_color & 0x00ffffff) |
            (uint32_t(std::clamp(strength, 0.0f, 1.0f) * 255) << 24);
        const float radius = std::hypot(second.x - first.x, second.y - first.y) * (0.5f + 0.5f * current.eye_strength);

        gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
        while (gs_effect_loop(effect, "Glow")) {
            gs_render_start(true);
            const auto vertex = [&](Point eye, float u, float v) {
                gs_color(color);
                gs_texcoord(u, v, 0);
                gs_vertex2f(eye.x + u * radius, eye.y + v * radius);
            };
            for (const auto eye : {first, second}) {
                vertex(eye, -1, -1);
                vertex(eye, 1, -1);
                vertex(eye, -1, 1);
                vertex(eye, 1, -1);
                vertex(eye, 1, 1);
                vertex(eye, -1, 1);
            }
            gs_render_stop(GS_TRIS);
        }
    }

    void draw_image(const char *technique, uint32_t width, uint32_t height)
    {
        auto *texture = image ? image : gs_texrender_get_texture(camera);
        gs_effect_set_texture(gs_effect_get_param_by_name(effect, "image"), texture);
        while (gs_effect_loop(effect, technique))
            gs_draw_sprite(texture, 0, width, height);
    }

    void draw_particles(bool rear, const Settings &current)
    {
        const auto matches = [rear](const Particle &p) { return (p.kind == Kind::Embers) == rear; };
        if (std::none_of(particles.begin(), particles.end(), matches))
            return;

        bind_mask(current);
        gs_effect_set_bool(gs_effect_get_param_by_name(effect, "mask_particles"), rear);
        // A dissolved person no longer hides the embers behind them.
        gs_effect_set_float(gs_effect_get_param_by_name(effect, "particle_occlusion"), 1.0f - dissolve_progress);
        gs_blend_function_separate(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA, GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
        while (gs_effect_loop(effect, "Particles")) {
            gs_render_start(true);
            const auto vertex = [&](float x, float y, uint32_t color) {
                gs_color(color);
                gs_texcoord(x / video_width, y / video_height, 0);
                gs_vertex2f(x, y);
            };
            for (const auto &p : particles) {
                if (!matches(p))
                    continue;
                const float visibility = (p.kind == Kind::Hands || p.kind == Kind::Outline)
                    ? 1.0f - dissolve_progress : 1.0f;
                const float fade = visibility * (1 - p.age / p.lifetime) * std::min(1.0f, p.age * 22);
                const uint32_t color = p.color | (uint32_t(fade * (rear ? 183 : 255)) << 24);
                const float x = p.position.x, y = p.position.y;
                const float tail_x = x - p.velocity.x * p.trail_seconds;
                const float tail_y = y - p.velocity.y * p.trail_seconds;
                const float length = std::max(0.01f, std::hypot(p.velocity.x, p.velocity.y));
                const float dx = -p.velocity.y * p.size / length;
                const float dy = p.velocity.x * p.size / length;
                vertex(x + dx, y + dy, color);
                vertex(x - dx, y - dy, color);
                vertex(tail_x, tail_y, color & 0x00ffffff);
            }
            gs_render_stop(GS_TRIS);
        }
    }

    void bind_mask(const Settings &current)
    {
        gs_effect_set_texture(gs_effect_get_param_by_name(effect, "person_mask"), mask);
        gs_effect_set_float(gs_effect_get_param_by_name(effect, "threshold"), current.threshold);
        gs_effect_set_float(gs_effect_get_param_by_name(effect, "cleanup_floor"), current.cleanup_floor);
        gs_effect_set_float(gs_effect_get_param_by_name(effect, "softness_power"), current.softness_power);
    }

    void update_dissolve(const Settings &current, Clock::time_point now, float dt)
    {
        DissolveAction action = DissolveAction::None;
        {
            std::lock_guard lock(settings_mutex);
            // A request waits up to a second for the first person mask.
            if (dissolve_action != DissolveAction::None && current.mode == Mode::Cutout &&
                tracking.has_mask() && now - dissolve_requested <= 1s)
                action = dissolve_action;
            if (action != DissolveAction::None || current.mode != Mode::Cutout || now - dissolve_requested > 1s)
                dissolve_action = DissolveAction::None;
        }
        if (current.mode != Mode::Cutout) {
            dissolve_progress = 0;
            dissolve_direction = 0;
            return;
        }
        if (action == DissolveAction::Rebuild) {
            dissolve_direction = dissolve_progress > 0 ? -1 : 0;
        } else if (action != DissolveAction::None) {
            dissolve_direction = 1;
            dissolve_returns = action == DissolveAction::Play;
            dissolve_held = {};
            clear_echoes();
        }

        if (dissolve_direction > 0) {
            dissolve_progress = std::min(1.0f, dissolve_progress + dt / 0.62f);
            if (dissolve_progress >= 1) {
                if (dissolve_held == Clock::time_point{})
                    dissolve_held = now;
                if (!dissolve_returns)
                    dissolve_direction = 0;
                else if (now - dissolve_held >= 340ms)
                    dissolve_direction = -1;
            }
        } else if (dissolve_direction < 0) {
            dissolve_progress = std::max(0.0f, dissolve_progress - dt / 0.73f);
            if (dissolve_progress <= 0)
                dissolve_direction = 0;
        }
    }

    void clear_echoes()
    {
        last_echo = {};
        echo_motion = 0;
        for (auto &echo : history)
            echo.captured = {};
    }

    void detect_echo_motion(const TrackingResult &next)
    {
        if (!next.has_mask() || tracking.mask.size() != next.mask.size() ||
            tracking.mask_width != next.mask_width || tracking.mask_height != next.mask_height)
            return;
        unsigned distance = 0, union_alpha = 0;
        for (int y = 0; y < next.mask_height; y += 6) {
            for (int x = 0; x < next.mask_width; x += 6) {
                const size_t i = size_t(y) * next.mask_width + x;
                distance += std::abs(int(next.mask[i]) - tracking.mask[i]);
                union_alpha += std::max(next.mask[i], tracking.mask[i]);
            }
        }
        if (!union_alpha)
            return;
        const float delta = std::max(0.025f,
            std::chrono::duration<float>(next.captured_at - tracking.captured_at).count());
        const float speed = float(distance) / float(union_alpha) / delta;
        echo_motion = std::max(echo_motion, std::clamp((speed - 0.45f) / 2.4f, 0.0f, 1.0f));
    }

    void bind_print(const Settings &current)
    {
        const float short_side = float(std::min(video_width, video_height));
        const vec2 size = {{float(video_width), float(video_height)}};
        gs_effect_set_bool(gs_effect_get_param_by_name(effect, "halftone"), current.halftone);
        gs_effect_set_vec2(gs_effect_get_param_by_name(effect, "image_size"), &size);
        gs_effect_set_float(gs_effect_get_param_by_name(effect, "halftone_spacing"),
                           std::max(2.0f, current.halftone_spacing * short_side / 540.0f));
    }

    void bind_cutout(const Settings &current, float progress)
    {
        bind_mask(current);
        bind_print(current);
        const bool clean = foreground && !tracking.foreground.empty();
        gs_effect_set_texture(gs_effect_get_param_by_name(effect, "person_foreground"), clean ? foreground : nullptr);
        gs_effect_set_bool(gs_effect_get_param_by_name(effect, "clean_edges"), clean);
        gs_effect_set_float(gs_effect_get_param_by_name(effect, "dissolve_progress"), progress);
    }

    void update_echoes(const Settings &current, Clock::time_point now)
    {
        if (!current.echoes || current.mode == Mode::Mask || dissolve_progress > 0 || dissolve_direction != 0) {
            clear_echoes();
            return;
        }
        if (!tracking.has_mask() || !mask || now - last_echo < 90ms)
            return;

        auto &echo = history[next_echo];
        if (!echo.texture)
            echo.texture = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
        if (!echo.texture)
            return;
        echo.captured = {};
        gs_texrender_reset(echo.texture);
        if (!gs_texrender_begin(echo.texture, analysis_width, analysis_height))
            return;

        gs_ortho(0, float(analysis_width), 0, float(analysis_height), -100, 100);
        gs_blend_state_push();
        gs_enable_blending(false);
        bind_cutout(current, 0);
        draw_image("Cutout", analysis_width, analysis_height);
        gs_blend_state_pop();
        gs_texrender_end(echo.texture);
        echo.captured = last_echo = now;
        next_echo = (next_echo + 1) % history.size();
    }

    void draw_echoes(const Settings &current, Clock::time_point now)
    {
        if (!current.echoes || echo_motion < 0.02f || !mask)
            return;
        for (size_t i = 0; i < history.size(); ++i) {
            const auto &echo = history[(next_echo + i) % history.size()];
            const auto age = now - echo.captured;
            if (age < 80ms || age >= 500ms)
                continue;
            const float weight = std::chrono::duration<float>(500ms - age).count() / 0.42f;
            auto *texture = gs_texrender_get_texture(echo.texture);
            bind_mask(current);
            gs_effect_set_bool(gs_effect_get_param_by_name(effect, "echo_occluded"), current.mode == Mode::Camera);
            gs_effect_set_float(gs_effect_get_param_by_name(effect, "echo_opacity"),
                                current.echo_strength * echo_motion * weight);
            gs_effect_set_texture(gs_effect_get_param_by_name(effect, "image"), texture);
            while (gs_effect_loop(effect, "Echo"))
                gs_draw_sprite(texture, 0, video_width, video_height);
        }
    }

    void draw(const Settings &current, Clock::time_point now, bool analyze)
    {
        const bool masked = analyze && tracking.has_mask() && mask;
        // The face warp replaces the camera picture for every pass drawn to the output.
        image = analyze && possession_ready ? gs_texrender_get_texture(possessed) : nullptr;
        gs_blend_state_push();
        gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
        if (masked && current.mode == Mode::Mask) {
            bind_mask(current);
            draw_image("Mask", video_width, video_height);
        } else if (masked && current.mode == Mode::Cutout) {
            draw_echoes(current, now);
            draw_smoke(current, now, false);
            bind_cutout(current, dissolve_progress);
            draw_image("Cutout", video_width, video_height);
        } else {
            if (current.halftone && current.mode != Mode::Mask)
                bind_print(current);
            draw_image(current.halftone && current.mode != Mode::Mask ? "Halftone" : "Draw",
                       video_width, video_height);
            if (masked && current.mode == Mode::Camera) {
                draw_echoes(current, now);
                draw_smoke(current, now, true);
            }
        }
        if (analyze && current.mode != Mode::Mask) {
            if (masked)
                draw_particles(true, current);
            draw_particles(false, current);
            draw_eye_glow(current, now);
        }
        gs_blend_state_pop();
        image = nullptr;
    }
};

const char *filter_name(void *) { return "Camera Particles (CUDA)"; }

void *create_filter(obs_data_t *data, obs_source_t *source)
{
    using ObsString = std::unique_ptr<char, decltype(&bfree)>;
    const ObsString effect(obs_module_file("camera-particles-controls.effect"), bfree);
    const ObsString model_dir(obs_module_file("models"), bfree);
    try {
        if (!effect || !model_dir)
            throw std::runtime_error("Missing plugin data folder");
        auto filter = std::make_unique<Filter>(source, effect.get(), model_dir.get());
        filter->update(data);
        return filter.release();
    } catch (const std::exception &error) {
        blog(LOG_ERROR, "[camera-particles-cuda] %s", error.what());
        return nullptr;
    }
}

void defaults(obs_data_t *data)
{
    obs_data_set_default_int(data, "mode", 0);
    obs_data_set_default_double(data, "threshold", 0.5);
    obs_data_set_default_int(data, "mask_cleanup", 0);
    obs_data_set_default_int(data, "edge_softness", 0);
    obs_data_set_default_double(data, "intensity", 1.0);
    obs_data_set_default_int(data, "tracking_fps", 18);
    obs_data_set_default_bool(data, "hands", true);
    obs_data_set_default_bool(data, "outline", true);
    obs_data_set_default_bool(data, "embers", true);
    obs_data_set_default_bool(data, "echoes", false);
    obs_data_set_default_double(data, "echo_strength", 0.65);
    obs_data_set_default_bool(data, "halftone", false);
    obs_data_set_default_int(data, "halftone_spacing", 8);
    obs_data_set_default_bool(data, "smoke", false);
    obs_data_set_default_double(data, "smoke_strength", 0.6);
    obs_data_set_default_int(data, "smoke_color", 0xffc4c2c9);
    obs_data_set_default_bool(data, "eye_glow", false);
    obs_data_set_default_double(data, "eye_strength", 0.8);
    obs_data_set_default_int(data, "eye_color", 0xff1c2cff);
    obs_data_set_default_bool(data, "possession", false);
    obs_data_set_default_double(data, "possession_strength", 0.7);
}

obs_properties_t *properties(void *data)
{
    auto *props = obs_properties_create();
    auto *mode = obs_properties_add_list(props, "mode", "Output mode", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(mode, "Camera and effects", 0);
    obs_property_list_add_int(mode, "Person cutout and effects", 1);
    obs_property_list_add_int(mode, "Grayscale person mask", 2);
    obs_properties_add_bool(props, "hands", "Hand sparks");
    obs_properties_add_bool(props, "outline", "Silhouette sparks");
    obs_properties_add_bool(props, "embers", "Embers behind you");
    obs_properties_add_float_slider(props, "intensity", "Particle intensity", 0.25, 2.0, 0.05);
    obs_properties_add_float_slider(props, "threshold", "Mask threshold", 0.22, 0.78, 0.01);
    auto *cleanup = obs_properties_add_int_slider(props, "mask_cleanup", "Mask cleanup", 0, 40, 1);
    obs_property_set_long_description(cleanup, "Raise to remove faint background pixels. Start at 0 to retain the original matte.");
    auto *softness = obs_properties_add_int_slider(props, "edge_softness", "Edge softness", -100, 100, 1);
    obs_property_set_long_description(softness, "Raise for gentler transitions or lower for sharper edges. At 0 the matte is unchanged by this control.");
    obs_properties_add_int_slider(props, "tracking_fps", "Max tracking updates per second", 5, 30, 1);

    auto *visual = obs_properties_create();
    obs_properties_add_bool(visual, "echoes", "Motion echoes");
    obs_properties_add_float_slider(visual, "echo_strength", "Echo strength", 0.1, 1.0, 0.05);
    obs_properties_add_bool(visual, "halftone", "Halftone");
    obs_properties_add_int_slider(visual, "halftone_spacing", "Halftone dot spacing", 3, 24, 1);
    auto *dissolve = obs_properties_add_button2(visual, "play_dissolve", "Play dissolve and rebuild",
        [](obs_properties_t *, obs_property_t *, void *context) {
            if (context)
                static_cast<Filter *>(context)->request_dissolve(DissolveAction::Play);
            return false;
        }, data);
    obs_property_set_long_description(dissolve, "Use Person cutout and effects mode to dissolve and reveal the scene underneath.");
    auto *hold = obs_properties_add_button2(visual, "dissolve_hold", "Dissolve",
        [](obs_properties_t *, obs_property_t *, void *context) {
            if (context)
                static_cast<Filter *>(context)->request_dissolve(DissolveAction::Dissolve);
            return false;
        }, data);
    obs_property_set_long_description(hold, "Dissolves the cutout and keeps it hidden until you rebuild it.");
    obs_properties_add_button2(visual, "rebuild", "Rebuild",
        [](obs_properties_t *, obs_property_t *, void *context) {
            if (context)
                static_cast<Filter *>(context)->request_dissolve(DissolveAction::Rebuild);
            return false;
        }, data);
    obs_properties_add_bool(visual, "smoke", "Smoke aura");
    obs_properties_add_float_slider(visual, "smoke_strength", "Smoke strength", 0.1, 1.0, 0.05);
    obs_properties_add_color(visual, "smoke_color", "Smoke color");
    obs_properties_add_group(props, "visual_effects", "Visual effects", OBS_GROUP_NORMAL, visual);

    auto *face = obs_properties_create();
    obs_properties_add_bool(face, "eye_glow", "Glowing eyes");
    obs_properties_add_float_slider(face, "eye_strength", "Eye glow strength", 0.1, 1.0, 0.05);
    obs_properties_add_color(face, "eye_color", "Eye glow color");
    auto *possession = obs_properties_add_bool(face, "possession", "Possession");
    obs_property_set_long_description(possession, "Drains, darkens and tears the picture around the tracked face.");
    obs_properties_add_float_slider(face, "possession_strength", "Possession strength", 0.1, 1.0, 0.05);
    obs_properties_add_group(props, "face_effects", "Face effects", OBS_GROUP_NORMAL, face);
    return props;
}
}

const char *obs_module_name(void)
{
    return "Camera Particles (CUDA)";
}

const char *obs_module_description(void)
{
    return "Camera-reactive particles and person matting (" CAMERA_PARTICLES_VERSION ")";
}

bool obs_module_load(void)
{
    const auto *binary = obs_get_module_binary_path(obs_current_module());
    if (!binary)
        return false;
    std::error_code error;
    const auto module_path = std::filesystem::canonical(std::filesystem::u8path(binary), error);
    if (error)
        return false;
    runtime_dir = (module_path.parent_path() / "runtime").u8string();
    obs_source_info info{};
    info.id = "camera_particles_cuda";
    info.type = OBS_SOURCE_TYPE_FILTER;
    info.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW;
    info.get_name = filter_name;
    info.create = create_filter;
    info.destroy = [](void *data) { delete static_cast<Filter *>(data); };
    info.update = [](void *data, obs_data_t *settings) { static_cast<Filter *>(data)->update(settings); };
    info.get_defaults = defaults;
    info.get_properties = properties;
    info.filter_add = [](void *data, obs_source_t *parent) { static_cast<Filter *>(data)->register_hotkey(parent); };
    info.filter_remove = [](void *data, obs_source_t *) { static_cast<Filter *>(data)->unregister_hotkey(); };
    info.video_render = [](void *data, gs_effect_t *) { static_cast<Filter *>(data)->render(); };
    obs_register_source(&info);
    register_spectrum_source();
    return true;
}
