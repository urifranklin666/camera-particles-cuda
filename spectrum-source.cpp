#include "spectrum-source.hpp"
#include "spectrum-analysis.hpp"

#include <obs-module.h>
#include <graphics/srgb.h>
#include <media-io/audio-io.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace camera_particles {
namespace {
enum class Style { Bars, Mirrored, Ring };

struct Spark {
    float x, y;
    float velocity_x, velocity_y;
    float age, lifetime;
    float size;
};

struct Color {
    float r, g, b;
};

Color unpack(uint32_t color)
{
    return {(color & 0xff) / 255.0f, ((color >> 8) & 0xff) / 255.0f, ((color >> 16) & 0xff) / 255.0f};
}

Color mix(Color a, Color b, float amount)
{
    return {a.r + (b.r - a.r) * amount, a.g + (b.g - a.g) * amount, a.b + (b.b - a.b) * amount};
}

class Spectrum {
public:
    explicit Spectrum(obs_data_t *settings) { update(settings); }

    ~Spectrum() { detach(); }

    void update(obs_data_t *settings)
    {
        width = uint32_t(std::clamp(obs_data_get_int(settings, "width"), 64LL, 7680LL));
        height = uint32_t(std::clamp(obs_data_get_int(settings, "height"), 64LL, 4320LL));
        style = static_cast<Style>(std::clamp(obs_data_get_int(settings, "style"), 0LL, 2LL));
        low = unpack(uint32_t(obs_data_get_int(settings, "color_low")));
        high = unpack(uint32_t(obs_data_get_int(settings, "color_high")));
        gain_db = float(std::clamp(obs_data_get_double(settings, "gain"), -20.0, 30.0));
        fall = float(std::clamp(obs_data_get_double(settings, "fall"), 0.3, 5.0));
        show_peaks = obs_data_get_bool(settings, "peaks");
        show_sparks = obs_data_get_bool(settings, "sparks");

        const auto bands = size_t(std::clamp(obs_data_get_int(settings, "bands"), 8LL, 128LL));
        const float rate = float(audio_output_get_sample_rate(obs_get_audio()));
        if (!analyzer || bands != analyzer->levels().size() || rate != sample_rate) {
            sample_rate = rate;
            analyzer = std::make_unique<SpectrumAnalyzer>(bands, rate > 0 ? rate : 48000.0f);
            previous.assign(bands, 0.0f);
        }

        const std::string name = obs_data_get_string(settings, "audio_source");
        if (name != audio_name) {
            detach();
            audio_name = name;
            retry = 0;
        }
    }

    void tick(float seconds)
    {
        attach(seconds);

        std::array<float, SpectrumAnalyzer::window_size> window;
        {
            std::lock_guard lock(audio_mutex);
            // The ring holds the newest sample just before the write position.
            for (size_t i = 0; i < window.size(); ++i)
                window[i] = ring[(write + i) % ring.size()];
        }
        analyzer->analyze(window.data(), seconds, gain_db, fall);

        const auto &levels = analyzer->levels();
        if (show_sparks && style != Style::Ring) {
            for (size_t band = 0; band < levels.size(); ++band) {
                // A band that jumps on a beat throws sparks off its tip.
                if (levels[band] > 0.45f && levels[band] - previous[band] > 0.16f && sparks.size() < 400) {
                    const float bar = float(width) / float(levels.size());
                    const float reach = style == Style::Mirrored ? 0.5f : 1.0f;
                    const float base = style == Style::Mirrored ? height * 0.5f : float(height);
                    sparks.push_back({(band + uniform(0.2f, 0.8f)) * bar, base - levels[band] * height * reach,
                                      uniform(-0.05f, 0.05f) * width, -uniform(0.15f, 0.45f) * height,
                                      0, uniform(0.35f, 0.9f), std::max(1.5f, bar * 0.14f)});
                }
            }
        }
        previous = levels;
        sparks.erase(std::remove_if(sparks.begin(), sparks.end(), [&](Spark &spark) {
            spark.age += seconds;
            spark.x += spark.velocity_x * seconds;
            spark.y += spark.velocity_y * seconds;
            spark.velocity_y += 0.55f * height * seconds;
            return !show_sparks || spark.age >= spark.lifetime;
        }), sparks.end());
    }

    void render()
    {
        auto *effect = obs_get_base_effect(OBS_EFFECT_SOLID);
        linear = gs_get_linear_srgb();
        gs_blend_state_push();
        gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
        while (gs_effect_loop(effect, "SolidColored")) {
            gs_render_start(true);
            if (style == Style::Ring)
                draw_ring();
            else
                draw_bars();
            for (const auto &spark : sparks) {
                const float fade = 1.0f - spark.age / spark.lifetime;
                const float half = spark.size * (0.6f + 0.4f * fade);
                quad({spark.x - half, spark.y - half}, {spark.x + half, spark.y - half},
                     {spark.x + half, spark.y + half}, {spark.x - half, spark.y + half},
                     vertex_color(mix(high, {1, 1, 1}, 0.5f), fade), vertex_color(high, fade));
            }
            gs_render_stop(GS_TRIS);
        }
        gs_blend_state_pop();
    }

    uint32_t width = 1280;
    uint32_t height = 360;

private:
    struct Corner {
        float x, y;
    };

    float uniform(float min, float max) { return std::uniform_real_distribution<float>(min, max)(random); }

    // Packs a premultiplied vertex color in the space OBS is rendering in.
    uint32_t vertex_color(Color color, float alpha) const
    {
        const auto channel = [&](float value) {
            if (linear)
                value = gs_srgb_nonlinear_to_linear(value);
            return uint32_t(std::clamp(value * alpha, 0.0f, 1.0f) * 255.0f + 0.5f);
        };
        return channel(color.r) | (channel(color.g) << 8) | (channel(color.b) << 16) |
            (uint32_t(std::clamp(alpha, 0.0f, 1.0f) * 255.0f + 0.5f) << 24);
    }

    // Corners run from the bar's tip pair to its base pair.
    void quad(Corner tip_a, Corner tip_b, Corner base_b, Corner base_a, uint32_t tip, uint32_t base)
    {
        const auto vertex = [](Corner corner, uint32_t color) {
            gs_color(color);
            gs_vertex2f(corner.x, corner.y);
        };
        vertex(tip_a, tip);
        vertex(tip_b, tip);
        vertex(base_a, base);
        vertex(tip_b, tip);
        vertex(base_b, base);
        vertex(base_a, base);
    }

    void draw_bars()
    {
        const auto &levels = analyzer->levels();
        const auto &peaks = analyzer->peaks();
        const float bar = float(width) / float(levels.size());
        const float gap = bar * 0.18f;
        const bool mirrored = style == Style::Mirrored;
        const float base = mirrored ? height * 0.5f : float(height);
        const float reach = mirrored ? height * 0.5f : float(height);
        const uint32_t base_color = vertex_color(low, 1);
        for (size_t band = 0; band < levels.size(); ++band) {
            const float left = band * bar + gap * 0.5f, right = (band + 1) * bar - gap * 0.5f;
            const float length = std::max(1.0f, levels[band] * reach);
            const uint32_t tip_color = vertex_color(mix(low, high, levels[band]), 1);
            quad({left, base - length}, {right, base - length}, {right, base}, {left, base}, tip_color, base_color);
            if (mirrored)
                quad({left, base + length}, {right, base + length}, {right, base}, {left, base}, tip_color, base_color);
            if (show_peaks && peaks[band] > 0.01f) {
                const float cap = std::max(2.0f, height * 0.006f);
                const float top = base - peaks[band] * reach - cap * 1.5f;
                const uint32_t cap_color = vertex_color(high, 0.9f);
                quad({left, top}, {right, top}, {right, top + cap}, {left, top + cap}, cap_color, cap_color);
                if (mirrored) {
                    const float bottom = base + peaks[band] * reach + cap * 0.5f;
                    quad({left, bottom}, {right, bottom}, {right, bottom + cap}, {left, bottom + cap},
                         cap_color, cap_color);
                }
            }
        }
    }

    void draw_ring()
    {
        const auto &levels = analyzer->levels();
        const float center_x = width * 0.5f, center_y = height * 0.5f;
        const float outer = std::min(width, height) * 0.5f;
        const float inner = outer * 0.42f;
        const float slot = 3.14159265f / float(levels.size());
        const uint32_t base_color = vertex_color(low, 1);
        // Bass sits at the bottom and each side mirrors the other.
        for (size_t band = 0; band < levels.size(); ++band) {
            for (const float side : {1.0f, -1.0f}) {
                const float angle = side * (band + 0.5f) * slot;
                const float half = slot * 0.36f;
                const float tip = inner + std::max(1.0f, levels[band] * (outer - inner) * 0.98f);
                const auto corner = [&](float direction, float radius) {
                    return Corner{center_x + std::sin(direction) * radius, center_y + std::cos(direction) * radius};
                };
                quad(corner(angle - half, tip), corner(angle + half, tip), corner(angle + half, inner),
                     corner(angle - half, inner), vertex_color(mix(low, high, levels[band]), 1), base_color);
            }
        }
    }

    static void capture(void *data, obs_source_t *, const struct audio_data *audio, bool muted)
    {
        auto *self = static_cast<Spectrum *>(data);
        const size_t channels = std::min<size_t>(audio_output_get_channels(obs_get_audio()), MAX_AV_PLANES);
        std::lock_guard lock(self->audio_mutex);
        for (uint32_t frame = 0; frame < audio->frames; ++frame) {
            float sum = 0;
            size_t used = 0;
            for (size_t channel = 0; channel < channels; ++channel) {
                if (const auto *plane = reinterpret_cast<const float *>(audio->data[channel])) {
                    sum += plane[frame];
                    ++used;
                }
            }
            self->ring[self->write] = muted || !used ? 0.0f : sum / float(used);
            self->write = (self->write + 1) % self->ring.size();
        }
    }

    void attach(float seconds)
    {
        if (audio && obs_weak_source_expired(audio)) {
            obs_weak_source_release(audio);
            audio = nullptr;
            silence();
        }
        // The chosen source can load after this one, so keep looking for it by name.
        if (audio || audio_name.empty() || (retry -= seconds) > 0)
            return;
        retry = 1;
        if (auto *source = obs_get_source_by_name(audio_name.c_str())) {
            obs_source_add_audio_capture_callback(source, capture, this);
            audio = obs_source_get_weak_source(source);
            obs_source_release(source);
        }
    }

    void detach()
    {
        if (!audio)
            return;
        if (auto *source = obs_weak_source_get_source(audio)) {
            obs_source_remove_audio_capture_callback(source, capture, this);
            obs_source_release(source);
        }
        obs_weak_source_release(audio);
        audio = nullptr;
        silence();
    }

    void silence()
    {
        std::lock_guard lock(audio_mutex);
        ring.fill(0.0f);
    }

    Style style = Style::Bars;
    Color low{}, high{};
    float gain_db = 0;
    float fall = 1.6f;
    bool show_peaks = true;
    bool show_sparks = true;
    bool linear = false;

    std::unique_ptr<SpectrumAnalyzer> analyzer;
    float sample_rate = 0;
    std::vector<float> previous;
    std::vector<Spark> sparks;
    std::mt19937 random{std::random_device{}()};

    std::string audio_name;
    obs_weak_source_t *audio = nullptr;
    float retry = 0;
    std::mutex audio_mutex;
    std::array<float, SpectrumAnalyzer::window_size> ring{};
    size_t write = 0;
};

void defaults(obs_data_t *settings)
{
    obs_data_set_default_int(settings, "width", 1280);
    obs_data_set_default_int(settings, "height", 360);
    obs_data_set_default_int(settings, "style", 0);
    obs_data_set_default_int(settings, "bands", 64);
    obs_data_set_default_int(settings, "color_low", 0xff2a1ae0);
    obs_data_set_default_int(settings, "color_high", 0xff38c8ff);
    obs_data_set_default_double(settings, "gain", 0.0);
    obs_data_set_default_double(settings, "fall", 1.6);
    obs_data_set_default_bool(settings, "peaks", true);
    obs_data_set_default_bool(settings, "sparks", true);
}

obs_properties_t *properties(void *)
{
    auto *props = obs_properties_create();
    auto *audio = obs_properties_add_list(props, "audio_source", "Audio source", OBS_COMBO_TYPE_LIST,
                                          OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(audio, "None", "");
    obs_enum_sources([](void *list, obs_source_t *source) {
        if (obs_source_get_output_flags(source) & OBS_SOURCE_AUDIO) {
            const char *name = obs_source_get_name(source);
            obs_property_list_add_string(static_cast<obs_property_t *>(list), name, name);
        }
        return true;
    }, audio);

    auto *style = obs_properties_add_list(props, "style", "Style", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(style, "Bars", 0);
    obs_property_list_add_int(style, "Mirrored bars", 1);
    obs_property_list_add_int(style, "Ring", 2);
    obs_properties_add_int(props, "width", "Width", 64, 7680, 1);
    obs_properties_add_int(props, "height", "Height", 64, 4320, 1);
    obs_properties_add_int_slider(props, "bands", "Bands", 8, 128, 1);
    obs_properties_add_color(props, "color_low", "Quiet color");
    obs_properties_add_color(props, "color_high", "Loud color");
    auto *gain = obs_properties_add_float_slider(props, "gain", "Sensitivity", -20.0, 30.0, 0.5);
    obs_property_float_set_suffix(gain, " dB");
    obs_properties_add_float_slider(props, "fall", "Fall speed", 0.3, 5.0, 0.1);
    obs_properties_add_bool(props, "peaks", "Peak markers");
    auto *sparks = obs_properties_add_bool(props, "sparks", "Sparks on beats");
    obs_property_set_long_description(sparks, "Bars throw sparks when a band jumps. Applies to both bar styles.");
    return props;
}
}

void register_spectrum_source()
{
    obs_source_info info{};
    info.id = "camera_particles_spectrum";
    info.type = OBS_SOURCE_TYPE_INPUT;
    info.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW;
    info.icon_type = OBS_ICON_TYPE_AUDIO_OUTPUT;
    info.get_name = [](void *) { return "Spectrum Visualizer"; };
    info.create = [](obs_data_t *settings, obs_source_t *) -> void * { return new Spectrum(settings); };
    info.destroy = [](void *data) { delete static_cast<Spectrum *>(data); };
    info.update = [](void *data, obs_data_t *settings) { static_cast<Spectrum *>(data)->update(settings); };
    info.get_defaults = defaults;
    info.get_properties = properties;
    info.get_width = [](void *data) { return static_cast<Spectrum *>(data)->width; };
    info.get_height = [](void *data) { return static_cast<Spectrum *>(data)->height; };
    info.video_tick = [](void *data, float seconds) { static_cast<Spectrum *>(data)->tick(seconds); };
    info.video_render = [](void *data, gs_effect_t *) { static_cast<Spectrum *>(data)->render(); };
    obs_register_source(&info);
}
}
