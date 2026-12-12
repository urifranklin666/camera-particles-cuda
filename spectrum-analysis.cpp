#include "spectrum-analysis.hpp"

#include <algorithm>
#include <cmath>

namespace camera_particles {
namespace {
constexpr float pi = 3.14159265358979f;
constexpr float lowest_hz = 40.0f;
constexpr float highest_hz = 16000.0f;
}

void fft(std::vector<std::complex<float>> &data)
{
    const size_t size = data.size();
    for (size_t i = 1, j = 0; i < size; ++i) {
        size_t bit = size >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(data[i], data[j]);
    }
    for (size_t length = 2; length <= size; length <<= 1) {
        const float angle = -2.0f * pi / float(length);
        const std::complex<float> step(std::cos(angle), std::sin(angle));
        for (size_t start = 0; start < size; start += length) {
            std::complex<float> rotation(1.0f, 0.0f);
            for (size_t i = 0; i < length / 2; ++i) {
                const auto even = data[start + i];
                const auto odd = data[start + i + length / 2] * rotation;
                data[start + i] = even + odd;
                data[start + i + length / 2] = even - odd;
                rotation *= step;
            }
        }
    }
}

SpectrumAnalyzer::SpectrumAnalyzer(size_t bands, float sample_rate)
    : sample_rate(sample_rate), hann(window_size), center(bands), lower(bands), upper(bands),
      level(bands, 0.0f), peak(bands, 0.0f), bins(window_size)
{
    for (size_t i = 0; i < window_size; ++i)
        hann[i] = 0.5f - 0.5f * std::cos(2.0f * pi * float(i) / float(window_size - 1));
    const float top = std::min(highest_hz, sample_rate * 0.45f);
    const float ratio = std::pow(top / lowest_hz, 1.0f / float(bands));
    for (size_t band = 0; band < bands; ++band) {
        lower[band] = lowest_hz * std::pow(ratio, float(band));
        upper[band] = lower[band] * ratio;
        center[band] = std::sqrt(lower[band] * upper[band]);
    }
}

void SpectrumAnalyzer::analyze(const float *samples, float seconds, float gain_db, float fall_per_second)
{
    for (size_t i = 0; i < window_size; ++i)
        bins[i] = samples[i] * hann[i];
    fft(bins);

    const float bin_hz = sample_rate / float(window_size);
    const size_t last_bin = window_size / 2 - 1;
    // A full-scale sine reaches this magnitude through the Hann window.
    const float full_scale = float(window_size) / 4.0f;
    for (size_t band = 0; band < level.size(); ++band) {
        const size_t first = size_t(std::ceil(lower[band] / bin_hz));
        const size_t last = std::min(last_bin, size_t(std::floor(upper[band] / bin_hz)));
        float magnitude = 0;
        if (first <= last) {
            for (size_t bin = first; bin <= last; ++bin)
                magnitude = std::max(magnitude, std::abs(bins[bin]));
        } else {
            // Low bands are narrower than one bin. Interpolate so neighbors do not repeat a value.
            const float position = std::min(center[band] / bin_hz, float(last_bin));
            const size_t bin = std::min(size_t(position), last_bin - 1);
            const float blend = position - float(bin);
            magnitude = std::abs(bins[bin]) * (1.0f - blend) + std::abs(bins[bin + 1]) * blend;
        }
        // Music carries less energy per band toward the treble. Tilt the display to balance it.
        const float decibels = 20.0f * std::log10(std::max(magnitude / full_scale, 1e-7f)) + gain_db +
            3.0f * std::log2(center[band] / 1000.0f);
        const float target = std::clamp((decibels + 62.0f) / 50.0f, 0.0f, 1.0f);
        level[band] = std::max(target, level[band] - fall_per_second * seconds);
        peak[band] = std::max(level[band], peak[band] - 0.35f * seconds);
    }
}
}
