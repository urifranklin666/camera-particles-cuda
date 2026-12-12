#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace camera_particles {

// Turns a window of mono audio into smoothed, logarithmically spaced band levels from 0 to 1.
class SpectrumAnalyzer {
public:
    static constexpr size_t window_size = 4096;

    SpectrumAnalyzer(size_t bands, float sample_rate);

    // samples holds window_size values, oldest first. seconds is the time since the previous call.
    void analyze(const float *samples, float seconds, float gain_db, float fall_per_second);

    const std::vector<float> &levels() const { return level; }
    const std::vector<float> &peaks() const { return peak; }
    float center_frequency(size_t band) const { return center[band]; }

private:
    float sample_rate;
    std::vector<float> hann;
    std::vector<float> center;
    std::vector<float> lower;
    std::vector<float> upper;
    std::vector<float> level;
    std::vector<float> peak;
    std::vector<std::complex<float>> bins;
};

// In-place radix-2 transform. The size must be a power of two.
void fft(std::vector<std::complex<float>> &data);
}
