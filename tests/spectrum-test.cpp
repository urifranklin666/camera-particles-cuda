#include "spectrum-analysis.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using namespace camera_particles;

int main()
{
    constexpr float rate = 48000.0f;
    constexpr float pi = 3.14159265358979f;
    std::vector<float> tone(SpectrumAnalyzer::window_size), silence(SpectrumAnalyzer::window_size, 0.0f);
    for (size_t i = 0; i < tone.size(); ++i)
        tone[i] = 0.5f * std::sin(2.0f * pi * 1000.0f * float(i) / rate);

    // A pure tone lights the band that contains it and leaves distant bands dark.
    SpectrumAnalyzer analyzer(64, rate);
    analyzer.analyze(tone.data(), 1.0f / 60, 0.0f, 1.6f);
    const auto &levels = analyzer.levels();
    const size_t loudest = size_t(std::max_element(levels.begin(), levels.end()) - levels.begin());
    const float ratio = analyzer.center_frequency(loudest) / 1000.0f;
    if (ratio < 0.9f || ratio > 1.1f || levels[loudest] < 0.9f || levels[4] > 0.05f || levels[60] > 0.05f) {
        std::cerr << "A 1 kHz tone did not isolate its band\n";
        return 1;
    }

    // Bands fall at the requested rate and the peak marker lags behind them.
    const float before = levels[loudest];
    analyzer.analyze(silence.data(), 0.25f, 0.0f, 1.6f);
    if (std::abs(levels[loudest] - (before - 0.4f)) > 0.01f || analyzer.peaks()[loudest] <= levels[loudest]) {
        std::cerr << "Band fall or peak hold is wrong\n";
        return 1;
    }
    analyzer.analyze(silence.data(), 5.0f, 0.0f, 1.6f);
    if (*std::max_element(levels.begin(), levels.end()) != 0.0f) {
        std::cerr << "Silence did not clear the bands\n";
        return 1;
    }

    // Sub-bin bass bands interpolate, so a 50 Hz tone peaks in the band nearest 50 Hz.
    for (size_t i = 0; i < tone.size(); ++i)
        tone[i] = 0.5f * std::sin(2.0f * pi * 50.0f * float(i) / rate);
    SpectrumAnalyzer bass(64, rate);
    bass.analyze(tone.data(), 1.0f / 60, 0.0f, 1.6f);
    const auto &low = bass.levels();
    const size_t deepest = size_t(std::max_element(low.begin(), low.end()) - low.begin());
    if (std::abs(bass.center_frequency(deepest) - 50.0f) > 8.0f) {
        std::cerr << "A 50 Hz tone landed in the " << bass.center_frequency(deepest) << " Hz band\n";
        return 1;
    }
    return 0;
}
