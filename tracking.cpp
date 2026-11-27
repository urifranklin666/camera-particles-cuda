#include "tracking.hpp"

#include <onnxruntime_cxx_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <stdexcept>

namespace camera_particles {
namespace {
constexpr int palm_size = 192;
constexpr int hand_size = 224;
constexpr int palm_anchors = 2016;

void load_cuda_libraries(const std::filesystem::path &runtime_dir)
{
    static std::once_flag loaded;
    std::call_once(loaded, [&] {
        const auto directory = runtime_dir / "nvidia";
        const char *libraries[] = {
            "cuda_nvrtc/lib/libnvrtc.so.12",
            "cuda_runtime/lib/libcudart.so.12",
            "nvjitlink/lib/libnvJitLink.so.12",
            "cublas/lib/libcublasLt.so.12",
            "cublas/lib/libcublas.so.12",
            "curand/lib/libcurand.so.10",
            "cufft/lib/libcufft.so.11",
            "cudnn/lib/libcudnn.so.9",
        };
        for (const auto *library : libraries) {
            const auto path = directory / library;
            if (!dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE))
                throw std::runtime_error(std::string("CUDA library: ") + dlerror());
        }
    });
}

Ort::SessionOptions cuda_options(const std::filesystem::path &runtime_dir)
{
    load_cuda_libraries(runtime_dir);
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.AddConfigEntry("session.record_ep_graph_assignment_info", "1");
    OrtCUDAProviderOptions cuda;
    cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
    cuda.gpu_mem_limit = 384 * 1024 * 1024;
    options.AppendExecutionProvider_CUDA(cuda);
    return options;
}

void require_cuda(const Ort::Session &session, const char *name)
{
    const auto assignments = session.GetEpGraphAssignmentInfo();
    if (std::none_of(assignments.begin(), assignments.end(), [](const auto &group) {
            return group.GetEpName() == "CUDAExecutionProvider";
        })) {
        throw std::runtime_error(std::string(name) + " did not assign any nodes to CUDA");
    }
}

std::array<float, 3> sample(const Frame &frame, float x, float y, bool pad)
{
    if (pad && (x < 0 || y < 0 || x >= frame.width || y >= frame.height))
        return {};

    x = std::clamp(x - 0.5f, 0.0f, float(frame.width - 1));
    y = std::clamp(y - 0.5f, 0.0f, float(frame.height - 1));
    const int left = int(x), top = int(y);
    const int right = std::min(left + 1, frame.width - 1);
    const int bottom = std::min(top + 1, frame.height - 1);
    const float dx = x - left, dy = y - top;
    const auto pixel = [&](int col, int row) {
        return frame.rgba.data() + (row * frame.width + col) * 4;
    };
    const auto *tl = pixel(left, top), *tr = pixel(right, top);
    const auto *bl = pixel(left, bottom), *br = pixel(right, bottom);
    std::array<float, 3> rgb;
    for (int c = 0; c < 3; ++c)
        rgb[c] = ((tl[c] * (1 - dx) + tr[c] * dx) * (1 - dy) +
                  (bl[c] * (1 - dx) + br[c] * dx) * dy) / 255.0f;
    return rgb;
}

template<size_t InputRank, size_t OutputCount>
std::vector<Ort::Value> infer(Ort::Session &session, const char *input_name,
                              const std::array<int64_t, InputRank> &shape, std::vector<float> &input,
                              const std::array<const char *, OutputCount> &output_names)
{
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape.data(), shape.size());
    return session.Run(Ort::RunOptions{nullptr}, &input_name, &tensor, 1, output_names.data(), output_names.size());
}

struct Palm {
    Point center;
    Point size;
    std::array<Point, 7> keypoints;
    float score;
};

float overlap(const Palm &a, const Palm &b)
{
    const float left = std::max(a.center.x - a.size.x / 2, b.center.x - b.size.x / 2);
    const float right = std::min(a.center.x + a.size.x / 2, b.center.x + b.size.x / 2);
    const float top = std::max(a.center.y - a.size.y / 2, b.center.y - b.size.y / 2);
    const float bottom = std::min(a.center.y + a.size.y / 2, b.center.y + b.size.y / 2);
    const float intersection = std::max(0.0f, right - left) * std::max(0.0f, bottom - top);
    return intersection / (a.size.x * a.size.y + b.size.x * b.size.y - intersection);
}

Point anchor(int index)
{
    const int fine_count = 24 * 24 * 2;
    const int grid = index < fine_count ? 24 : 12;
    const int cell = index < fine_count ? index / 2 : (index - fine_count) / 6;
    return {(cell % grid + 0.5f) * palm_size / grid, (cell / grid + 0.5f) * palm_size / grid};
}

std::vector<Palm> decode_palms(const float *boxes, const float *confidence, float scale, Point padding)
{
    std::vector<Palm> candidates;
    for (int i = 0; i < palm_anchors; ++i) {
        if (!std::isfinite(confidence[i]) || confidence[i] < 0.2f)
            continue;
        const auto *box = boxes + i * 18;
        if (!(box[2] > 0 && box[3] > 0))
            continue;
        const auto center = anchor(i);
        const auto position = [&](int offset) {
            return Point{(center.x + box[offset] - padding.x) / scale,
                         (center.y + box[offset + 1] - padding.y) / scale};
        };
        Palm palm{position(0), {box[2] / scale, box[3] / scale}, {}, confidence[i]};
        for (int j = 0; j < 7; ++j)
            palm.keypoints[j] = position(4 + j * 2);
        candidates.push_back(palm);
    }
    std::sort(candidates.begin(), candidates.end(), [](const Palm &a, const Palm &b) {
        return a.score > b.score;
    });
    std::vector<Palm> selected;
    for (const auto &candidate : candidates) {
        if (std::none_of(selected.begin(), selected.end(), [&](const Palm &item) {
                return overlap(item, candidate) > 0.3f;
            }))
            selected.push_back(candidate);
        if (selected.size() == 2)
            break;
    }
    return selected;
}
}

struct Tracker::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "camera-particles-cuda"};
    Ort::SessionOptions options;
    Ort::Session person;
    std::array<Ort::Value, 4> recurrent{
        Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr}
    };
    unsigned matte_generation = 0;
    int matte_width = 0;
    int matte_height = 0;
    std::chrono::steady_clock::time_point matte_time{};
    Ort::Session palm;
    Ort::Session hand;
    std::vector<float> input;

    Impl(const std::filesystem::path &dir, const std::filesystem::path &runtime_dir)
        : options(cuda_options(runtime_dir)),
          person(env, (dir / "rvm_mobilenetv3_fp32.onnx").c_str(), options),
          palm(env, (dir / "palm_detection_mediapipe_2023feb.onnx").c_str(), options),
          hand(env, (dir / "handpose_estimation_mediapipe_2023feb.onnx").c_str(), options)
    {
        require_cuda(person, "Person matting");
        require_cuda(palm, "Palm detection");
        require_cuda(hand, "Hand landmarks");
    }

    void matte(const Frame &frame, TrackingResult &result)
    {
        const size_t count = size_t(frame.width) * frame.height;
        input.resize(3 * count);
        for (size_t i = 0; i < count; ++i) {
            input[i] = frame.rgba[4 * i] / 255.0f;
            input[count + i] = frame.rgba[4 * i + 1] / 255.0f;
            input[2 * count + i] = frame.rgba[4 * i + 2] / 255.0f;
        }

        const bool reset = !recurrent.front() || matte_generation != frame.generation ||
            matte_width != frame.width || matte_height != frame.height ||
            frame.captured_at - matte_time > std::chrono::milliseconds(250);
        const auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const Ort::MemoryInfo cuda("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
        const std::array<int64_t, 4> image_shape{1, 3, frame.height, frame.width};
        const std::array<int64_t, 4> zero_shape{1, 1, 1, 1};
        const int64_t scalar_shape = 1;
        float zero = 0;
        float ratio = std::min(1.0f, 352.0f / std::max(frame.width, frame.height));
        auto image = Ort::Value::CreateTensor<float>(cpu, input.data(), input.size(),
                                                     image_shape.data(), image_shape.size());
        auto first_state = Ort::Value::CreateTensor<float>(cpu, &zero, 1, zero_shape.data(), zero_shape.size());
        auto downsample = Ort::Value::CreateTensor<float>(cpu, &ratio, 1, &scalar_shape, 1);

        // Keep the recurrent intermediates on CUDA. Cutout mode also needs edge colors.
        const char *state_inputs[] = {"r1i", "r2i", "r3i", "r4i"};
        const char *state_outputs[] = {"r1o", "r2o", "r3o", "r4o"};
        Ort::IoBinding binding(person);
        binding.BindInput("src", image);
        binding.BindInput("downsample_ratio", downsample);
        binding.BindOutput("pha", cpu);
        if (frame.clean_edges)
            binding.BindOutput("fgr", cpu);
        for (size_t i = 0; i < recurrent.size(); ++i) {
            binding.BindInput(state_inputs[i], reset ? first_state : recurrent[i]);
            binding.BindOutput(state_outputs[i], cuda);
        }
        binding.SynchronizeInputs();
        person.Run(Ort::RunOptions{nullptr}, binding);
        binding.SynchronizeOutputs();
        auto outputs = binding.GetOutputValues();
        const float *opacity = outputs[0].GetTensorData<float>();

        result.mask.resize(count);
        result.mask_width = frame.width;
        result.mask_height = frame.height;
        const auto byte = [](float value) {
            return uint8_t(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
        };
        for (size_t i = 0; i < count; ++i)
            result.mask[i] = byte(opacity[i]);

        if (frame.clean_edges) {
            const auto *foreground = outputs[1].GetTensorData<float>();
            result.foreground.resize(count * 4);
            for (size_t i = 0; i < count; ++i) {
                result.foreground[4 * i] = byte(foreground[i]);
                result.foreground[4 * i + 1] = byte(foreground[count + i]);
                result.foreground[4 * i + 2] = byte(foreground[2 * count + i]);
                result.foreground[4 * i + 3] = 255;
            }
        }
        const size_t state_offset = frame.clean_edges ? 2 : 1;
        for (size_t i = 0; i < recurrent.size(); ++i)
            recurrent[i] = std::move(outputs[state_offset + i]);
        matte_generation = frame.generation;
        matte_width = frame.width;
        matte_height = frame.height;
        matte_time = frame.captured_at;
    }

    template<int Size, typename Transform>
    void prepare_rgb(const Frame &frame, Transform transform)
    {
        input.resize(Size * Size * 3);
        for (int y = 0; y < Size; ++y) {
            for (int x = 0; x < Size; ++x) {
                const auto point = transform(x + 0.5f, y + 0.5f);
                const auto rgb = sample(frame, point.x, point.y, true);
                std::copy(rgb.begin(), rgb.end(), input.begin() + (y * Size + x) * 3);
            }
        }
    }

    void locate_hand(const Frame &frame, const Palm &detection, TrackingResult &result)
    {
        const auto wrist = detection.keypoints[0], middle = detection.keypoints[2];
        const float dx = middle.x - wrist.x, dy = middle.y - wrist.y;
        const float length = std::hypot(dx, dy);
        if (length < 1.0f)
            return;
        // The landmark model expects fingers pointing toward the top of a square crop.
        const Point right{-dy / length, dx / length}, down{-dx / length, -dy / length};
        Point min{INFINITY, INFINITY}, max{-INFINITY, -INFINITY};
        for (const auto &keypoint : detection.keypoints) {
            const float x = keypoint.x * right.x + keypoint.y * right.y;
            const float y = keypoint.x * down.x + keypoint.y * down.y;
            min = {std::min(min.x, x), std::min(min.y, y)};
            max = {std::max(max.x, x), std::max(max.y, y)};
        }
        const float side = 3.0f * std::max(max.x - min.x, max.y - min.y);
        const Point center{(min.x + max.x) / 2, (min.y + max.y) / 2 - 0.4f * (max.y - min.y)};
        const auto to_frame = [&](float x, float y) {
            const float u = center.x + (x / hand_size - 0.5f) * side;
            const float v = center.y + (y / hand_size - 0.5f) * side;
            return Point{right.x * u + down.x * v, right.y * u + down.y * v};
        };
        prepare_rgb<hand_size>(frame, to_frame);
        const auto output = infer(hand, "input_1", std::array<int64_t, 4>{1, hand_size, hand_size, 3},
                                  input, std::array{"Identity", "Identity_1"});
        if (output[1].GetTensorData<float>()[0] < 0.65f)
            return;

        const float *landmarks = output[0].GetTensorData<float>();
        const auto normalized_landmark = [&](int index) {
            const auto point = to_frame(landmarks[index * 3], landmarks[index * 3 + 1]);
            return Point{point.x / frame.width, point.y / frame.height};
        };
        constexpr int fingertips[] = {4, 8, 12, 16, 20};
        HandObservation hand_observation{};
        hand_observation.wrist = normalized_landmark(0);
        for (size_t i = 0; i < hand_observation.fingertips.size(); ++i) {
            hand_observation.fingertips[i] = normalized_landmark(fingertips[i]);
        }
        const auto finite = [](Point point) { return std::isfinite(point.x) && std::isfinite(point.y); };
        if (finite(hand_observation.wrist) && std::all_of(hand_observation.fingertips.begin(),
                                                       hand_observation.fingertips.end(), finite))
            result.hands.push_back(hand_observation);
    }

    void locate_hands(const Frame &frame, TrackingResult &result)
    {
        const float scale = float(palm_size) / std::max(frame.width, frame.height);
        const Point padding{(palm_size - frame.width * scale) / 2, (palm_size - frame.height * scale) / 2};
        prepare_rgb<palm_size>(frame, [&](float x, float y) {
            return Point{(x - padding.x) / scale, (y - padding.y) / scale};
        });
        const auto output = infer(palm, "input_1", std::array<int64_t, 4>{1, palm_size, palm_size, 3},
                                  input, std::array{"Identity", "Identity_1"});
        for (const auto &detection : decode_palms(output[0].GetTensorData<float>(),
                                                 output[1].GetTensorData<float>(), scale, padding))
            locate_hand(frame, detection, result);
    }
};

Tracker::Tracker(const std::string &model_dir, const std::string &runtime_dir)
    : impl(std::make_unique<Impl>(model_dir, runtime_dir))
{
}
Tracker::~Tracker() = default;

TrackingResult Tracker::run(const Frame &frame)
{
    TrackingResult result;
    result.generation = frame.generation;
    result.captured_at = frame.captured_at;
    if (frame.mask)
        impl->matte(frame, result);
    if (frame.hands)
        impl->locate_hands(frame, result);
    return result;
}
}
