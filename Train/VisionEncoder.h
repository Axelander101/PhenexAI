#pragma once

#include <filesystem>
#include <functional>
#include <vector>

#include "ImageProcessor.h"
#include "Optimizer.h"

namespace phenex::gpu {

class VisionEncoder {
    struct Block {
        Tensor norm1Weight{0.0f}, norm1Bias{0.0f};
        Tensor norm2Weight{0.0f}, norm2Bias{0.0f};
        Tensor qkvWeight{0.0f}, qkvBias{0.0f};
        Tensor outputWeight{0.0f}, outputBias{0.0f};
        Tensor upWeight{0.0f}, upBias{0.0f};
        Tensor downWeight{0.0f}, downBias{0.0f};
    };
    Device device;
    ComputePrecision precision;
    int width, hiddenSize, imageSize, patchSize, headCount;
    float epsilon;
    std::array<float, 3> mean, deviation;
    Tensor patchWeight{0.0f}, classEmbedding{0.0f}, positions{0.0f};
    Tensor preWeight{0.0f}, preBias{0.0f};
    std::vector<Block> blocks;
    std::string fingerprint;
    std::function<std::vector<Tensor>(const std::vector<Tensor>&)> compiledForward;
    Tensor compute(const Tensor& pixels) const;
    Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias) const;
public:
    VisionEncoder(const std::filesystem::path& weights, Device device = Device::gpu,
                  ComputePrecision precision = ComputePrecision::BFloat16,
                  bool compileForward = true);
    Tensor forward(const Tensor& pixels);
    ImageProcessor imageProcessor() const;
    int featureSize() const;
    int tokenCount() const;
    const std::string& modelFingerprint() const;
};

}
