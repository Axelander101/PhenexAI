#pragma once

#include "Core.h"

namespace phenex::gpu {

class Attention {
private:
    int modelSize;
    int headCount;
    int headSize;
    Device device;
    ComputePrecision precision = ComputePrecision::Float32;
    Parameter queryWeights;
    Parameter keyWeights;
    Parameter valueWeights;
    Parameter outputWeights;
    Tensor lastContext{0.0f};

    Tensor splitHeads(const Tensor& input) const;
    Tensor mergeHeads(const Tensor& input) const;
    Tensor rotary(const Tensor& input, bool inverse = false) const;

    Tensor lastInput{0.0f};
    Tensor lastQueries{0.0f};
    Tensor lastKeys{0.0f};
    Tensor lastValues{0.0f};
    Tensor lastAttention{0.0f};
    bool hasCache = false;
    bool fastAttentionEnabled = false;
    bool lastUsedFastAttention = false;

    static std::vector<Tensor> fastAttention(const std::vector<Tensor>& qkv);

public:
    Attention(std::size_t modelSize, std::string name = "attention",
              Device device = Device::gpu, std::size_t heads = 1);

    Tensor forward(const Tensor& input);

    Tensor backward(const Tensor& outputGradient);

    std::vector<Parameter*> parameters();

    void zeroGrad();
    void clearCache();
    void setFastAttention(bool enabled);
    void setComputePrecision(ComputePrecision selectedPrecision);
};

} // namespace phenex::gpu
