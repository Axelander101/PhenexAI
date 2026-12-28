#pragma once

#include "Core.h"

namespace phenex::gpu {

class FeedForward {
private:
    int modelSize;
    Device device;
    ComputePrecision precision = ComputePrecision::Float32;

    Parameter weights1;
    Parameter upWeights;
    Parameter weights2;


    Tensor lastInput{0.0f};
    Tensor lastLinearOutput{0.0f};
    Tensor lastHidden{0.0f};
    Tensor lastUp{0.0f};
    Tensor lastSigmoid{0.0f};
    bool hasCache = false;

public:
    FeedForward(std::size_t modelSize, std::size_t hiddenSize,
                std::string name = "ff", Device device = Device::gpu);

    Tensor forward(const Tensor& input);

    Tensor forward(const Tensor& input, const Device& selectedDevice);

    Tensor backward(const Tensor& outputGradient);

    std::vector<Parameter*> parameters();

    void zeroGrad();
    void clearCache();
    void setComputePrecision(ComputePrecision selectedPrecision);
};

} // namespace phenex::gpu
