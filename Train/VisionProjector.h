#pragma once

#include "Core.h"

namespace phenex::gpu {

class VisionProjector {
    Device device;
    int featureSize;
    int outputSize;
    ComputePrecision precision = ComputePrecision::Float32;
    Parameter weights1;
    Parameter bias1;
    Parameter weights2;
    Parameter bias2;
    Tensor lastInput{0.0f};
    Tensor lastHidden{0.0f};
    Tensor lastSigmoid{0.0f};
    bool hasCache = false;

public:
    VisionProjector(std::size_t featureSize, std::size_t modelSize,
                    std::size_t hiddenSize, Device device = Device::gpu);
    Tensor forward(const Tensor& imageFeatures);
    Tensor backward(const Tensor& outputGradient);
    std::vector<Parameter*> parameters();
    void zeroGrad();
    void clearCache();
    void setComputePrecision(ComputePrecision precision);
};

}
