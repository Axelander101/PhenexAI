#pragma once

#include "Core.h"

namespace phenex::gpu {

class Embedding {
private:
    Device device;
    Tensor lastTokenIds{0};
    mx::Shape lastOutputShape;
    bool hasCache = false;

public:
    Parameter weights;

    Embedding(std::size_t vocabularySize, std::size_t modelSize,
              Device device = Device::gpu);

    Tensor forward(const Tensor& tokenIds);

    void backward(const Tensor& outputGradient);
    void clearCache();
};

} // namespace phenex::gpu
