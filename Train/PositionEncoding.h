#pragma once

#include "Core.h"

namespace phenex::gpu {

class PositionEncoding {
private:
    Device device;
    int lastTokenCount = 0;

public:
    Parameter weights;

    PositionEncoding(std::size_t maxLength, std::size_t modelSize,
                     Device device = Device::gpu);

    Tensor forward(int tokenCount);

    void backward(const Tensor& outputGradient);
    void clearCache();
};

} // namespace phenex::gpu
