#include "PositionEncoding.h"

#include <stdexcept>

namespace phenex::gpu {

PositionEncoding::PositionEncoding(std::size_t maxLength, std::size_t modelSize,
                                   Device device)
    : device(device),
      weights("positions",
              normal({dimension(maxLength), dimension(modelSize)}, 0.02f, device),
              true, device) {}

Tensor PositionEncoding::forward(int tokenCount) {
    DeviceScope scope(device);
    if (tokenCount <= 0 || tokenCount > weights.value.shape(0)) {
        throw std::invalid_argument("Sequenz zu lang.");
    }

    lastTokenCount = tokenCount;
    auto positions = mx::arange(tokenCount, mx::uint32);
    return mx::take(weights.value, positions, 0);
}

void PositionEncoding::backward(const Tensor& outputGradient) {
    DeviceScope scope(device);
    if (lastTokenCount == 0 || outputGradient.shape(-2) != lastTokenCount
        || outputGradient.shape(-1) != weights.value.shape(1)) {
        throw std::invalid_argument("Positionsgradient passt nicht.");
    }

    Tensor positionGradients = outputGradient;
    if (outputGradient.ndim() == 3) {
        positionGradients = mx::sum(outputGradient, 0);
    }

    auto positions = mx::arange(lastTokenCount, mx::uint32);
    auto updates = mx::reshape(
        positionGradients, {lastTokenCount, 1, positionGradients.shape(1)}
    );
    weights.gradient = mx::scatter_add(weights.gradient, positions, updates, 0);
    lastTokenCount = 0;
}

void PositionEncoding::clearCache() {
    lastTokenCount = 0;
}

} // namespace phenex::gpu
