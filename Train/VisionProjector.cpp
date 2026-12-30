#include "VisionProjector.h"

#include <cmath>
#include <stdexcept>

namespace phenex::gpu {
VisionProjector::VisionProjector(std::size_t features, std::size_t width,
    std::size_t hidden, Device device)
    : device(device), featureSize(dimension(features)), outputSize(dimension(width)),
      weights1("projector/w1", normal({dimension(features), dimension(hidden)},
          std::sqrt(1.0f / features), device), true, device),
      bias1("projector/b1", mx::zeros({dimension(hidden)}, mx::float32, device), false, device),
      weights2("projector/w2", normal({dimension(hidden), dimension(width)},
          std::sqrt(1.0f / hidden), device), true, device),
      bias2("projector/b2", mx::zeros({dimension(width)}, mx::float32, device), false, device) {}

Tensor VisionProjector::forward(const Tensor& imageFeatures) {
    DeviceScope scope(device);
    hasCache = false;
    requireInput(imageFeatures, featureSize);
    lastInput = imageFeatures;
    lastHidden = computeMatmul(imageFeatures, weights1.value, precision) + bias1.value;
    lastSigmoid = mx::sigmoid(lastHidden);
    auto hidden = lastHidden * lastSigmoid;
    hasCache = true;
    return computeMatmul(hidden, weights2.value, precision) + bias2.value;
}

Tensor VisionProjector::backward(const Tensor& outputGradient) {
    DeviceScope scope(device);
    auto expected = lastInput.shape();
    expected.back() = outputSize;
    if (!hasCache || outputGradient.shape() != expected)
        throw std::invalid_argument("Projector braucht einen passenden Forward-Cache.");
    auto hidden = lastHidden * lastSigmoid;
    weights2.gradient = weights2.gradient + computeMatmul(
        lastTranspose(flattenRows(hidden)), flattenRows(outputGradient), precision);
    bias2.gradient = bias2.gradient + rowSum(outputGradient);
    auto gradient = computeMatmul(outputGradient, lastTranspose(weights2.value), precision);
    gradient = gradient * (lastSigmoid + lastHidden * lastSigmoid * (Tensor(1.0f) - lastSigmoid));
    weights1.gradient = weights1.gradient + computeMatmul(
        lastTranspose(flattenRows(lastInput)), flattenRows(gradient), precision);
    bias1.gradient = bias1.gradient + rowSum(gradient);
    auto result = computeMatmul(gradient, lastTranspose(weights1.value), precision);
    clearCache();
    return result;
}

std::vector<Parameter*> VisionProjector::parameters() {
    return {&weights1, &bias1, &weights2, &bias2};
}
void VisionProjector::zeroGrad() {
    for (auto* parameter : parameters()) parameter->zeroGrad(device);
}
void VisionProjector::clearCache() {
    lastInput = Tensor(0.0f); lastHidden = Tensor(0.0f); lastSigmoid = Tensor(0.0f);
    hasCache = false;
}
void VisionProjector::setComputePrecision(ComputePrecision selected) {
    (void)computeDtype(selected);
    if (device == Device::cpu && selected != ComputePrecision::Float32)
        throw std::invalid_argument("CPU-Projector erwartet float32.");
    precision = selected;
    clearCache();
}
}
