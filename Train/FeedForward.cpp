#include "FeedForward.h"
#include <cmath>

namespace phenex::gpu {
FeedForward::FeedForward(std::size_t modelSize, std::size_t hiddenSize,
                         std::string name, Device device)
    : modelSize(dimension(modelSize)), device(device),
      weights1(name + "/gate", normal({this->modelSize, dimension(hiddenSize)},
               std::sqrt(1.0f / this->modelSize), device), true, device),
      upWeights(name + "/up", normal({this->modelSize, dimension(hiddenSize)},
               std::sqrt(1.0f / this->modelSize), device), true, device),
      weights2(name + "/down", normal({dimension(hiddenSize), this->modelSize},
               std::sqrt(1.0f / hiddenSize), device), true, device) {}

Tensor FeedForward::forward(const Tensor& input) {
    DeviceScope scope(device);
    hasCache = false;
    requireInput(input, modelSize);
    lastInput = mx::astype(input, computeDtype(precision));
    // SiLU und Gating in FP32; die drei Matrixprodukte nutzen die gewaehlte Praezision.
    lastLinearOutput = computeMatmul(lastInput, weights1.value, precision);
    lastUp = computeMatmul(lastInput, upWeights.value, precision);
    lastSigmoid = mx::sigmoid(lastLinearOutput);
    lastHidden = lastLinearOutput * lastSigmoid * lastUp;
    hasCache = true;
    return computeMatmul(lastHidden, weights2.value, precision);
}

Tensor FeedForward::forward(const Tensor& input, const Device& selectedDevice) {
    device = selectedDevice;
    return forward(input);
}

Tensor FeedForward::backward(const Tensor& outputGradient) {
    DeviceScope scope(device);
    if (!hasCache || outputGradient.shape() != lastInput.shape())
        throw std::invalid_argument("SwiGLU-Gradient/Cache passt nicht.");
    weights2.gradient = weights2.gradient + computeMatmul(
        lastTranspose(flattenRows(lastHidden)), flattenRows(outputGradient), precision);
    auto dh = computeMatmul(outputGradient, lastTranspose(weights2.value), precision);
    auto du = dh * lastLinearOutput * lastSigmoid;
    auto dg = dh * lastUp * (lastSigmoid
        + lastLinearOutput * lastSigmoid * (Tensor(1.0f) - lastSigmoid));
    auto xt = lastTranspose(flattenRows(lastInput));
    weights1.gradient = weights1.gradient + computeMatmul(xt, flattenRows(dg), precision);
    upWeights.gradient = upWeights.gradient + computeMatmul(xt, flattenRows(du), precision);
    hasCache = false;
    return computeMatmul(dg, lastTranspose(weights1.value), precision)
         + computeMatmul(du, lastTranspose(upWeights.value), precision);
}

std::vector<Parameter*> FeedForward::parameters() { return {&weights1, &upWeights, &weights2}; }
void FeedForward::zeroGrad() {
    for (auto* parameter : parameters()) parameter->zeroGrad(device);
}
void FeedForward::clearCache() {
    lastInput = lastLinearOutput = lastHidden = lastUp = lastSigmoid = Tensor(0.0f);
    hasCache = false;
}
void FeedForward::setComputePrecision(ComputePrecision selectedPrecision) {
    (void)computeDtype(selectedPrecision);
    precision = selectedPrecision;
    clearCache();
}
} // namespace phenex::gpu
