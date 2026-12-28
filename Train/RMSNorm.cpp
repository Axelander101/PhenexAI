#include "RMSNorm.h"

#include <cmath>
#include <stdexcept>

namespace phenex::gpu {

std::vector<Tensor> RMSNorm::normalize(const std::vector<Tensor>& input) {
    auto inverseStd = mx::rsqrt(mx::mean(mx::square(input[0]), -1, true) + input[2]);
    auto normalized = input[0] * inverseStd;
    auto output = normalized * input[1];
    return {normalized, inverseStd, output};
}

std::vector<Tensor> RMSNorm::differentiate(const std::vector<Tensor>& input) {
    const auto& outputGradient = input[0];
    const auto& normalized = input[1];
    const auto& inverseStd = input[2];
    const auto& gamma = input[3];
    auto scaledGradient = outputGradient * gamma;
    auto meanNormalizedGradient = mx::mean(scaledGradient * normalized, -1, true);
    auto inputGradient = inverseStd
        * (scaledGradient - normalized * meanNormalizedGradient);
    return {inputGradient, rowSum(outputGradient * normalized)};
}

RMSNorm::RMSNorm(std::size_t modelSize, std::string name,
                     Device device, float epsilon)
    : modelSize(dimension(modelSize)),
      epsilon(epsilon),
      device(device),
      gamma(name + "/gamma", mx::ones({this->modelSize}, mx::float32, device),
            false, device) {
    setEpsilon(epsilon);
}

void RMSNorm::setEpsilon(float value) {
    if (!std::isfinite(value) || value <= 0.0f) {
        throw std::invalid_argument("Ungueltiges Epsilon.");
    }
    epsilon = value;
}

float RMSNorm::getEpsilon() const {
    return epsilon;
}

Tensor RMSNorm::forward(const Tensor& input) {
    DeviceScope scope(device);
    hasCache = false;
    requireInput(input, modelSize);

    // keepdims=true behaelt die letzte Achse fuer Broadcasting bei.
    std::vector<Tensor> arguments{input, gamma.value, Tensor(epsilon)};
    static auto compiledNormalize = mx::compile(&RMSNorm::normalize);
    // Einzelne Sequenzen bleiben direkt: keine neuen Compiler-Varianten
    // fuer jede Kontextlaenge bei der Textgenerierung anlegen.
    bool useCompiled = device == Device::gpu && input.ndim() == 3 && input.shape(0) > 1;
    auto output = useCompiled ? compiledNormalize(arguments) : normalize(arguments);
    lastNormalized = output[0];
    lastInverseStd = output[1];
    hasCache = true;
    return output[2];
}

Tensor RMSNorm::backward(const Tensor& outputGradient) {
    DeviceScope scope(device);
    if (!hasCache || outputGradient.shape() != lastNormalized.shape()) {
        throw std::invalid_argument("RMSNorm-Gradient/Cache passt nicht.");
    }

    std::vector<Tensor> arguments{
        outputGradient, lastNormalized, lastInverseStd, gamma.value
    };
    static auto compiledDifferentiate = mx::compile(&RMSNorm::differentiate);
    bool useCompiled = device == Device::gpu
        && outputGradient.ndim() == 3 && outputGradient.shape(0) > 1;
    auto output = useCompiled ? compiledDifferentiate(arguments) : differentiate(arguments);
    gamma.gradient = gamma.gradient + output[1];
    hasCache = false;
    return output[0];
}

std::vector<Parameter*> RMSNorm::parameters() {
    return {&gamma};
}

void RMSNorm::zeroGrad() {
    for (Parameter* parameter : parameters()) {
        parameter->zeroGrad(device);
    }
}

void RMSNorm::clearCache() {
    lastNormalized = Tensor(0.0f);
    lastInverseStd = Tensor(0.0f);
    hasCache = false;
}

} // namespace phenex::gpu
