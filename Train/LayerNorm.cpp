#include "LayerNorm.h"

#include <cmath>
#include <stdexcept>

namespace phenex::gpu {

std::vector<Tensor> LayerNorm::normalize(const std::vector<Tensor>& input) {
    auto mean = mx::mean(input[0], -1, true);
    auto centered = input[0] - mean;
    auto variance = mx::mean(mx::square(centered), -1, true);
    auto inverseStd = mx::rsqrt(variance + input[3]);
    auto normalized = centered * inverseStd;
    auto output = normalized * input[1] + input[2];
    return {normalized, inverseStd, output};
}

std::vector<Tensor> LayerNorm::differentiate(const std::vector<Tensor>& input) {
    const auto& outputGradient = input[0];
    const auto& normalized = input[1];
    const auto& inverseStd = input[2];
    const auto& gamma = input[3];
    auto scaledGradient = outputGradient * gamma;
    auto meanGradient = mx::mean(scaledGradient, -1, true);
    auto meanNormalizedGradient = mx::mean(scaledGradient * normalized, -1, true);
    auto inputGradient = inverseStd
        * (scaledGradient - meanGradient - normalized * meanNormalizedGradient);
    return {inputGradient, rowSum(outputGradient * normalized), rowSum(outputGradient)};
}

LayerNorm::LayerNorm(std::size_t modelSize, std::string name,
                     Device device, float epsilon)
    : modelSize(dimension(modelSize)),
      epsilon(epsilon),
      device(device),
      gamma(name + "/gamma", mx::ones({this->modelSize}, mx::float32, device),
            false, device),
      beta(name + "/beta", mx::zeros({this->modelSize}, mx::float32, device),
           false, device) {
    setEpsilon(epsilon);
}

void LayerNorm::setEpsilon(float value) {
    if (!std::isfinite(value) || value <= 0.0f) {
        throw std::invalid_argument("Ungueltiges Epsilon.");
    }
    epsilon = value;
}

float LayerNorm::getEpsilon() const {
    return epsilon;
}

Tensor LayerNorm::forward(const Tensor& input) {
    DeviceScope scope(device);
    hasCache = false;
    requireInput(input, modelSize);

    // keepdims=true behaelt die letzte Achse fuer Broadcasting bei.
    std::vector<Tensor> arguments{input, gamma.value, beta.value, Tensor(epsilon)};
    static auto compiledNormalize = mx::compile(&LayerNorm::normalize);
    // Einzelne Sequenzen bleiben direkt: keine neuen Compiler-Varianten
    // fuer jede Kontextlaenge bei der Textgenerierung anlegen.
    bool useCompiled = device == Device::gpu && input.ndim() == 3 && input.shape(0) > 1;
    auto output = useCompiled ? compiledNormalize(arguments) : normalize(arguments);
    lastNormalized = output[0];
    lastInverseStd = output[1];
    hasCache = true;
    return output[2];
}

Tensor LayerNorm::backward(const Tensor& outputGradient) {
    DeviceScope scope(device);
    if (!hasCache || outputGradient.shape() != lastNormalized.shape()) {
        throw std::invalid_argument("LayerNorm-Gradient/Cache passt nicht.");
    }

    std::vector<Tensor> arguments{
        outputGradient, lastNormalized, lastInverseStd, gamma.value
    };
    static auto compiledDifferentiate = mx::compile(&LayerNorm::differentiate);
    bool useCompiled = device == Device::gpu
        && outputGradient.ndim() == 3 && outputGradient.shape(0) > 1;
    auto output = useCompiled ? compiledDifferentiate(arguments) : differentiate(arguments);
    gamma.gradient = gamma.gradient + output[1];
    beta.gradient = beta.gradient + output[2];
    hasCache = false;
    return output[0];
}

std::vector<Parameter*> LayerNorm::parameters() {
    return {&gamma, &beta};
}

void LayerNorm::zeroGrad() {
    for (Parameter* parameter : parameters()) {
        parameter->zeroGrad(device);
    }
}

void LayerNorm::clearCache() {
    lastNormalized = Tensor(0.0f);
    lastInverseStd = Tensor(0.0f);
    hasCache = false;
}

} // namespace phenex::gpu
