#include "Core.h"

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace phenex::gpu {

DeviceScope::DeviceScope(Device device)
    : previousDevice(mx::default_device()) {
    mx::set_default_device(device);
}

DeviceScope::~DeviceScope() {
    mx::set_default_device(previousDevice);
}

Parameter::Parameter(std::string parameterName, Tensor initialValue,
                     bool useWeightDecay, Device device)
    : name(std::move(parameterName)),
      value(std::move(initialValue)),
      gradient(mx::zeros_like(value, device)),
      m(mx::zeros_like(value, device)),
      v(mx::zeros_like(value, device)),
      decay(useWeightDecay) {}

void Parameter::zeroGrad(Device device) {
    gradient = mx::zeros_like(value, device);
}

void Parameter::resetState(Device device) {
    zeroGrad(device);
    m = mx::zeros_like(value, device);
    v = mx::zeros_like(value, device);
}

int dimension(std::size_t size) {
    const auto maximum = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (size == 0 || size > maximum) {
        throw std::invalid_argument("Ungueltige Tensordimension.");
    }
    return static_cast<int>(size);
}

Tensor normal(const mx::Shape& shape, float standardDeviation, Device device) {
    return mx::random::normal(
        shape, mx::float32, 0.0f, standardDeviation, std::nullopt, device
    );
}

Tensor flattenRows(const Tensor& input) {
    return mx::reshape(input, {-1, input.shape(-1)});
}

Tensor rowSum(const Tensor& input) {
    return mx::sum(flattenRows(input), 0);
}

Tensor lastTranspose(const Tensor& input) {
    return mx::swapaxes(input, -1, -2);
}

bool finite(const Tensor& input) {
    return mx::all(mx::isfinite(input)).item<bool>();
}

void requireInput(const Tensor& input, int modelSize) {
    bool validRank = input.ndim() == 2 || input.ndim() == 3;
    if (!validRank || input.shape(-1) != modelSize
        || input.size() == 0 || input.dtype() != mx::float32) {
        throw std::invalid_argument("Erwartet float32 [T,d] oder [B,T,d].");
    }
}

void append(std::vector<Parameter*>& destination,
            const std::vector<Parameter*>& additionalParameters) {
    destination.insert(
        destination.end(), additionalParameters.begin(), additionalParameters.end()
    );
}

void evaluate(const std::vector<Parameter*>& parameters,
              bool includeOptimizerState) {
    std::vector<Tensor> tensors;

    for (Parameter* parameter : parameters) {
        tensors.push_back(parameter->value);
        if (includeOptimizerState) {
            tensors.push_back(parameter->m);
            tensors.push_back(parameter->v);
        }
    }

    mx::eval(tensors);
}

mx::Dtype computeDtype(ComputePrecision precision) {
    switch (precision) {
        case ComputePrecision::Float32: return mx::float32;
        case ComputePrecision::BFloat16: return mx::bfloat16;
        case ComputePrecision::Float16: return mx::float16;
    }
    throw std::invalid_argument("Unbekannte Rechenpraezision.");
}

const char* precisionName(ComputePrecision precision) {
    switch (precision) {
        case ComputePrecision::Float32: return "FP32";
        case ComputePrecision::BFloat16: return "BF16";
        case ComputePrecision::Float16: return "FP16";
    }
    throw std::invalid_argument("Unbekannte Rechenpraezision.");
}

Tensor computeMatmul(const Tensor& a, const Tensor& b, ComputePrecision precision) {
    auto dtype = computeDtype(precision);
    auto result = mx::matmul(mx::astype(a, dtype), mx::astype(b, dtype));
    return mx::astype(result, mx::float32);
}

} // namespace phenex::gpu
