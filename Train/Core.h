#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mlx/mlx.h"

namespace phenex::gpu {

namespace mx = mlx::core;
using Tensor = mx::array;
using Device = mx::Device;

// Nur die Rechenpraezision; gespeicherte Parameter bleiben float32.
enum class ComputePrecision { Float32, BFloat16, Float16 };

mx::Dtype computeDtype(ComputePrecision precision);
const char* precisionName(ComputePrecision precision);
Tensor computeMatmul(const Tensor& a, const Tensor& b, ComputePrecision precision);

class DeviceScope {
private:
    Device previousDevice;

public:
    explicit DeviceScope(Device device);

    ~DeviceScope();

    DeviceScope(const DeviceScope&) = delete;
};

int dimension(std::size_t size);

Tensor normal(const mx::Shape& shape, float standardDeviation, Device device);

Tensor flattenRows(const Tensor& input);

Tensor rowSum(const Tensor& input);

Tensor lastTranspose(const Tensor& input);

bool finite(const Tensor& input);

void requireInput(const Tensor& input, int modelSize);

struct Parameter {
    std::string name;
    Tensor value;
    Tensor gradient;
    Tensor m;
    Tensor v;
    bool decay;

    Parameter(std::string parameterName, Tensor initialValue,
              bool useWeightDecay, Device device);

    void zeroGrad(Device device);

    void resetState(Device device);
};

void append(std::vector<Parameter*>& destination,
                   const std::vector<Parameter*>& additionalParameters);

void evaluate(const std::vector<Parameter*>& parameters,
                     bool includeOptimizerState = false);

} // namespace phenex::gpu
