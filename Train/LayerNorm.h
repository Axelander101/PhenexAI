#pragma once

#include "Core.h"

namespace phenex::gpu {

class LayerNorm {
private:
    int modelSize;
    float epsilon;
    Device device;
    Parameter gamma;
    Parameter beta;

    Tensor lastNormalized{0.0f};
    Tensor lastInverseStd{0.0f};
    bool hasCache = false;

    // Mehrere elementweise Operationen gemeinsam von MLX kompilieren lassen.
    // Die Ausgaben enthalten auch die fuer backward benoetigten Zwischenwerte.
    static std::vector<Tensor> normalize(const std::vector<Tensor>& input);

    static std::vector<Tensor> differentiate(const std::vector<Tensor>& input);

public:
    LayerNorm(std::size_t modelSize, std::string name = "norm",
              Device device = Device::gpu, float epsilon = 1e-5f);

    void setEpsilon(float value);

    float getEpsilon() const;

    Tensor forward(const Tensor& input);

    Tensor backward(const Tensor& outputGradient);

    std::vector<Parameter*> parameters();

    void zeroGrad();
    void clearCache();
};

} // namespace phenex::gpu
