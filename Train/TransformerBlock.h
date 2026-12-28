#pragma once

#include "Attention.h"
#include "FeedForward.h"
#include "RMSNorm.h"

namespace phenex::gpu {

class TransformerBlock {
private:
    Device device;
    bool hasCache = false;

public:
    RMSNorm norm1;
    Attention attention;
    RMSNorm norm2;
    FeedForward feedForward;

    TransformerBlock(std::size_t modelSize, std::size_t hiddenSize,
                     Device device = Device::gpu, std::string name = "block",
                     std::size_t heads = 1);

    Tensor forward(const Tensor& input);

    Tensor backward(const Tensor& outputGradient);

    std::vector<Parameter*> parameters();

    void zeroGrad();
    void clearCache();
    void setComputeOptions(ComputePrecision precision, bool fastAttention);
};

} // namespace phenex::gpu
