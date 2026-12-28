#include "TransformerBlock.h"

#include <stdexcept>

namespace phenex::gpu {

TransformerBlock::TransformerBlock(std::size_t modelSize, std::size_t hiddenSize,
                                   Device device, std::string name, std::size_t heads)
    : device(device),
      norm1(modelSize, name + "/norm1", device),
      attention(modelSize, name + "/attention", device, heads),
      norm2(modelSize, name + "/norm2", device),
      feedForward(modelSize, hiddenSize, name + "/ff", device) {}

Tensor TransformerBlock::forward(const Tensor& input) {
    DeviceScope scope(device);
    hasCache = false;

    auto normalizedInput = norm1.forward(input);
    auto attentionOutput = attention.forward(normalizedInput);
    auto hidden = input + attentionOutput;

    auto normalizedHidden = norm2.forward(hidden);
    auto feedForwardOutput = feedForward.forward(normalizedHidden);
    auto output = hidden + feedForwardOutput;

    hasCache = true;
    return output;
}

Tensor TransformerBlock::backward(const Tensor& outputGradient) {
    DeviceScope scope(device);
    if (!hasCache) {
        throw std::logic_error("Zuerst Block.forward ausfuehren.");
    }

    auto normalizedHiddenGradient = feedForward.backward(outputGradient);
    auto hiddenThroughNorm = norm2.backward(normalizedHiddenGradient);
    auto hiddenGradient = outputGradient + hiddenThroughNorm;

    auto normalizedInputGradient = attention.backward(hiddenGradient);
    auto inputThroughNorm = norm1.backward(normalizedInputGradient);
    auto inputGradient = hiddenGradient + inputThroughNorm;

    hasCache = false;
    return inputGradient;
}

std::vector<Parameter*> TransformerBlock::parameters() {
    auto result = norm1.parameters();
    append(result, attention.parameters());
    append(result, norm2.parameters());
    append(result, feedForward.parameters());
    return result;
}

void TransformerBlock::zeroGrad() {
    for (Parameter* parameter : parameters()) {
        parameter->zeroGrad(device);
    }
}

void TransformerBlock::clearCache() {
    norm1.clearCache();
    attention.clearCache();
    norm2.clearCache();
    feedForward.clearCache();
    hasCache = false;
}

void TransformerBlock::setComputeOptions(ComputePrecision precision, bool fastAttention) {
    attention.setComputePrecision(precision);
    attention.setFastAttention(fastAttention);
    feedForward.setComputePrecision(precision);
    clearCache();
}

} // namespace phenex::gpu
