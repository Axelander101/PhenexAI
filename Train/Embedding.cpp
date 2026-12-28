#include "Embedding.h"

#include <stdexcept>

namespace phenex::gpu {

Embedding::Embedding(std::size_t vocabularySize, std::size_t modelSize,
                     Device device)
    : device(device),
      weights("embedding",
              normal({dimension(vocabularySize), dimension(modelSize)}, 0.02f, device),
              true, device) {}

Tensor Embedding::forward(const Tensor& tokenIds) {
    DeviceScope scope(device);
    lastTokenIds = tokenIds;

    auto output = mx::take(weights.value, tokenIds, 0);
    lastOutputShape = output.shape();
    hasCache = true;
    return output;
}

void Embedding::backward(const Tensor& outputGradient) {
    DeviceScope scope(device);
    if (!hasCache || outputGradient.shape() != lastOutputShape) {
        throw std::invalid_argument("Embedding-Gradient/Cache passt nicht.");
    }

    auto flatIds = mx::reshape(lastTokenIds, {-1});
    int tokenCount = static_cast<int>(flatIds.size());
    int modelSize = weights.value.shape(1);
    auto updates = mx::reshape(outputGradient, {tokenCount, 1, modelSize});

    weights.gradient = mx::scatter_add(weights.gradient, flatIds, updates, 0);
    hasCache = false;
}

void Embedding::clearCache() {
    lastTokenIds = Tensor(0);
    lastOutputShape.clear();
    hasCache = false;
}

} // namespace phenex::gpu
