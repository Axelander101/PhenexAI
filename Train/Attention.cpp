#include "Attention.h"

#include <cmath>
#include <limits>

namespace phenex::gpu {

Attention::Attention(std::size_t modelSize, std::string name,
                     Device device, std::size_t heads)
    : modelSize(dimension(modelSize)),
      headCount(dimension(heads)),
      headSize(this->modelSize / headCount),
      device(device),
      queryWeights(name + "/Wq",
                   normal({this->modelSize, this->modelSize},
                          std::sqrt(1.0f / this->modelSize), device),
                   true, device),
      keyWeights(name + "/Wk",
                 normal({this->modelSize, this->modelSize},
                        std::sqrt(1.0f / this->modelSize), device),
                 true, device),
      valueWeights(name + "/Wv",
                   normal({this->modelSize, this->modelSize},
                          std::sqrt(1.0f / this->modelSize), device),
                   true, device),
      outputWeights(name + "/Wo", normal({this->modelSize, this->modelSize},
                     std::sqrt(1.0f / this->modelSize), device), true, device) {
    if (this->modelSize % headCount != 0 || headSize % 2 != 0)
        throw std::invalid_argument("Modellbreite muss durch Koepfe teilbar und Kopfbreite gerade sein (RoPE).");
}

Tensor Attention::splitHeads(const Tensor& input) const {
    return mx::transpose(mx::reshape(input, {-1, input.shape(-2), headCount, headSize}), {0, 2, 1, 3});
}
Tensor Attention::mergeHeads(const Tensor& input) const {
    return mx::reshape(mx::transpose(input, {0, 2, 1, 3}), lastInput.shape());
}
Tensor Attention::rotary(const Tensor& input, bool inverse) const {
    // Split-half RoPE: Frequenzen/Trigonometrie bleiben FP32, auch bei BF16.
    auto frequencies = mx::exp(mx::arange(headSize / 2, mx::float32)
                               * Tensor(-2.0f * std::log(10000.0f) / headSize));
    auto positions = mx::reshape(mx::arange(input.shape(-2), mx::float32), {-1, 1});
    auto angles = positions * frequencies;
    auto cosine = mx::cos(angles);
    auto sine = mx::sin(angles) * Tensor(inverse ? -1.0f : 1.0f);
    auto halves = mx::split(mx::astype(input, mx::float32), 2, -1);
    auto rotated = mx::concatenate({halves[0] * cosine - halves[1] * sine,
                                    halves[1] * cosine + halves[0] * sine}, -1);
    return mx::astype(rotated, input.dtype());
}

std::vector<Tensor> Attention::fastAttention(const std::vector<Tensor>& qkv) {
    float scale = 1.0f / std::sqrt(static_cast<float>(qkv[0].shape(-1)));
    return {mx::fast::scaled_dot_product_attention(
        qkv[0], qkv[1], qkv[2], scale, -1, "causal")};
}

Tensor Attention::forward(const Tensor& input) {
    DeviceScope scope(device);
    hasCache = false;
    requireInput(input, modelSize);
    auto dtype = computeDtype(precision);
    lastInput = mx::astype(input, dtype);
    lastQueries = rotary(splitHeads(mx::matmul(lastInput, mx::astype(queryWeights.value, dtype))));
    lastKeys = rotary(splitHeads(mx::matmul(lastInput, mx::astype(keyWeights.value, dtype))));
    lastValues = splitHeads(mx::matmul(lastInput, mx::astype(valueWeights.value, dtype)));
    lastUsedFastAttention = fastAttentionEnabled && device == Device::gpu;

    if (lastUsedFastAttention) {
        std::vector<Tensor> qkv{lastQueries, lastKeys, lastValues};
        // Mit VJP aufzeichnen, damit MLX den Trainings-Forward samt Logsumexp
        // waehlt. Der unbenoetigte Null-Backward wird nie ausgewertet.
        auto [output, unused] = mx::vjp(&Attention::fastAttention, qkv,
                                        {mx::zeros_like(qkv[0])});
        lastAttention = Tensor(0.0f);
        hasCache = true;
        lastContext = mergeHeads(mx::astype(output[0], mx::float32));
        return computeMatmul(lastContext, outputWeights.value, precision);
    }

    // Referenzpfad: Scores und Softmax bleiben auch im Mixed-Modus FP32.
    auto queries = mx::astype(lastQueries, mx::float32);
    auto keys = mx::astype(lastKeys, mx::float32);
    float scale = std::sqrt(static_cast<float>(headSize));
    auto scores = mx::matmul(queries, lastTranspose(keys)) / Tensor(scale);
    auto allowedPositions = mx::tri(input.shape(-2), mx::bool_);
    auto maskedScores = mx::where(allowedPositions, scores,
        Tensor(-std::numeric_limits<float>::infinity()));
    lastAttention = mx::softmax(maskedScores, -1, true);
    hasCache = true;
    lastContext = mergeHeads(mx::matmul(lastAttention, mx::astype(lastValues, mx::float32)));
    return computeMatmul(lastContext, outputWeights.value, precision);
}

Tensor Attention::backward(const Tensor& outputGradient) {
    DeviceScope scope(device);
    if (!hasCache || outputGradient.shape() != lastInput.shape()) {
        throw std::invalid_argument("Attention-Gradient/Cache passt nicht.");
    }
    outputWeights.gradient = outputWeights.gradient + computeMatmul(
        lastTranspose(flattenRows(lastContext)), flattenRows(outputGradient), precision);
    auto contextGradient = computeMatmul(outputGradient, lastTranspose(outputWeights.value), precision);
    auto headGradient = splitHeads(contextGradient);
    Tensor queryGradient(0.0f), keyGradient(0.0f), valueGradient(0.0f);
    if (lastUsedFastAttention) {
        std::vector<Tensor> qkv{lastQueries, lastKeys, lastValues};
        auto cotangent = mx::astype(headGradient, lastQueries.dtype());
        auto [output, gradients] = mx::vjp(&Attention::fastAttention, qkv, {cotangent});
        queryGradient = mx::astype(gradients[0], mx::float32);
        keyGradient = mx::astype(gradients[1], mx::float32);
        valueGradient = mx::astype(gradients[2], mx::float32);
    } else {
        auto values = mx::astype(lastValues, mx::float32);
        auto keys = mx::astype(lastKeys, mx::float32);
        auto queries = mx::astype(lastQueries, mx::float32);
        valueGradient = mx::matmul(lastTranspose(lastAttention), headGradient);
        auto attentionGradient = mx::matmul(headGradient, lastTranspose(values));
        auto weightedGradient = mx::sum(attentionGradient * lastAttention, -1, true);
        auto scoreGradient = lastAttention * (attentionGradient - weightedGradient)
                           / Tensor(std::sqrt(static_cast<float>(headSize)));
        queryGradient = mx::matmul(scoreGradient, keys);
        keyGradient = mx::matmul(lastTranspose(scoreGradient), queries);
    }

    queryGradient = mergeHeads(rotary(queryGradient, true));
    keyGradient = mergeHeads(rotary(keyGradient, true));
    valueGradient = mergeHeads(valueGradient);
    auto inputRowsTransposed = lastTranspose(flattenRows(lastInput));
    queryWeights.gradient = queryWeights.gradient
        + computeMatmul(inputRowsTransposed, flattenRows(queryGradient), precision);
    keyWeights.gradient = keyWeights.gradient
        + computeMatmul(inputRowsTransposed, flattenRows(keyGradient), precision);
    valueWeights.gradient = valueWeights.gradient
        + computeMatmul(inputRowsTransposed, flattenRows(valueGradient), precision);
    auto dx = computeMatmul(queryGradient, lastTranspose(queryWeights.value), precision)
            + computeMatmul(keyGradient, lastTranspose(keyWeights.value), precision)
            + computeMatmul(valueGradient, lastTranspose(valueWeights.value), precision);
    hasCache = false;
    return dx;
}

std::vector<Parameter*> Attention::parameters() {
    return {&queryWeights, &keyWeights, &valueWeights, &outputWeights};
}

void Attention::zeroGrad() {
    for (Parameter* parameter : parameters()) {
        parameter->zeroGrad(device);
    }
}

void Attention::clearCache() {
    lastInput = Tensor(0.0f);
    lastQueries = Tensor(0.0f);
    lastKeys = Tensor(0.0f);
    lastValues = Tensor(0.0f);
    lastAttention = Tensor(0.0f);
    lastContext = Tensor(0.0f);
    hasCache = false;
}

void Attention::setComputePrecision(ComputePrecision selectedPrecision) {
    (void)computeDtype(selectedPrecision);
    precision = selectedPrecision;
    clearCache();
}

void Attention::setFastAttention(bool enabled) {
    fastAttentionEnabled = enabled;
    clearCache();
}

} // namespace phenex::gpu
