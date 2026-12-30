#include "VisionEncoder.h"
#include "Tokenizer.h"

#include <mlx/fast.h>
#include <nlohmann/json.hpp>
#include <cmath>
#include <stdexcept>

namespace phenex::gpu {
VisionEncoder::VisionEncoder(const std::filesystem::path& filename, Device device,
    ComputePrecision precision, bool compileForward)
    : device(device), precision(precision) {
    DeviceScope scope(device);
    if (device == Device::cpu && precision != ComputePrecision::Float32)
        throw std::invalid_argument("CPU-Bild-Encoder erwartet float32.");
    auto [weights, metadata] = mx::load_safetensors(filename.string(), Device::cpu);
    if (metadata.at("format") != "PHENEX_VISION_1" || metadata.at("activation") != "quick_gelu")
        throw std::runtime_error("Vision-Checkpoint hat kein unterstuetztes Format.");
    width = dimension(parseCount(metadata, "width"));
    hiddenSize = dimension(parseCount(metadata, "hidden"));
    imageSize = dimension(parseCount(metadata, "imageSize"));
    patchSize = dimension(parseCount(metadata, "patchSize"));
    headCount = dimension(parseCount(metadata, "heads"));
    auto layerCount = parseCount(metadata, "layers");
    epsilon = parseReal(metadata, "epsilon");
    if (width % headCount || imageSize % patchSize || !std::isfinite(epsilon) || epsilon <= 0
        || layerCount == 0 || layerCount > 128 || imageSize > 2048)
        throw std::runtime_error("Ungueltige Vision-Architektur.");
    mean = nlohmann::json::parse(metadata.at("mean")).get<std::array<float, 3>>();
    deviation = nlohmann::json::parse(metadata.at("std")).get<std::array<float, 3>>();
    Tensor allValid(true);
    auto read = [&](const std::string& name, const mx::Shape& shape, bool matrix = false) {
        const auto& value = weights.at("vision_model." + name);
        if (value.shape() != shape || (value.dtype() != mx::float32 && value.dtype() != mx::float16 && value.dtype() != mx::bfloat16))
            throw std::runtime_error("Vision-Tensor passt nicht: " + name);
        allValid = mx::logical_and(allValid, mx::all(mx::isfinite(value)));
        return mx::astype(value, matrix ? computeDtype(precision) : mx::float32, device);
    };
    auto matrix = [&](const std::string& name, int rows, int columns) {
        return mx::transpose(read(name, {rows, columns}, true), {1,0});
    };
    patchWeight = mx::transpose(read("embeddings.patch_embedding.weight", {width,3,patchSize,patchSize}, true), {0,2,3,1});
    classEmbedding = read("embeddings.class_embedding", {width});
    positions = read("embeddings.position_embedding.weight", {tokenCount() + 1, width});
    preWeight = read("pre_layrnorm.weight", {width});
    preBias = read("pre_layrnorm.bias", {width});
    std::vector<Tensor> ready{patchWeight, classEmbedding, positions, preWeight, preBias};
    for (std::size_t index = 0; index < layerCount; ++index) {
        auto prefix = "encoder.layers." + std::to_string(index) + ".";
        Block block;
        block.norm1Weight = read(prefix + "layer_norm1.weight", {width});
        block.norm1Bias = read(prefix + "layer_norm1.bias", {width});
        block.norm2Weight = read(prefix + "layer_norm2.weight", {width});
        block.norm2Bias = read(prefix + "layer_norm2.bias", {width});
        std::vector<Tensor> projections, biases;
        for (auto letter : {"q", "k", "v"}) {
            projections.push_back(matrix(prefix + "self_attn." + letter + "_proj.weight", width, width));
            biases.push_back(read(prefix + "self_attn." + letter + "_proj.bias", {width}));
        }
        block.qkvWeight = mx::concatenate(projections, 1);
        block.qkvBias = mx::concatenate(biases, 0);
        block.outputWeight = matrix(prefix + "self_attn.out_proj.weight", width, width);
        block.outputBias = read(prefix + "self_attn.out_proj.bias", {width});
        block.upWeight = matrix(prefix + "mlp.fc1.weight", hiddenSize, width);
        block.upBias = read(prefix + "mlp.fc1.bias", {hiddenSize});
        block.downWeight = matrix(prefix + "mlp.fc2.weight", width, hiddenSize);
        block.downBias = read(prefix + "mlp.fc2.bias", {width});
        for (auto tensor : {block.norm1Weight,block.norm1Bias,block.norm2Weight,block.norm2Bias,
             block.qkvWeight,block.qkvBias,block.outputWeight,block.outputBias,
             block.upWeight,block.upBias,block.downWeight,block.downBias}) ready.push_back(tensor);
        blocks.push_back(std::move(block));
    }
    ready.push_back(allValid);
    mx::eval(ready);
    if (!allValid.item<bool>()) throw std::runtime_error("Vision-Gewichte enthalten NaN/Inf.");
    fingerprint = sha256File(filename.string());
    (void)imageProcessor();
    if (device == Device::gpu && compileForward) {
        VisionEncoder prototype = *this;
        prototype.compiledForward = {};
        compiledForward = mx::compile([prototype = std::move(prototype)](const std::vector<Tensor>& input) {
            return std::vector<Tensor>{prototype.compute(input.at(0))};
        });
    }
}
Tensor VisionEncoder::linear(const Tensor& x, const Tensor& weight, const Tensor& bias) const {
    return mx::astype(mx::matmul(mx::astype(x, computeDtype(precision)), weight), mx::float32) + bias;
}
Tensor VisionEncoder::compute(const Tensor& pixels) const {
    DeviceScope scope(device);
    auto patches = mx::conv2d(mx::astype(pixels, computeDtype(precision)), patchWeight,
                              {patchSize,patchSize}, {0,0}, {1,1}, 1, device);
    auto batch = pixels.shape(0);
    auto hidden = mx::reshape(mx::astype(patches, mx::float32), {batch, tokenCount(), width});
    hidden = mx::concatenate({mx::broadcast_to(classEmbedding, {batch,1,width}), hidden}, 1) + positions;
    hidden = mx::fast::layer_norm(hidden, preWeight, preBias, epsilon, device);
    int tokens = tokenCount() + 1;
    for (const auto& block : blocks) {
        auto normalized = mx::fast::layer_norm(hidden, block.norm1Weight, block.norm1Bias, epsilon, device);
        auto qkv = mx::split(linear(normalized, block.qkvWeight, block.qkvBias), 3, -1);
        for (auto& tensor : qkv) tensor = mx::transpose(mx::reshape(tensor, {batch,tokens,headCount,width/headCount}), {0,2,1,3});
        Tensor attended(0.0f);
        float scale = 1.0f / std::sqrt(static_cast<float>(width / headCount));
        if (device == Device::gpu) {
            for (auto& tensor : qkv) tensor = mx::astype(tensor, computeDtype(precision));
            attended = mx::astype(mx::fast::scaled_dot_product_attention(qkv[0],qkv[1],qkv[2],scale,-1,"",{}, {},false,device), mx::float32);
        } else {
            auto scores = mx::softmax(mx::matmul(qkv[0] * Tensor(scale), lastTranspose(qkv[1])), -1);
            attended = mx::matmul(scores, qkv[2]);
        }
        attended = mx::reshape(mx::transpose(attended,{0,2,1,3}), {batch,tokens,width});
        hidden = hidden + linear(attended,block.outputWeight,block.outputBias);
        normalized = mx::fast::layer_norm(hidden,block.norm2Weight,block.norm2Bias,epsilon,device);
        auto up = linear(normalized,block.upWeight,block.upBias);
        hidden = hidden + linear(up * mx::sigmoid(Tensor(1.702f) * up),block.downWeight,block.downBias);
    }
    return mx::slice(hidden,{0,1,0},{batch,tokens,width});
}
Tensor VisionEncoder::forward(const Tensor& pixels) {
    if (pixels.ndim() != 4 || pixels.shape(0) < 1 || pixels.shape(1) != imageSize
        || pixels.shape(2) != imageSize || pixels.shape(3) != 3 || pixels.dtype() != mx::float32)
        throw std::invalid_argument("VisionEncoder erwartet normalisierte float32-Bilder [Batch, Hoehe, Breite, 3].");
    return compiledForward ? compiledForward({pixels}).at(0) : compute(pixels);
}
ImageProcessor VisionEncoder::imageProcessor() const {
    return ImageProcessor(imageSize,imageSize,mean,deviation,device,{255,255,255},ImageResampling::Bicubic);
}
int VisionEncoder::featureSize() const { return width; }
int VisionEncoder::tokenCount() const { int side = imageSize / patchSize; return side * side; }
const std::string& VisionEncoder::modelFingerprint() const { return fingerprint; }
}
