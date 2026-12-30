#pragma once

#include <functional>
#include <iosfwd>
#include <optional>
#include <utility>
#include <unordered_map>

#include "Embedding.h"
#include "Optimizer.h"

#include "TransformerBlock.h"

namespace phenex::gpu {

class Tokenizer;

using TokenSequence = std::vector<std::size_t>;
using TokenBatch = std::vector<TokenSequence>;

class LanguageModel {
private:
    using TensorMap = std::unordered_map<std::string, Tensor>;

    int vocabularyCount;
    int modelSize;
    int hiddenSize;
    int maximumLength;
    int numberOfBlocks;
    int numberOfHeads;
    Device device;
    ComputePrecision precision = ComputePrecision::Float32;
    bool fastAttentionEnabled = false;
    std::string tokenizerId;

    Embedding embedding;
    std::vector<TransformerBlock> blocks;
    RMSNorm finalNorm;
    Parameter outputWeights;
    Parameter outputBias;

    Tensor lastNormalizedOutput{0.0f};
    bool hasCache = false;
    int lastPrefixLength = 0;

    using TrainingFunction = std::function<std::vector<Tensor>(const std::vector<Tensor>&)>;
    bool compiledTrainingEnabled = true;
    TrainingFunction compiledTraining;
    TrainingFunction compiledGradients;
    TrainingFunction createCompiledGradients() const;

    void clearCache();
    TrainingFunction createCompiledTraining() const;
    float trainCompiled(const TokenBatch& inputs, const TokenBatch& targets,
                        AdamW& optimizer);

    Tensor pack(const TokenBatch& sequences) const;

    Tensor forwardTensor(const Tensor& tokenIds);
    Tensor forwardEmbeddings(const Tensor& embeddings);

    std::pair<Tensor, Tensor> lossGradient(const Tensor& logits,
                                           const Tensor& targetIds);

    Tensor calculateGradients(const TokenBatch& inputs, const TokenBatch& targets);

    std::string blockName(std::size_t index) const;

    std::string epsilonKey(std::size_t index, int normalization) const;

    static float readEpsilon(const Metadata& metadata, const std::string& key);

    Metadata checkpointMetadata(const AdamW* optimizer) const;

    void checkArchitecture(const Metadata& metadata) const;

    static Tensor validCheckpointTensor(const TensorMap& tensors,
                                        const std::string& name,
                                        const mx::Shape& expectedShape,
                                        bool mustBeNonnegative = false);

public:
    LanguageModel(std::size_t vocabularySize, std::size_t modelSize,
                  std::size_t hiddenSize, std::size_t maxSequenceLength,
                  Device device = Device::gpu, std::size_t blockCount = 1,
                  std::size_t heads = 1);

    int vocabularySize() const;
    int contextSize() const;
    Device getDevice() const;
    std::size_t blockCount() const;

    std::size_t parameterCount();

    void bindTokenizer(const Tokenizer& tokenizer);
    const std::string& tokenizerFingerprint() const;

    void setCompiledTraining(bool enabled);
    bool usesCompiledTraining() const;

    void setComputeOptions(ComputePrecision selectedPrecision, bool fastAttention);
    ComputePrecision computePrecision() const;
    bool usesFastAttention() const;

    std::vector<Parameter*> parameters();

    void zeroGrad();

    Tensor forward(const TokenSequence& tokenIds);

    Tensor forwardBatch(const TokenBatch& tokenIds);
    Tensor forwardWithPrefix(const TokenBatch& tokenIds, const Tensor& prefix);
    Tensor backwardWithPrefix(const Tensor& outputGradient);

    void backward(const Tensor& outputGradient);

    float gradients(const TokenBatch& inputs, const TokenBatch& targets);

    float trainBatch(const TokenBatch& inputs, const TokenBatch& targets,
                     AdamW& optimizer);

    // Aenderbare Mikrobatches, aber genau ein AdamW-Update fuer den Gesamtbatch.
    // nextSize wartet ggf. und liefert 0 bei Stop; completed meldet GPU-Arbeitszeit.
    std::optional<float> trainAccumulated(
        const TokenBatch& inputs, const TokenBatch& targets, AdamW& optimizer,
        const std::function<std::size_t(std::size_t)>& nextSize,
        const std::function<void(double)>& completed);

    float train(const TokenSequence& inputs, const TokenSequence& targets,
                AdamW& optimizer);

    float evaluateBatch(const TokenBatch& inputs, const TokenBatch& targets);

    float evaluateLoss(const TokenSequence& inputs, const TokenSequence& targets);

    void save(const std::string& filename, const AdamW* optimizer = nullptr,
              const Metadata& extraMetadata = {});

    void load(const std::string& filename, AdamW* optimizer = nullptr);

    void importCPU(const std::string& filename);

    void exportCPU(const std::string& filename);
};

} // namespace phenex::gpu
