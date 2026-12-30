#include <chrono>
#include "LanguageModel.h"
#include "Tokenizer.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace phenex::gpu {

Tensor LanguageModel::pack(const TokenBatch& sequences) const {
    if (vocabularyCount > 256 && tokenizerId.empty()) {
        throw std::logic_error("Vor BPE-Training/Vorhersage den passenden Tokenizer binden.");
    }
    if (sequences.empty() || sequences.front().empty()
        || sequences.front().size() > static_cast<std::size_t>(maximumLength)) {
        throw std::invalid_argument("Leere/zu lange Sequenz.");
    }

    std::vector<std::uint32_t> flatIds;
    for (const TokenSequence& sequence : sequences) {
        if (sequence.size() != sequences.front().size()) {
            throw std::invalid_argument("Batch muss rechteckig sein.");
        }
        for (std::size_t id : sequence) {
            if (id >= static_cast<std::size_t>(vocabularyCount)) {
                throw std::invalid_argument("Token-ID ausserhalb des Vokabulars.");
            }
            flatIds.push_back(static_cast<std::uint32_t>(id));
        }
    }

    int batchSize = dimension(sequences.size());
    int tokenCount = dimension(sequences.front().size());
    return Tensor(flatIds.begin(), {batchSize, tokenCount}, mx::uint32);
}

Tensor LanguageModel::forwardTensor(const Tensor& tokenIds) {
    DeviceScope scope(device);
    lastPrefixLength = 0;
    return forwardEmbeddings(embedding.forward(tokenIds));
}

Tensor LanguageModel::forwardEmbeddings(const Tensor& embeddings) {
    DeviceScope scope(device);
    hasCache = false;
    auto hidden = embeddings;
    for (TransformerBlock& block : blocks) hidden = block.forward(hidden);
    lastNormalizedOutput = finalNorm.forward(hidden);
    hasCache = true;
    if (precision == ComputePrecision::Float32)
        return mx::addmm(outputBias.value, lastNormalizedOutput, outputWeights.value);
    return computeMatmul(lastNormalizedOutput, outputWeights.value, precision) + outputBias.value;
}

Tensor LanguageModel::forwardWithPrefix(const TokenBatch& tokenIds, const Tensor& prefix) {
    DeviceScope scope(device);
    hasCache = false;
    auto packed = pack(tokenIds);
    if (prefix.ndim() != 3 || prefix.shape(0) != packed.shape(0)
        || prefix.shape(1) < 1 || prefix.shape(2) != modelSize
        || prefix.shape(1) > maximumLength - packed.shape(1))
        throw std::invalid_argument("Bild-Prefix passt nicht zu Batch, Modellbreite oder Kontext.");
    auto text = embedding.forward(packed);
    lastPrefixLength = prefix.shape(1);
    return forwardEmbeddings(mx::concatenate({mx::astype(prefix, mx::float32, device), text}, 1));
}

std::pair<Tensor, Tensor> LanguageModel::lossGradient(const Tensor& logits,
                                                      const Tensor& targetIds) {
    DeviceScope scope(device);

    auto logProbabilities = logits - mx::logsumexp(logits, -1, true);
    auto targetIndices = mx::expand_dims(targetIds, -1);
    auto correctLogProbabilities = mx::take_along_axis(
        logProbabilities, targetIndices, -1
    );
    auto loss = -mx::mean(correctLogProbabilities);

    // Nur das richtige Ziel pro Zeile abziehen: keine grosse One-Hot-Matrix.
    auto probabilities = mx::exp(logProbabilities);
    auto correctProbabilities = mx::take_along_axis(probabilities, targetIndices, -1);
    auto gradient = mx::put_along_axis(probabilities, targetIndices,
                                      correctProbabilities - Tensor(1.0f), -1)
                  / Tensor(static_cast<float>(targetIds.size()));
    return {loss, gradient};
}

Tensor LanguageModel::calculateGradients(const TokenBatch& inputs, const TokenBatch& targets) {
    DeviceScope scope(device);
    auto inputIds = pack(inputs);
    auto targetIds = pack(targets);
    if (inputIds.shape() != targetIds.shape()) {
        throw std::invalid_argument("Eingabe/Ziel passt nicht.");
    }

    zeroGrad();
    auto logits = forwardTensor(inputIds);
    auto [loss, outputGradient] = lossGradient(logits, targetIds);
    backward(outputGradient);

    return loss;
}

std::string LanguageModel::blockName(std::size_t index) const {

    if (numberOfBlocks == 1) return "block";
    return "blocks/" + std::to_string(index);
}

std::string LanguageModel::epsilonKey(std::size_t index, int normalization) const {
    std::string suffix = "eps" + std::to_string(normalization);
    if (numberOfBlocks == 1) return suffix;
    return "block." + std::to_string(index) + "." + suffix;
}

float LanguageModel::readEpsilon(const Metadata& metadata, const std::string& key) {
    float epsilon = static_cast<float>(parseReal(metadata, key));
    if (!std::isfinite(epsilon) || epsilon <= 0.0f) {
        throw std::runtime_error("Ungueltiges Epsilon: " + key);
    }
    return epsilon;
}

Metadata LanguageModel::checkpointMetadata(const AdamW* optimizer) const {
    Metadata metadata{
        {"format", "PHENEX_GPU_3"},
        {"heads", std::to_string(numberOfHeads)},
        {"normalization", "rmsnorm"}, {"feedForward", "swiglu"},
        {"position", "rope_split_half"}, {"ropeBase", "10000"},
        {"vocab", std::to_string(vocabularyCount)},
        {"width", std::to_string(modelSize)},
        {"hidden", std::to_string(hiddenSize)},
        {"maxLength", std::to_string(maximumLength)},
        {"optimizer", optimizer ? "1" : "0"},
        {"epsFinal", precise(finalNorm.getEpsilon())}
    };
    if (!tokenizerId.empty()) metadata.emplace("tokenizer.sha256", tokenizerId);
    metadata.emplace("blocks", std::to_string(numberOfBlocks));
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        metadata.emplace(epsilonKey(i, 1), precise(blocks[i].norm1.getEpsilon()));
        metadata.emplace(epsilonKey(i, 2), precise(blocks[i].norm2.getEpsilon()));
    }
    if (optimizer != nullptr) {
        for (const auto& entry : optimizer->metadata()) {
            metadata.emplace(entry);
        }
    }
    return metadata;
}

void LanguageModel::checkArchitecture(const Metadata& metadata) const {
    auto found = metadata.find("tokenizer.sha256");
    std::string savedTokenizer = found == metadata.end() ? "" : found->second;
    if (savedTokenizer != tokenizerId || (vocabularyCount > 256 && tokenizerId.empty())) {
        throw std::runtime_error("Tokenizer passt nicht zum Checkpoint. Passenden Tokenizer zuerst binden.");
    }
    const std::string& format = metadata.at("format");
    if (format != "PHENEX_GPU_3") {
        throw std::runtime_error("Checkpoint gehoert zur alten Architektur. MHA/SwiGLU/RMSNorm/RoPE brauchen ein neues Modell.");
    }
    if (parseCount(metadata, "heads") != static_cast<std::uint64_t>(numberOfHeads)
        || metadata.at("normalization") != "rmsnorm" || metadata.at("feedForward") != "swiglu"
        || metadata.at("position") != "rope_split_half" || metadata.at("ropeBase") != "10000")
        throw std::runtime_error("Attention/Norm/FF/RoPE-Konfiguration passt nicht zum Checkpoint.");
    std::uint64_t savedBlocks = parseCount(metadata, "blocks");
    if (savedBlocks != static_cast<std::uint64_t>(numberOfBlocks)) {
        throw std::runtime_error("Blockanzahl passt nicht: Checkpoint hat "
            + std::to_string(savedBlocks) + ", Modell hat "
            + std::to_string(numberOfBlocks) + ".");
    }
    bool matches = parseCount(metadata, "vocab") == static_cast<std::uint64_t>(vocabularyCount)
        && parseCount(metadata, "width") == static_cast<std::uint64_t>(modelSize)
        && parseCount(metadata, "hidden") == static_cast<std::uint64_t>(hiddenSize)
        && parseCount(metadata, "maxLength") == static_cast<std::uint64_t>(maximumLength);
    if (!matches) {
        throw std::runtime_error("Modellkonfiguration passt nicht.");
    }
}

Tensor LanguageModel::validCheckpointTensor(const TensorMap& tensors,
                                            const std::string& name,
                                            const mx::Shape& expectedShape,
                                            bool mustBeNonnegative) {
    const Tensor& tensor = tensors.at(name);
    if (tensor.shape() != expectedShape || tensor.dtype() != mx::float32) {
        throw std::runtime_error("Tensorform passt nicht: " + name);
    }

    auto valid = mx::all(mx::isfinite(tensor));
    if (mustBeNonnegative) {
        auto nonnegative = mx::all(mx::greater_equal(tensor, Tensor(0.0f)));
        valid = mx::logical_and(valid, nonnegative);
    }
    return valid;
}

LanguageModel::LanguageModel(std::size_t vocabularySize, std::size_t modelSize,
                             std::size_t hiddenSize, std::size_t maxSequenceLength,
                             Device device, std::size_t blockCount, std::size_t heads)
    : vocabularyCount(dimension(vocabularySize)),
      modelSize(dimension(modelSize)),
      hiddenSize(dimension(hiddenSize)),
      maximumLength(dimension(maxSequenceLength)),
      numberOfBlocks(dimension(blockCount)),
      numberOfHeads(dimension(heads)),
      device(device),
      embedding(vocabularySize, modelSize, device),
      finalNorm(modelSize, "finalNorm", device),
      outputWeights("output/weights",
                    normal({this->modelSize, vocabularyCount},
                           std::sqrt(1.0f / this->modelSize), device),
                    true, device),
      outputBias("output/bias",
                 mx::zeros({vocabularyCount}, mx::float32, device),
                 false, device) {
    blocks.reserve(numberOfBlocks);
    for (int i = 0; i < numberOfBlocks; ++i) {
        blocks.emplace_back(modelSize, hiddenSize, device, blockName(i), heads);
    }
}

int LanguageModel::vocabularySize() const { return vocabularyCount; }

int LanguageModel::contextSize() const { return maximumLength; }

Device LanguageModel::getDevice() const { return device; }

std::size_t LanguageModel::blockCount() const { return blocks.size(); }

std::size_t LanguageModel::parameterCount() {
    std::size_t count = 0;
    for (Parameter* parameter : parameters()) {
        count += parameter->value.size();
    }
    return count;
}

std::vector<Parameter*> LanguageModel::parameters() {
    // Stabile Reihenfolge fuer Checkpoints und den kompilierten Trainingsschritt.
    std::vector<Parameter*> result{&embedding.weights};
    for (TransformerBlock& block : blocks) {
        append(result, block.parameters());
    }
    append(result, finalNorm.parameters());
    result.push_back(&outputWeights);
    result.push_back(&outputBias);
    return result;
}

void LanguageModel::zeroGrad() {
    for (Parameter* parameter : parameters()) {
        parameter->zeroGrad(device);
    }
}

Tensor LanguageModel::forward(const TokenSequence& tokenIds) {
    DeviceScope scope(device);
    auto batchOutput = forwardTensor(pack({tokenIds}));
    return mx::squeeze(batchOutput, 0);
}

Tensor LanguageModel::forwardBatch(const TokenBatch& tokenIds) {
    return forwardTensor(pack(tokenIds));
}

void LanguageModel::backward(const Tensor& outputGradient) {
    (void)backwardWithPrefix(outputGradient);
}

Tensor LanguageModel::backwardWithPrefix(const Tensor& outputGradient) {
    DeviceScope scope(device);
    if (!hasCache) {
        throw std::invalid_argument("LM-Gradient/Cache passt nicht.");
    }
    auto expectedShape = lastNormalizedOutput.shape();
    expectedShape.back() = vocabularyCount;
    if (outputGradient.shape() != expectedShape) {
        throw std::invalid_argument("LM-Gradient/Cache passt nicht.");
    }

    // FP16 schuetzt kleine Gradienten mit Loss Scaling. Vor AdamW wird
    // in FP32 zurueckskaliert; der gemeldete Loss wird nicht skaliert.
    float lossScale = precision == ComputePrecision::Float16 ? 128.0f : 1.0f;
    auto scaledGradient = outputGradient * Tensor(lossScale);
    auto normalizedRows = flattenRows(lastNormalizedOutput);
    auto outputGradientRows = flattenRows(scaledGradient);
    auto weightGradient = computeMatmul(lastTranspose(normalizedRows), outputGradientRows, precision);
    outputWeights.gradient = outputWeights.gradient + weightGradient;
    outputBias.gradient = outputBias.gradient + rowSum(scaledGradient);

    auto normalizedGradient = computeMatmul(scaledGradient, lastTranspose(outputWeights.value), precision);
    auto inputGradient = finalNorm.backward(normalizedGradient);

    for (auto block = blocks.rbegin(); block != blocks.rend(); ++block) {
        inputGradient = block->backward(inputGradient);
    }

    auto textGradient = lastPrefixLength == 0 ? inputGradient : mx::slice(inputGradient,
        {0, lastPrefixLength, 0}, {inputGradient.shape(0), inputGradient.shape(1), modelSize});
    embedding.backward(textGradient);
    auto prefixGradient = mx::slice(inputGradient, {0, 0, 0},
                                   {inputGradient.shape(0), lastPrefixLength, modelSize});
    if (lossScale != 1.0f) {
        for (Parameter* parameter : parameters()) {
            parameter->gradient = parameter->gradient / Tensor(lossScale);
        }
    }
    hasCache = false;
    return prefixGradient / Tensor(lossScale);
}

float LanguageModel::gradients(const TokenBatch& inputs, const TokenBatch& targets) {
    DeviceScope scope(device);
    Tensor loss = calculateGradients(inputs, targets);

    std::vector<Tensor> pendingResults{loss};
    for (Parameter* parameter : parameters()) {
        pendingResults.push_back(parameter->gradient);
    }
    mx::eval(pendingResults);

    float lossValue = loss.item<float>();
    if (!std::isfinite(lossValue)) {
        throw std::runtime_error("Loss ist NaN/Inf.");
    }
    return lossValue;
}

void LanguageModel::clearCache() {
    lastPrefixLength = 0;
    embedding.clearCache();
    for (auto& block : blocks) block.clearCache();
    finalNorm.clearCache();
    lastNormalizedOutput = Tensor(0.0f);
    hasCache = false;
}

void LanguageModel::bindTokenizer(const Tokenizer& tokenizer) {
    if (tokenizer.size() != static_cast<std::size_t>(vocabularyCount)) {
        throw std::invalid_argument("Tokenizer-Vokabular passt nicht zur Modellgroesse.");
    }
    auto fingerprint = tokenizer.fingerprint();
    if (!tokenizerId.empty() && tokenizerId != fingerprint) {
        throw std::logic_error("Modell ist bereits an einen anderen Tokenizer gebunden.");
    }
    tokenizerId = std::move(fingerprint);
}

const std::string& LanguageModel::tokenizerFingerprint() const { return tokenizerId; }

void LanguageModel::setComputeOptions(ComputePrecision selectedPrecision, bool fastAttention) {
    (void)computeDtype(selectedPrecision);
    if (device == Device::cpu && selectedPrecision != ComputePrecision::Float32) {
        throw std::invalid_argument("Mixed Precision ist fuer den GPU-Pfad vorgesehen.");
    }
    precision = selectedPrecision;
    fastAttentionEnabled = fastAttention && device == Device::gpu;
    for (auto& block : blocks) block.setComputeOptions(precision, fastAttentionEnabled);
    compiledTraining = {};
    compiledGradients = {};
    clearCache();
}

ComputePrecision LanguageModel::computePrecision() const { return precision; }
bool LanguageModel::usesFastAttention() const { return fastAttentionEnabled; }

void LanguageModel::setCompiledTraining(bool enabled) {
    compiledTrainingEnabled = enabled;
    if (!enabled) { compiledTraining = {}; compiledGradients = {}; }
}

bool LanguageModel::usesCompiledTraining() const {
    return compiledTrainingEnabled && device == Device::gpu;
}

LanguageModel::TrainingFunction LanguageModel::createCompiledTraining() const {
    // Nur die Architektur behalten. Weder this noch alte Gewichte/Caches
    // duerfen als versteckte Konstanten in den Graphen gelangen.
    LanguageModel prototype = *this;
    prototype.compiledTraining = {};
    prototype.compiledGradients = {};
    prototype.clearCache();
    for (Parameter* parameter : prototype.parameters()) {
        parameter->value = Tensor(0.0f);
        parameter->gradient = Tensor(0.0f);
        parameter->m = Tensor(0.0f);
        parameter->v = Tensor(0.0f);
    }

    return mx::compile([prototype = std::move(prototype)](const std::vector<Tensor>& input) {
        // Jede Aufzeichnung arbeitet auf einer lokalen Kopie. Nach dem
        // Aufzeichnen bleiben keine Platzhalter in einem Modell gespeichert.
        LanguageModel trace = prototype;
        DeviceScope scope(trace.device);
        auto parameters = trace.parameters();
        constexpr std::size_t parameterStart = 2 + AdamW::settingCount;
        std::vector<Tensor> decayFactors;
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            parameters[i]->value = input[parameterStart + 4 * i];
            parameters[i]->m = input[parameterStart + 4 * i + 1];
            parameters[i]->v = input[parameterStart + 4 * i + 2];
            decayFactors.push_back(input[parameterStart + 4 * i + 3]);
        }

        trace.zeroGrad();
        auto logits = trace.forwardTensor(input[0]);
        auto [loss, gradient] = trace.lossGradient(logits, input[1]);
        trace.backward(gradient);

        std::vector<Tensor> settings(input.begin() + 2, input.begin() + parameterStart);
        auto proposal = AdamW::proposeStep(parameters, settings, loss, trace.device, false,
                                           decayFactors);
        std::vector<Tensor> result{loss};
        result.insert(result.end(), proposal.begin(), proposal.end());
        for (Parameter* parameter : parameters) result.push_back(parameter->gradient);
        return result;
    });
}

float LanguageModel::trainCompiled(const TokenBatch& inputs, const TokenBatch& targets,
                                  AdamW& optimizer) {
    DeviceScope scope(device);
    auto inputIds = pack(inputs);
    auto targetIds = pack(targets);
    if (inputIds.shape() != targetIds.shape()) {
        throw std::invalid_argument("Eingabe/Ziel passt nicht.");
    }

    // Alle veraenderlichen Werte werden bei JEDEM Schritt uebergeben.
    auto settings = optimizer.stepSettings();
    auto modelParameters = parameters();
    std::vector<Tensor> arguments{inputIds, targetIds};
    arguments.insert(arguments.end(), settings.begin(), settings.end());
    for (Parameter* parameter : modelParameters) {
        arguments.push_back(parameter->value);
        arguments.push_back(parameter->m);
        arguments.push_back(parameter->v);
        arguments.push_back(parameter->decay ? settings[9] : Tensor(1.0f));
    }
    if (!compiledTraining) compiledTraining = createCompiledTraining();
    auto result = compiledTraining(arguments);

    std::size_t gradientStart = 2 + 3 * modelParameters.size();
    std::vector<Tensor> proposal(result.begin() + 1, result.begin() + gradientStart);
    optimizer.commitStep(modelParameters, proposal, result[0]);
    for (std::size_t i = 0; i < modelParameters.size(); ++i) {
        modelParameters[i]->gradient = result[gradientStart + i];
    }
    clearCache();
    return result[0].item<float>();
}

float LanguageModel::trainBatch(const TokenBatch& inputs, const TokenBatch& targets,
                                AdamW& optimizer) {
    if (usesCompiledTraining()) return trainCompiled(inputs, targets, optimizer);
    Tensor loss = calculateGradients(inputs, targets);
    optimizer.step(parameters(), device, loss);
    return loss.item<float>();
}

LanguageModel::TrainingFunction LanguageModel::createCompiledGradients() const {
    LanguageModel prototype = *this;
    prototype.compiledTraining = {};
    prototype.compiledGradients = {};
    prototype.clearCache();
    for (auto* p : prototype.parameters()) {
        p->value = Tensor(0.0f);
        p->gradient = Tensor(0.0f);
        p->m = Tensor(0.0f);
        p->v = Tensor(0.0f);
    }
    return mx::compile([prototype = std::move(prototype)](const std::vector<Tensor>& input) {
        LanguageModel trace = prototype;
        DeviceScope scope(trace.device);
        auto parameters = trace.parameters();
        for (std::size_t i = 0; i < parameters.size(); ++i) parameters[i]->value = input[2 + i];
        trace.zeroGrad();
        auto [loss, gradient] = trace.lossGradient(trace.forwardTensor(input[0]), input[1]);
        trace.backward(gradient);
        std::vector<Tensor> result{loss};
        for (auto* p : parameters) result.push_back(p->gradient);
        return result;
    });
}

std::optional<float> LanguageModel::trainAccumulated(
    const TokenBatch& inputs, const TokenBatch& targets, AdamW& optimizer,
    const std::function<std::size_t(std::size_t)>& nextSize,
    const std::function<void(double)>& completed) {
    DeviceScope scope(device);
    if (inputs.empty() || inputs.size() != targets.size())
        throw std::invalid_argument("Ungueltiger Gesamtbatch.");
    // Vor dem ersten Update alle Formen/IDs pruefen.
    if (pack(inputs).shape() != pack(targets).shape())
        throw std::invalid_argument("Eingabe/Ziel passt nicht.");
    auto parameters = this->parameters();
    std::vector<Tensor> sums;
    for (auto* p : parameters) sums.push_back(mx::zeros_like(p->value));
    double meanLoss = 0;
    std::size_t first = 0;
    while (first < inputs.size()) {
        std::size_t count = nextSize(inputs.size() - first);
        if (count == 0) { zeroGrad(); clearCache(); return std::nullopt; }
        count = std::min(count, inputs.size() - first);
        auto start = std::chrono::steady_clock::now();
        TokenBatch x(inputs.begin() + first, inputs.begin() + first + count);
        TokenBatch y(targets.begin() + first, targets.begin() + first + count);
        // Im Vollmodus den bestehenden fusionierten Trainingsschritt beibehalten.
        if (first == 0 && count == inputs.size()) {
            float loss = trainBatch(x, y, optimizer);
            completed(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            return loss;
        }
        std::vector<Tensor> result;
        if (usesCompiledTraining()) {
            std::vector<Tensor> arguments{pack(x), pack(y)};
            for (auto* p : parameters) arguments.push_back(p->value);
            if (!compiledGradients) compiledGradients = createCompiledGradients();
            result = compiledGradients(arguments);
        } else {
            result.push_back(calculateGradients(x, y));
            for (auto* p : parameters) result.push_back(p->gradient);
        }
        float fraction = static_cast<float>(count) / inputs.size();
        std::vector<Tensor> pending{result[0]};
        for (std::size_t i = 0; i < sums.size(); ++i) {
            sums[i] = sums[i] + result[i + 1] * Tensor(fraction);
            pending.push_back(sums[i]);
        }
        mx::eval(pending); // Keine wachsende, unberechnete Graphkette.
        float loss = result[0].item<float>();
        if (!std::isfinite(loss)) throw std::runtime_error("Mikrobatch-Loss ist NaN/Inf.");
        meanLoss += loss * static_cast<double>(count) / inputs.size();
        first += count;
        if (first == inputs.size()) {
            for (std::size_t i = 0; i < sums.size(); ++i) parameters[i]->gradient = sums[i];
            // Clipping, Weight Decay und Schrittzaehler nur EINMAL pro Gesamtbatch.
            optimizer.step(parameters, device, Tensor(static_cast<float>(meanLoss)));
        }
        clearCache();
        completed(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    return static_cast<float>(meanLoss);
}

float LanguageModel::train(const TokenSequence& inputs, const TokenSequence& targets,
                           AdamW& optimizer) {
    return trainBatch({inputs}, {targets}, optimizer);
}

float LanguageModel::evaluateBatch(const TokenBatch& inputs, const TokenBatch& targets) {
    DeviceScope scope(device);
    auto inputIds = pack(inputs);
    auto targetIds = pack(targets);
    if (inputIds.shape() != targetIds.shape()) {
        throw std::invalid_argument("Eingabe/Ziel passt nicht.");
    }

    auto logits = forwardTensor(inputIds);
    auto logProbabilities = logits - mx::logsumexp(logits, -1, true);
    auto correctLogProbabilities = mx::take_along_axis(
        logProbabilities, mx::expand_dims(targetIds, -1), -1
    );
    auto loss = -mx::mean(correctLogProbabilities);
    hasCache = false;

    float lossValue = loss.item<float>();
    if (!std::isfinite(lossValue)) {
        throw std::runtime_error("Loss ist NaN/Inf.");
    }
    return lossValue;
}

float LanguageModel::evaluateLoss(const TokenSequence& inputs, const TokenSequence& targets) {
    return evaluateBatch({inputs}, {targets});
}

void LanguageModel::save(const std::string& filename, const AdamW* optimizer,
                         const Metadata& extraMetadata) {
    if (vocabularyCount > 256 && tokenizerId.empty()) {
        throw std::logic_error("BPE-Modell braucht vor dem Speichern einen gebundenen Tokenizer.");
    }
    DeviceScope scope(device);
    auto modelParameters = parameters();
    evaluate(modelParameters, optimizer != nullptr);

    TensorMap tensors;
    Tensor allValid(true);
    for (Parameter* parameter : modelParameters) {
        tensors.emplace(parameter->name, parameter->value);
        allValid = mx::logical_and(allValid, mx::all(mx::isfinite(parameter->value)));

        if (optimizer != nullptr) {
            tensors.emplace("m/" + parameter->name, parameter->m);
            tensors.emplace("v/" + parameter->name, parameter->v);
            allValid = mx::logical_and(allValid, mx::all(mx::isfinite(parameter->m)));
            allValid = mx::logical_and(allValid, mx::all(mx::isfinite(parameter->v)));
        }
    }
    if (!allValid.item<bool>()) {
        throw std::runtime_error("Nichtendliche Parameter werden nicht gespeichert.");
    }

    Metadata metadata = checkpointMetadata(optimizer);
    for (const auto& [key, value] : extraMetadata) {
        if (key.rfind("background/", 0) != 0)
            throw std::invalid_argument("Zusaetzliche Metadaten brauchen background/-Praefix.");
        metadata.emplace(key, value);
    }
    std::filesystem::path destination(filename);
    if (destination.has_parent_path()) {
        std::filesystem::create_directories(destination.parent_path());
    }

    auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    auto temporaryFile = destination;
    temporaryFile += ".tmp-" + std::to_string(timestamp) + ".safetensors";
    try {
        mx::save_safetensors(temporaryFile.string(), tensors, metadata);
        std::filesystem::rename(temporaryFile, destination);
    } catch (...) {
        std::error_code ignoredError;
        std::filesystem::remove(temporaryFile, ignoredError);
        throw;
    }
}

void LanguageModel::load(const std::string& filename, AdamW* optimizer) {
    DeviceScope scope(device);
    auto [tensors, metadata] = mx::load_safetensors(filename, Device::cpu);
    checkArchitecture(metadata);

    bool hasOptimizer = metadata.at("optimizer") == "1";
    if (optimizer != nullptr && !hasOptimizer) {
        throw std::runtime_error("Checkpoint enthaelt keinen AdamW-Zustand.");
    }

    std::vector<std::pair<float, float>> blockEpsilons;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        blockEpsilons.emplace_back(readEpsilon(metadata, epsilonKey(i, 1)),
                                   readEpsilon(metadata, epsilonKey(i, 2)));
    }
    float epsilonFinal = readEpsilon(metadata, "epsFinal");

    AdamW restoredOptimizer;
    if (optimizer != nullptr) {
        restoredOptimizer.restore(metadata);
    }

    auto modelParameters = parameters();
    std::size_t tensorsPerParameter = hasOptimizer ? 3 : 1;
    if (tensors.size() != modelParameters.size() * tensorsPerParameter) {
        throw std::runtime_error("Checkpoint-Parameterzahl passt nicht.");
    }

    Tensor allValid(true);
    for (Parameter* parameter : modelParameters) {
        auto shape = parameter->value.shape();
        auto validValue = validCheckpointTensor(tensors, parameter->name, shape);
        allValid = mx::logical_and(allValid, validValue);
        if (hasOptimizer) {
            auto validMean = validCheckpointTensor(tensors, "m/" + parameter->name, shape);
            auto validSquareMean = validCheckpointTensor(tensors, "v/" + parameter->name, shape, true);
            allValid = mx::logical_and(allValid, validMean);
            allValid = mx::logical_and(allValid, validSquareMean);
        }
    }
    if (!allValid.item<bool>()) {
        throw std::runtime_error("Checkpoint enthaelt ungueltige Zahlen.");
    }

    for (Parameter* parameter : modelParameters) {
        parameter->value = tensors.at(parameter->name);
        parameter->resetState(device);
        if (optimizer != nullptr) {
            parameter->m = tensors.at("m/" + parameter->name);
            parameter->v = tensors.at("v/" + parameter->name);
        }
    }
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        blocks[i].norm1.setEpsilon(blockEpsilons[i].first);
        blocks[i].norm2.setEpsilon(blockEpsilons[i].second);
    }
    finalNorm.setEpsilon(epsilonFinal);
    if (optimizer != nullptr) {
        *optimizer = restoredOptimizer;
    }
    compiledTraining = {};
    compiledGradients = {};
    clearCache();
}

void LanguageModel::importCPU(const std::string&) {
    throw std::runtime_error("Altes CPU-Format passt nicht zur MHA/SwiGLU/RMSNorm/RoPE-Architektur.");
}
void LanguageModel::exportCPU(const std::string&) {
    throw std::runtime_error("Neue Architektur verwendet PHENEX_GPU_3-Safetensors.");
}

} // namespace phenex::gpu
