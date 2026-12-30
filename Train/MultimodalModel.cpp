#include "MultimodalModel.h"
#include "Tokenizer.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>

namespace phenex::gpu {
namespace {
struct CheckpointLock {
    int descriptor;
    CheckpointLock(const std::filesystem::path& folder, int mode)
        : descriptor(open((folder/"checkpoint.lock").c_str(),O_CREAT|O_RDWR,0600)) {
        if (descriptor<0 || flock(descriptor,mode)) {
            if (descriptor>=0) close(descriptor);
            throw std::runtime_error("Bild-Checkpoint konnte nicht gesperrt werden.");
        }
    }
    ~CheckpointLock() { flock(descriptor,LOCK_UN); close(descriptor); }
};
}
MultimodalModel::MultimodalModel(LanguageModel& language, std::size_t featureSize,
    std::size_t hiddenSize, bool trainLanguage)
    : language(language), projector(featureSize, language.parameters().front()->value.shape(1),
          hiddenSize, language.getDevice()), featureWidth(dimension(featureSize)),
      projectorHidden(dimension(hiddenSize)), trainLanguage(trainLanguage) {
    projector.setComputePrecision(language.computePrecision());
    if (trainLanguage) for (auto* parameter : language.parameters()) parameter->resetState(language.getDevice());
}
std::pair<Tensor,Tensor> MultimodalModel::lossGradient(const Tensor& logits,
    const TokenBatch& targets, const std::vector<std::vector<float>>& masks, int prefixLength) {
    auto batch = logits.shape(0), tokens = logits.shape(1) - prefixLength, vocabulary = logits.shape(2);
    std::vector<std::uint32_t> flatTargets;
    std::vector<float> flatMask;
    for (std::size_t b = 0; b < targets.size(); ++b) {
        for (auto target : targets[b]) flatTargets.push_back(static_cast<std::uint32_t>(target));
        flatMask.insert(flatMask.end(), masks[b].begin(), masks[b].end());
    }
    Tensor targetIds(flatTargets.begin(), {batch,tokens}, mx::uint32);
    Tensor mask(flatMask.begin(), {batch,tokens}, mx::float32);
    auto text = mx::slice(logits,{0,prefixLength,0},{batch,prefixLength+tokens,vocabulary});
    auto logProbabilities = text - mx::logsumexp(text,-1,true);
    auto correct = mx::take_along_axis(logProbabilities,mx::expand_dims(targetIds,-1),-1);
    auto count = mx::sum(mask);
    auto loss = -mx::sum(mx::squeeze(correct,-1) * mask) / count;
    auto probabilities = mx::exp(logProbabilities);
    auto indices = mx::expand_dims(targetIds,-1);
    auto selected = mx::take_along_axis(probabilities,indices,-1);
    auto gradient = mx::put_along_axis(probabilities,indices,selected-Tensor(1.0f),-1)
                  * mx::expand_dims(mask,-1) / count;
    auto fullGradient = mx::concatenate({mx::zeros({batch,prefixLength,vocabulary},mx::float32,language.getDevice()),gradient},1);
    return {loss,fullGradient};
}
float MultimodalModel::compute(const Tensor& features,
    const std::vector<const MultimodalExample*>& examples, bool backward) {
    DeviceScope scope(language.getDevice());
    if (examples.empty() || features.ndim() != 3 || features.shape(0) != examples.size()
        || features.shape(2) != featureWidth) throw std::invalid_argument("Bildfeatures passen nicht zum Textbatch.");
    std::size_t tokens = 0;
    for (auto* example : examples) {
        if (!example || example->inputs.empty() || example->inputs.size() != example->targets.size()
            || example->lossMask.size() != example->inputs.size()) throw std::invalid_argument("Ungueltiges Bild-Text-Beispiel.");
        float count = 0;
        for (float value : example->lossMask) {
            if (value != 0 && value != 1) throw std::invalid_argument("Loss-Maske braucht 0 oder 1.");
            count += value;
        }
        if (count == 0) throw std::invalid_argument("Loss-Maske enthaelt keine Antwort.");
        for (auto target : example->targets)
            if (target >= static_cast<std::size_t>(language.vocabularySize())) throw std::invalid_argument("Ziel-ID ausserhalb des Vokabulars.");
        tokens = std::max(tokens,example->inputs.size());
    }
    TokenBatch inputs, targets;
    std::vector<std::vector<float>> masks;
    for (auto* example : examples) {
        inputs.push_back(example->inputs); inputs.back().resize(tokens,0);
        targets.push_back(example->targets); targets.back().resize(tokens,0);
        masks.push_back(example->lossMask); masks.back().resize(tokens,0);
    }
    if (backward) { language.zeroGrad(); projector.zeroGrad(); }
    auto prefix = projector.forward(features);
    auto logits = language.forwardWithPrefix(inputs,prefix);
    auto [loss,gradient] = lossGradient(logits,targets,masks,features.shape(1));
    if (backward) {
        auto prefixGradient = language.backwardWithPrefix(gradient);
        projector.backward(prefixGradient);
    }
    std::vector<Tensor> ready{loss};
    if (backward) for (auto* parameter : trainableParameters()) ready.push_back(parameter->gradient);
    mx::eval(ready);
    float result = loss.item<float>();
    if (!std::isfinite(result)) throw std::runtime_error("Bild-Text-Loss ist NaN/Inf.");
    return result;
}
std::vector<Parameter*> MultimodalModel::trainableParameters() {
    auto parameters = projector.parameters();
    if (trainLanguage) append(parameters,language.parameters());
    return parameters;
}
float MultimodalModel::trainFeatures(const Tensor& features,
    const std::vector<const MultimodalExample*>& examples, AdamW& optimizer) {
    float loss = compute(features,examples,true);
    optimizer.step(trainableParameters(),language.getDevice(),Tensor(loss));
    return loss;
}
float MultimodalModel::evaluateFeatures(const Tensor& features,
    const std::vector<const MultimodalExample*>& examples) { return compute(features,examples,false); }
std::string MultimodalModel::generateFeatures(const Tensor& features, const Tokenizer& tokenizer,
    const std::string& question, std::size_t maximumTokens, float temperature,
    const std::function<bool()>& cancelled, const std::function<void(const std::string&)>& onToken) {
    DeviceScope scope(language.getDevice());
    if (features.ndim() != 3 || features.shape(0) != 1 || features.shape(2) != featureWidth
        || maximumTokens > 2048 || !std::isfinite(temperature) || temperature < 0 || temperature > 2)
        throw std::invalid_argument("Ungueltige Bildgenerierung.");
    auto ids = tokenizer.encode(MultimodalDataset::prompt(question));
    int available = language.contextSize() - features.shape(1);
    if (ids.empty() || available < 1 || ids.size() > static_cast<std::size_t>(available))
        throw std::invalid_argument("Frage und Bild passen nicht in den Kontext.");
    auto prefix = projector.forward(features);
    mx::eval(prefix);
    TokenSequence generated;
    for (std::size_t i = 0; i < maximumTokens && (!cancelled || !cancelled()); ++i) {
        auto length = std::min(ids.size(),static_cast<std::size_t>(available));
        TokenSequence context(ids.end()-length,ids.end());
        auto logits = language.forwardWithPrefix({context},prefix);
        auto scores = mx::reshape(mx::slice(logits,{0,logits.shape(1)-1,0},
                                    {1,logits.shape(1),language.vocabularySize()}),{language.vocabularySize()});
        if (!finite(scores)) throw std::runtime_error("Bildmodell liefert NaN/Inf.");
        auto selected = temperature == 0 ? mx::argmax(scores)
            : mx::random::categorical(scores/Tensor(temperature),-1,std::nullopt,language.getDevice());
        auto id = selected.item<std::uint32_t>();
        ids.push_back(id); generated.push_back(id);
        if (onToken) onToken(tokenizer.decode({id}));
        auto text = tokenizer.decode(generated);
        if (text.ends_with("\n\n")) return text.substr(0,text.size()-2);
    }
    return tokenizer.decode(generated);
}
void MultimodalModel::save(const std::filesystem::path& folder, const AdamW& optimizer,
    const std::string& encoderFingerprint, const Metadata& trainingState) {
    DeviceScope scope(language.getDevice());
    std::filesystem::create_directories(folder);
    CheckpointLock lock(folder,LOCK_EX);
    auto suffix = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    auto languageFile = "language-"+suffix+".safetensors";
    auto projectorFile = "projector-"+suffix+".safetensors";
    auto manifest = folder / "model.json";
    nlohmann::json previous;
    if (std::filesystem::exists(manifest)) { std::ifstream input(manifest); input >> previous; }
    auto optimizerCopy = optimizer;
    language.save((folder/languageFile).string(),trainLanguage ? &optimizerCopy : nullptr);
    auto parameters = projector.parameters();
    evaluate(parameters,true);
    std::unordered_map<std::string,Tensor> tensors;
    for (auto* p : parameters) {
        if (!finite(p->value) || !finite(p->m) || !finite(p->v)) throw std::runtime_error("Projector enthaelt NaN/Inf.");
        tensors.emplace(p->name,p->value); tensors.emplace("m/"+p->name,p->m); tensors.emplace("v/"+p->name,p->v);
    }
    Metadata metadata = optimizer.metadata();
    metadata["format"] = "PHENEX_PROJECTOR_1";
    metadata["encoder"] = encoderFingerprint;
    mx::save_safetensors((folder/projectorFile).string(),tensors,metadata);
    nlohmann::json state{{"format","PHENEX_MULTIMODAL_1"},{"language",languageFile},{"projector",projectorFile},
        {"encoder",encoderFingerprint},{"features",featureWidth},{"projectorHidden",projectorHidden},{"trainLanguage",trainLanguage},{"training",trainingState}};
    auto temporary = manifest; temporary += ".tmp";
    { std::ofstream output(temporary); output << state.dump(2); output.close();
      if (!output) throw std::runtime_error("Bildmodell-Manifest konnte nicht geschrieben werden."); }
    std::filesystem::rename(temporary,manifest);
    for (auto key : {"language","projector"}) {
        if (previous.contains(key) && previous.at(key).is_string()) {
            std::filesystem::path old = previous.at(key).get<std::string>();
            if (old == old.filename() && old.extension() == ".safetensors"
                && old.string().starts_with(std::string(key)+"-") && old != state.at(key).get<std::string>()) {
                std::error_code ignored; std::filesystem::remove(folder/old,ignored);
            }
        }
    }
}
void MultimodalModel::load(const std::filesystem::path& folder, AdamW* optimizer,
    const std::string& encoderFingerprint) {
    DeviceScope scope(language.getDevice());
    CheckpointLock lock(folder,LOCK_SH);
    nlohmann::json state;
    { std::ifstream input(folder/"model.json"); if (!input) throw std::runtime_error("Bildmodell-Manifest fehlt."); input >> state; }
    if (state.at("format") != "PHENEX_MULTIMODAL_1" || state.at("encoder") != encoderFingerprint
        || state.at("features") != featureWidth || state.at("projectorHidden") != projectorHidden
        || (optimizer && state.at("trainLanguage") != trainLanguage)) throw std::runtime_error("Bildmodell-Konfiguration passt nicht.");
    std::filesystem::path projectorFile = state.at("projector").get<std::string>();
    std::filesystem::path languageFile = state.at("language").get<std::string>();
    if (projectorFile != projectorFile.filename() || languageFile != languageFile.filename())
        throw std::runtime_error("Ungueltige Bildmodell-Dateipfade.");
    auto [tensors,metadata] = mx::load_safetensors((folder/projectorFile).string(),Device::cpu);
    if (metadata.at("format") != "PHENEX_PROJECTOR_1" || metadata.at("encoder") != encoderFingerprint)
        throw std::runtime_error("Projector passt nicht zum Encoder.");
    AdamW restored; restored.restore(metadata);
    auto parameters = projector.parameters();
    if (tensors.size() != parameters.size()*3) throw std::runtime_error("Projector-Tensoren fehlen.");
    for (auto* p : parameters) {
        for (auto prefix : {"","m/","v/"}) {
            auto& tensor = tensors.at(std::string(prefix)+p->name);
            if (tensor.shape() != p->value.shape() || tensor.dtype() != mx::float32 || !finite(tensor))
                throw std::runtime_error("Ungueltiger Projector-Tensor.");
            if (std::string(prefix)=="v/" && mx::any(tensor<Tensor(0.0f)).item<bool>())
                throw std::runtime_error("Ungueltige AdamW-Varianz im Projector.");
        }
    }
    LanguageModel checked = language;
    AdamW languageOptimizer;
    bool savedLanguageTraining = state.at("trainLanguage").get<bool>();
    checked.load((folder/languageFile).string(),savedLanguageTraining ? &languageOptimizer : nullptr);
    if (savedLanguageTraining && languageOptimizer.metadata() != restored.metadata())
        throw std::runtime_error("Bildmodell-Dateien gehoeren nicht zum selben Schritt.");
    language = std::move(checked);
    for (auto* p : parameters) {
        p->value = tensors.at(p->name); p->m = tensors.at("m/"+p->name); p->v = tensors.at("v/"+p->name);
    }
    projector.clearCache();
    if (optimizer) *optimizer = restored;
    else for (auto* p : trainableParameters()) p->resetState(language.getDevice());
}
}
