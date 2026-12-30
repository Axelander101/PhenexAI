#pragma once

#include <filesystem>
#include <vector>

#include "LanguageModel.h"
#include "MultimodalDataset.h"
#include "VisionProjector.h"

namespace phenex::gpu {
class Tokenizer;

class MultimodalModel {
    LanguageModel& language;
    VisionProjector projector;
    int featureWidth;
    int projectorHidden;
    bool trainLanguage;
    std::pair<Tensor,Tensor> lossGradient(const Tensor& logits, const TokenBatch& targets,
                                         const std::vector<std::vector<float>>& mask, int prefixLength);
    float compute(const Tensor& features, const std::vector<const MultimodalExample*>& examples,
                  bool backward);
public:
    MultimodalModel(LanguageModel& language, std::size_t featureSize,
                    std::size_t hiddenSize = 512, bool trainLanguage = false);
    float trainFeatures(const Tensor& features, const std::vector<const MultimodalExample*>& examples,
                        AdamW& optimizer);
    float evaluateFeatures(const Tensor& features, const std::vector<const MultimodalExample*>& examples);
    std::string generateFeatures(const Tensor& features, const Tokenizer& tokenizer,
                                 const std::string& question, std::size_t maximumTokens = 100,
                                 float temperature = 0.4f,
                                 const std::function<bool()>& cancelled = {},
                                 const std::function<void(const std::string&)>& onToken = {});
    void save(const std::filesystem::path& folder, const AdamW& optimizer,
              const std::string& encoderFingerprint, const Metadata& trainingState = {});
    void load(const std::filesystem::path& folder, AdamW* optimizer,
              const std::string& encoderFingerprint);
    std::vector<Parameter*> trainableParameters();
};

}
