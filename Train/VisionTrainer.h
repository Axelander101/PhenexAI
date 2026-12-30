#pragma once

#include "MultimodalModel.h"
#include "VisionFeatureCache.h"

namespace phenex::gpu {
class VisionTrainer {
    MultimodalModel& model;
    MultimodalDataset& training;
    const MultimodalDataset& validation;
    VisionFeatureCache& features;
    AdamW& optimizer;
    TrainingControl& control;
    std::string encoderFingerprint;
    std::size_t batchSize;
public:
    VisionTrainer(MultimodalModel& model, MultimodalDataset& training,
                  const MultimodalDataset& validation, VisionFeatureCache& features,
                  AdamW& optimizer, TrainingControl& control,
                  std::string encoderFingerprint, std::size_t batchSize = 4);
    void fit(std::size_t epochs, const std::filesystem::path& output,
             const std::string& dataFingerprint);
};
}
