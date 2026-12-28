#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace phenex::gpu {

class LanguageModel;
class Dataset;
class AdamW;

class Trainer {
private:
    LanguageModel& model;
    Dataset& training;
    const Dataset& validation;
    AdamW& optimizer;
    std::size_t batchSize;
    double validationBPB = 0.0;

    bool scheduleEnabled = false;
    double maximumLearningRate = 0.0;
    double minimumLearningRate = 0.0;
    std::uint64_t warmupSteps = 0;
    std::uint64_t decaySteps = 1;

    void updateLearningRate();

    void validateAndSave(const std::string& checkpoint, double& bestLoss);

public:
    Trainer(LanguageModel& model, Dataset& training, const Dataset& validation,
            AdamW& optimizer, std::size_t batchSize = 8);

    // Kurz aufwaermen, danach linear absenken und beim Mindestwert bleiben.
    // Die Einstellungen beim Fortsetzen desselben Checkpoints beibehalten.
    void setLearningRateSchedule(double maximumRate, double minimumRate,
                                 std::uint64_t increaseSteps,
                                 std::uint64_t decreaseSteps);

    double validate();
    double validationBitsPerByte() const;

    void fit(std::size_t epochs, const std::string& checkpoint,
             std::size_t evaluationEvery = 500);
};

} // namespace phenex::gpu
