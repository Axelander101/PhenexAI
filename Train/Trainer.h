#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace phenex::gpu {

class LanguageModel;
class Dataset;
class AdamW;
class TrainingControl;
struct Batch;

class Trainer {
private:
    LanguageModel& model;
    Dataset& training;
    const Dataset& validation;
    AdamW& optimizer;
    std::size_t batchSize;
    double validationBPB = 0.0;
    Dataset* extraTraining = nullptr;
    const Dataset* extraValidation = nullptr;
    std::size_t extraPercent = 0;
    std::size_t trainingSize() const;
    Batch trainingBatch(std::size_t count, std::size_t offset);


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

    // epochs=0: bis zum Stop. Speichert den letzten Stand getrennt vom besten.
    void fitBackground(TrainingControl& control, const std::string& latest,
                       const std::string& best, const std::string& dataSignature,
                       const std::unordered_map<std::string, std::string>& savedProgress,
                       std::size_t epochs = 0, std::size_t evaluationEvery = 10000,
                       double saveEverySeconds = 300);

    void mixWith(Dataset& programming, const Dataset& programmingValidation,
                 std::size_t programmingPercent = 30);

    double validate();
    double validationBitsPerByte() const;

    void fit(std::size_t epochs, const std::string& checkpoint,
             std::size_t evaluationEvery = 500);
};

} // namespace phenex::gpu
