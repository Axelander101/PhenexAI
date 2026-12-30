#include "Trainer.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include "Dataset.h"
#include "LanguageModel.h"
#include "Optimizer.h"

namespace phenex::gpu {

void Trainer::mixWith(Dataset& programming, const Dataset& programmingValidation,
                      std::size_t programmingPercent) {
    if (programmingPercent < 1 || programmingPercent > 99
        || &programming == &training || &programmingValidation == &validation
        || programming.sequenceLength() != training.sequenceLength()
        || programmingValidation.sequenceLength() != training.sequenceLength())
        throw std::invalid_argument("Zwei getrennte Quellen mit gleichem Kontext und Anteil 1..99 erforderlich.");
    extraTraining = &programming;
    extraValidation = &programmingValidation;
    extraPercent = programmingPercent;
}

std::size_t Trainer::trainingSize() const {
    return training.size() + (extraTraining ? extraTraining->size() : 0);
}

Batch Trainer::trainingBatch(std::size_t count, std::size_t offset) {
    if (!extraTraining) return training.randomBatch(count);
    auto extraBefore = (offset / 100) * extraPercent + (offset % 100) * extraPercent / 100;
    auto end = offset + count;
    auto extraAfter = (end / 100) * extraPercent + (end % 100) * extraPercent / 100;
    auto extraCount = extraAfter - extraBefore;
    Batch primary, secondary, mixed;
    if (count > extraCount) primary = training.randomBatch(count - extraCount);
    if (extraCount) secondary = extraTraining->randomBatch(extraCount);
    std::size_t a = 0, b = 0;
    mixed.inputs.reserve(count);
    mixed.targets.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        bool useExtra = (i + 1) * extraCount / count > i * extraCount / count;
        auto& source = useExtra ? secondary : primary;
        auto index = useExtra ? b++ : a++;
        mixed.inputs.push_back(std::move(source.inputs[index]));
        mixed.targets.push_back(std::move(source.targets[index]));
    }
    return mixed;
}

void Trainer::updateLearningRate() {
    if (!scheduleEnabled) return;

    std::uint64_t completedSteps = optimizer.stepCount();
    double rate;
    if (completedSteps < warmupSteps) {
        double progress = static_cast<double>(completedSteps) / warmupSteps;
        rate = minimumLearningRate
             + progress * (maximumLearningRate - minimumLearningRate);
    } else {
        double progress = std::min(1.0,
            static_cast<double>(completedSteps - warmupSteps) / decaySteps);
        rate = maximumLearningRate
             + progress * (minimumLearningRate - maximumLearningRate);
    }
    optimizer.setLearningRate(rate);
}

void Trainer::validateAndSave(const std::string& checkpoint, double& bestLoss) {
    double currentLoss = validate();
    std::cout << "Validierung: " << currentLoss << " | Bits/Byte: " << validationBPB << std::endl;

    if (currentLoss < bestLoss) {
        bestLoss = currentLoss;
        model.save(checkpoint, &optimizer);
        std::cout << "Bester Checkpoint gespeichert (inkl. AdamW)." << std::endl;
    }
}

Trainer::Trainer(LanguageModel& model, Dataset& training, const Dataset& validation,
                 AdamW& optimizer, std::size_t batchSize)
    : model(model),
      training(training),
      validation(validation),
      optimizer(optimizer),
      batchSize(batchSize) {
    auto maximumLength = static_cast<std::size_t>(model.contextSize());
    if (batchSize == 0 || training.sequenceLength() > maximumLength
        || validation.sequenceLength() > maximumLength) {
        throw std::invalid_argument("Batch/Kontextgroesse passt nicht.");
    }
}

void Trainer::setLearningRateSchedule(double maximumRate, double minimumRate,
                                      std::uint64_t increaseSteps,
                                      std::uint64_t decreaseSteps) {
    if (decreaseSteps == 0 || minimumRate > maximumRate) {
        throw std::invalid_argument("Ungueltiger Lernratenplan.");
    }
    // Erst alle Werte pruefen; der vorhandene AdamW-Zustand bleibt erhalten.
    AdamW checked = optimizer;
    checked.setLearningRate(maximumRate);
    checked.setLearningRate(minimumRate);

    maximumLearningRate = maximumRate;
    minimumLearningRate = minimumRate;
    warmupSteps = increaseSteps;
    decaySteps = decreaseSteps;
    scheduleEnabled = true;
    updateLearningRate();
}

double Trainer::validate() {
    auto evaluate = [&](const Dataset& data) {
        double sum = 0;
        std::size_t examples = 0;
        std::uint64_t bytes = 0;
        while (examples < data.size()) {
            auto batch = data.validationBatch(examples, batchSize);
            sum += model.evaluateBatch(batch.inputs, batch.targets) * batch.inputs.size();
            examples += batch.inputs.size();
            bytes += data.bytesInTargets(batch);
        }
        return std::pair(sum / examples, sum * data.sequenceLength() / (std::log(2.0) * bytes));
    };
    auto primary = evaluate(validation);
    validationBPB = primary.second;
    if (!extraValidation) return primary.first;
    auto secondary = evaluate(*extraValidation);
    double weight = extraPercent / 100.0;
    std::cout << "Validierung Sprache: " << primary.first << " | Programmieren: " << secondary.first << std::endl;
    validationBPB = (1 - weight) * primary.second + weight * secondary.second;
    return (1 - weight) * primary.first + weight * secondary.first;
}

double Trainer::validationBitsPerByte() const { return validationBPB; }

void Trainer::fit(std::size_t epochs, const std::string& checkpoint,
                  std::size_t evaluationEvery) {
    if (epochs == 0) {
        throw std::invalid_argument("Mindestens eine Epoche erforderlich.");
    }

    updateLearningRate();
    double bestLoss = validate();
    model.save(checkpoint, &optimizer);
    std::cout << "Validierung vor Training: " << bestLoss << " | Bits/Byte: " << validationBPB << std::endl;

    for (std::size_t epoch = 1; epoch <= epochs; ++epoch) {
        double totalLoss = 0.0;
        std::size_t examplesSeen = 0;
        std::size_t batchNumber = 0;

        while (examplesSeen < trainingSize()) {
            std::size_t remaining = trainingSize() - examplesSeen;
            std::size_t currentBatchSize = std::min(batchSize, remaining);
            Batch batch = trainingBatch(currentBatchSize, (epoch - 1) * trainingSize() + examplesSeen);

            updateLearningRate();
            float loss = model.trainBatch(batch.inputs, batch.targets, optimizer);
            totalLoss += loss * static_cast<double>(currentBatchSize);
            examplesSeen += currentBatchSize;
            ++batchNumber;

            if (batchNumber % 100 == 0 || examplesSeen == trainingSize()) {
                std::cout << "Epoche " << epoch
                          << " | Fenster " << examplesSeen << "/" << trainingSize()
                          << " | Training: " << totalLoss / examplesSeen
                          << " | Lernrate: " << optimizer.getLearningRate()
                          << std::endl;
            }

            bool evaluationDue = evaluationEvery > 0
                && batchNumber % evaluationEvery == 0;
            if (evaluationDue && examplesSeen < trainingSize()) {
                validateAndSave(checkpoint, bestLoss);
            }
        }

        validateAndSave(checkpoint, bestLoss);
    }

    model.load(checkpoint, &optimizer);
    updateLearningRate();
}

} // namespace phenex::gpu
