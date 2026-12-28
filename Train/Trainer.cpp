#include "Trainer.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include "Dataset.h"
#include "LanguageModel.h"
#include "Optimizer.h"

namespace phenex::gpu {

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
    double totalLoss = 0.0;
    std::size_t exampleCount = 0;
    std::uint64_t targetBytes = 0;
    std::size_t first = 0;

    while (first < validation.size()) {
        Batch batch = validation.validationBatch(first, batchSize);
        float loss = model.evaluateBatch(batch.inputs, batch.targets);

        totalLoss += loss * static_cast<double>(batch.inputs.size());
        exampleCount += batch.inputs.size();
        targetBytes += validation.bytesInTargets(batch);
        first += batch.inputs.size();
    }

    validationBPB = totalLoss * validation.sequenceLength() / (std::log(2.0) * targetBytes);
    return totalLoss / exampleCount;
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

        while (examplesSeen < training.size()) {
            std::size_t remaining = training.size() - examplesSeen;
            std::size_t currentBatchSize = std::min(batchSize, remaining);
            Batch batch = training.randomBatch(currentBatchSize);

            updateLearningRate();
            float loss = model.trainBatch(batch.inputs, batch.targets, optimizer);
            totalLoss += loss * static_cast<double>(currentBatchSize);
            examplesSeen += currentBatchSize;
            ++batchNumber;

            if (batchNumber % 100 == 0 || examplesSeen == training.size()) {
                std::cout << "Epoche " << epoch
                          << " | Fenster " << examplesSeen << "/" << training.size()
                          << " | Training: " << totalLoss / examplesSeen
                          << " | Lernrate: " << optimizer.getLearningRate()
                          << std::endl;
            }

            bool evaluationDue = evaluationEvery > 0
                && batchNumber % evaluationEvery == 0;
            if (evaluationDue && examplesSeen < training.size()) {
                validateAndSave(checkpoint, bestLoss);
            }
        }

        validateAndSave(checkpoint, bestLoss);
    }

    model.load(checkpoint, &optimizer);
    updateLearningRate();
}

} // namespace phenex::gpu
