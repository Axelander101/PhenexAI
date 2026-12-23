#pragma once

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include "Optimizer.h"
#include "Dataset.h"
#include "LanguageModel.h"

class Trainer {
private:
    LanguageModel& model;
    Dataset& training;
    const Dataset& validation;

    float learningRate;
    AdamW* optimizer = nullptr;

    void saveCheckpoint(const std::string& path) const {
        model.save(path);
        if (optimizer != nullptr) optimizer->save(path + ".adamw");
    }

    void loadCheckpoint(const std::string& path) {
        model.load(path);
        if (optimizer != nullptr) optimizer->load(path + ".adamw");
    }

public:
    Trainer(LanguageModel& model, Dataset& training,const Dataset& validation, AdamW& optimizer)
        : Trainer(model, training, validation, optimizer.getLearningRate()) {
        this->optimizer = &optimizer;
    }

    Trainer(LanguageModel& model, Dataset& training, const Dataset& validation, float learningRate = 0.001f)
        : model(model), training(training), validation(validation), learningRate(learningRate){
        
            if (training.size() == 0 || validation.size() == 0) {
            throw std::invalid_argument("Datasets duerfen nicht leer sein.");
        }

        if (!std::isfinite(learningRate) || learningRate <= 0.0f) {
            throw std::invalid_argument("Ungueltige Lernrate.");
        }
    }

    double trainEpoch(std::size_t epoch) {
        training.resample();

        double totalLoss = 0.0;
        std::size_t totalTokens = 0;
        std::size_t steps = 0;

        for (const auto& example : training.getExamples()) {
            float loss = model.train(
                example.inputs,
                example.targets,
                learningRate,
                optimizer
            );

            if (!std::isfinite(loss)) {
                throw std::runtime_error(
                    "Trainingsfehler ist NaN oder Unendlich."
                );
            }

            totalLoss += static_cast<double>(loss) * static_cast<double>(example.targets.size());

            totalTokens += example.targets.size();
            ++steps;

            if (steps % 1000 == 0) {
                std::cout << "Epoche " << epoch
                          << " | Schritt " << steps
                          << "/" << training.size()
                          << " | Bisheriger Trainingsfehler: "
                          << totalLoss / static_cast<double>(totalTokens)
                          << std::endl;
            }
        }

        return totalLoss / static_cast<double>(totalTokens);
    }

    double validate() {
        double totalLoss = 0.0;
        std::size_t totalTokens = 0;

        for (const auto& example : validation.getExamples()) {
            float loss = model.evaluateLoss(
                example.inputs,
                example.targets
            );

            if (!std::isfinite(loss)) {
                throw std::runtime_error(
                    "Validierungsfehler ist NaN oder Unendlich."
                );
            }

            totalLoss += static_cast<double>(loss * static_cast<double>(example.targets.size()));

            totalTokens += example.targets.size();
        }

        return totalLoss / static_cast<double>(totalTokens);
    }

    void fit(std::size_t epochs, const std::string& bestModelPath) {
        if (epochs == 0) {
            throw std::invalid_argument("Mindestens eine Epoche erforderlich.");
        }

        std::filesystem::path path(bestModelPath);

        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path());
        }

        double bestLoss = validate();
        saveCheckpoint(bestModelPath);

        std::cout << "Validierung vor Training: "
                  << bestLoss << std::endl;

        for (std::size_t epoch = 1; epoch <= epochs; ++epoch) {
            double trainingLoss = trainEpoch(epoch);
            double validationLoss = validate();

            std::cout << "Epoche " << epoch
                      << " | Training: " << trainingLoss
                      << " | Validierung: " << validationLoss
                      << std::endl;

            if (validationLoss < bestLoss) {
                bestLoss = validationLoss;
                saveCheckpoint(bestModelPath);

                std::cout << "Bester Modellstand gespeichert."
                          << std::endl;
            }
        }

        loadCheckpoint(bestModelPath);
    }
};
