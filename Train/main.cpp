#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <chrono>
#include <cstdint>

#include "Tokenizer.h"
#include "Dataset.h"
#include "LanguageModel.h"
#include "Optimizer.h"
#include "Trainer.h"
#include "Generation.h"

#ifndef PHENEX_PROJECT_DIR
#define PHENEX_PROJECT_DIR "."
#endif

int main() {
    try {
        constexpr bool shouldTrain = false;
        constexpr bool continueTraining = false;


        constexpr std::size_t epochs = 1;
        constexpr std::size_t vocabularySize = 8192;
        constexpr std::size_t modelSize = 256;
        constexpr std::size_t hiddenSize = 1280;
        constexpr std::size_t contextSize = 256;
        constexpr std::size_t blockCount = 8;
        constexpr std::size_t headCount = 4;
        constexpr std::size_t batchSize = 64;
        constexpr bool compileTrainingStep = true;
        constexpr auto computePrecision = phenex::gpu::ComputePrecision::BFloat16;
        constexpr bool useFastAttention = true;
        constexpr std::size_t validateEvery = 10000;
        constexpr double learningRate = 0.0002;
        constexpr double gradientClip = 1.0;

       
        
        constexpr bool useLearningRateSchedule = true;
        constexpr double minimumLearningRate = 0.00001;
        constexpr std::uint64_t warmupLearningRateSteps = 1000;
        constexpr std::uint64_t decayLearningRateSteps = 50000;

        
        const std::string startText = "Eine Universität ist";
        constexpr std::size_t newTokens = 500;
        constexpr float temperature = 0.7f;

        
        const std::filesystem::path projectRoot = PHENEX_PROJECT_DIR;
        const auto dataFolder = projectRoot / "Data";
        const auto modelPath = projectRoot / "Weights" / "phenex_Vaocab8192_optimized.safetensors";

        
        const auto tokenizerPath = projectRoot / "Tokenizers" / "phenex_bpe8192.txt";
        const auto tokenCacheFolder = dataFolder / "Tokenized";
        
        const auto runtimeStart = std::chrono::steady_clock::now();

        using namespace phenex::gpu;
        const Device device = Device::gpu;

        if (!mx::is_available(device)) {
            throw std::runtime_error("Keine MLX-GPU verfuegbar.");
        }

        bool modelExists = std::filesystem::exists(modelPath);
        if (shouldTrain && !continueTraining && modelExists) {
            throw std::runtime_error("BPE-Checkpoint existiert bereits. Fuer Fortsetzung continueTraining=true setzen.");
        }
        if ((!shouldTrain || continueTraining) && !modelExists) {
            throw std::runtime_error("BPE-Modell fehlt. Fuer neues Training shouldTrain=true und continueTraining=false setzen.");
        }

        Tokenizer tokenizer;
        if (std::filesystem::exists(tokenizerPath)) {
            tokenizer.load(tokenizerPath.string());
        } else {
            if (modelExists) throw std::runtime_error("Zum Checkpoint gehoerender BPE-Tokenizer fehlt.");
            std::cout << "Trainiere BPE-Tokenizer auf 32 MiB Stichprobe der Trainingsdatei.\n";
            tokenizer.trainFile((dataFolder / "training.txt").string(), vocabularySize,
                                32 * 1024 * 1024, [](std::size_t done, std::size_t total) {
                std::cout << "BPE-Vokabular: " << done << '/' << total << std::endl;
            });
            tokenizer.save(tokenizerPath.string());
        }
        if (tokenizer.size() != vocabularySize) throw std::runtime_error("BPE-Vokabular muss 4096 Tokens haben.");
        mx::random::seed(42);
        LanguageModel model(tokenizer.size(), modelSize, hiddenSize, contextSize, device, blockCount, headCount);
        model.bindTokenizer(tokenizer);
        model.setCompiledTraining(compileTrainingStep);
        model.setComputeOptions(computePrecision, useFastAttention);
        std::cout << "Vokabular: " << tokenizer.size() << " | Transformerbloecke: " << model.blockCount()
                  << " | Attention-Koepfe: " << headCount << " | Parameter: " << model.parameterCount() << '\n';

        std::cout << "Rechenpraezision: " << precisionName(model.computePrecision())
                  << " | MLX-Attention: " << (model.usesFastAttention() ? "an" : "aus") << '\n';

        if (shouldTrain) {
            AdamW optimizer(learningRate, 0.9, 0.999, 1e-8, 0.01, gradientClip);

            if (continueTraining) {
                model.load(modelPath.string(), &optimizer);
                if (!useLearningRateSchedule) {
                    optimizer.setLearningRate(learningRate);
                }
                std::cout << "GPU-Modell und AdamW-Zustand geladen.\n";
            } else {
                std::cout << "Neues BPE-GPU-Modell mit Zufallsgewichten.\n";
            }

            Dataset training((dataFolder / "training.txt").string(), tokenizer, contextSize,
                             (tokenCacheFolder / "training_bpe8192.bin").string());
            Dataset validation((dataFolder / "validation.txt").string(), tokenizer, contextSize,
                               (tokenCacheFolder / "validation_bpe8192.bin").string());
            std::cout << "Trainingstokens: " << training.tokenCount()
                      << " | Bytes/Token: " << static_cast<double>(training.sourceByteCount()) / training.tokenCount() << '\n';
            Trainer trainer(model, training, validation, optimizer, batchSize);
            if (useLearningRateSchedule) {
                trainer.setLearningRateSchedule(learningRate, minimumLearningRate,
                                                warmupLearningRateSteps,
                                                decayLearningRateSteps);
            }
            std::cout << "AdamW-Schritt: " << optimizer.stepCount()
                      << " | Lernrate beim Start: " << optimizer.getLearningRate() << '\n';
            trainer.fit(epochs, modelPath.string(), validateEvery);
            std::cout << "Training beendet; bester Stand geladen.\n";
        } else {
            model.load(modelPath.string());
            std::cout << "BPE-GPU-Modell geladen.\n";
        }

        std::cout << "\nGenerierter Text:\n"
                  << generate(model, tokenizer, startText, newTokens, temperature)
                  << std::endl;
        
        std::cout << '\n';
        
        const auto runtimeEnd = std::chrono::steady_clock::now();
        
        const auto duration = std::chrono::duration_cast<std::chrono::seconds>(runtimeEnd - runtimeStart);
        
        std::cout << "Zeit bis zum schluss in Sekunden: " << duration;
        
    } catch (const std::exception& error) {
        std::cerr << "Fehler: " << error.what() << std::endl;
        return 1;
    }
    return 0;
}
