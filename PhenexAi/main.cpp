#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "Vocabulary.h"
#include "LanguageModel.h"

int main(int argc, char* argv[]) {
    
    try {
        const bool shouldTrain = false;
        const int epochs = 500;
        const float learningRate = 0.005f;
        const std::size_t sequenceLength = 16;

        const std::filesystem::path dataRoot =
            argc > 1
                ? std::filesystem::path(argv[1])
                : std::filesystem::current_path();

        const std::string modelPath = (dataRoot / "Weights" / "model.txt").string();

        const std::string trainingPath = (dataRoot / "PhenexAi" / "training.txt").string();

        const std::string embeddingPath = (dataRoot / "Weights" / "embedding.txt").string();

        // Vocabulary mit 97 ASCII-Zeichen erstellen.
        Vocabulary vocabulary;
        std::string allowedCharacters;

        for (int value = 32; value <= 126; ++value) {
            allowedCharacters.push_back(static_cast<char>(value));
        }

        allowedCharacters += '\n';
        allowedCharacters += '\t';

        vocabulary.build(allowedCharacters);

        // Gesamtes Sprachmodell erstellen.
        const std::size_t maxSequenceLength = 32;
        const std::size_t embeddingSize = 8;
        const std::size_t hiddenSize = 32;

        LanguageModel model(
            vocabulary.size(),
            maxSequenceLength,
            embeddingSize,
            hiddenSize
        );

        
        std::ifstream file(trainingPath);

        if (!file) {
            throw std::runtime_error("Trainingsdatei konnte nicht geöffnet werden");
        }

        std::string text;
        std::string line;

        while (std::getline(file, line)) {
            text += line;
            text += '\n';
        }

        auto inputTokens = vocabulary.encode(text);

        if (inputTokens.size() <= sequenceLength) {
            throw std::runtime_error("Der Trainingstext ist zu kurz");
        }
        

        
        std::vector<std::vector<std::size_t>> trainingInputs;
        std::vector<std::vector<std::size_t>> trainingTargets;

        for (std::size_t i = 0; i + sequenceLength < inputTokens.size(); ++i) {

            std::vector<std::size_t> input;
            std::vector<std::size_t> target;

            for (std::size_t j = 0; j < sequenceLength; ++j) {
                input.push_back(inputTokens[i + j]);
                target.push_back(inputTokens[i + j + 1]);
            }

            trainingInputs.push_back(input);
            trainingTargets.push_back(target);
        }
        

        if (trainingInputs.empty()) {
            throw std::invalid_argument("Keine Trainingsbeispiele vorhanden");
        }

        for (int epoch = 0; epoch < epochs; ++epoch) {
            for (std::size_t i = 0; i < trainingInputs.size(); ++i) {
                model.train(
                    trainingInputs[i],
                    trainingTargets[i],
                    learningRate
                );
            }

            // Nach der Epoche messen, ohne Gewichte zu verändern.
            if ((epoch + 1) % 100 == 0) {
                float totalLoss = 0.0f;

                for (std::size_t i = 0; i < trainingInputs.size(); ++i) {
                    auto logits = model.forward(trainingInputs[i]);

                    totalLoss += model.loss(logits, trainingTargets[i]);
                }

                std::cout << "Epoche " << epoch + 1
                          << ", Loss: "
                          << totalLoss / static_cast<float>(trainingInputs.size())
                          << '\n';
            }
        }
        
        
        std::string generated = "int ";
        const std::size_t contextLength = sequenceLength;
        const int newCharacters = 100;

        for (int step = 0; step < newCharacters; ++step) {
            // Nur die letzten contextLength Zeichen verwenden.
            std::string context = generated;

            if (context.size() > contextLength) {
                context = context.substr(context.size() - contextLength);
            }

            auto tokenIds = vocabulary.encode(context);
            matrix logits = model.forward(tokenIds);

            // Die letzte Position sagt das nächste Zeichen voraus.
            const auto& lastLogits = logits.back();

            auto best = std::max_element(
                lastLogits.begin(),
                lastLogits.end()
            );

            std::size_t predictedId =
                static_cast<std::size_t>(best - lastLogits.begin());

            generated += vocabulary.decode({predictedId});
        }

        std::cout << "Erzeugter Text: " << generated << '\n';
        

    } catch (const std::exception& error) {
        std::cerr << "Fehler: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
