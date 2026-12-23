#include <exception>
#include <iostream>
#include <string>

#include "Tokenizer.h"
#include "LanguageModel.h"
#include "Generation.h"
#include "Optimizer.h"
#include "Trainer.h"
#include "Dataset.h"

int main() {
    try {
        constexpr bool shouldTrain = true;
        constexpr bool continueTraining = false;

        constexpr std::size_t epochs = 5;
        constexpr std::size_t modelSize = 64;
        constexpr std::size_t hiddenSize = 256;
        constexpr std::size_t contextSize = 128;

        const std::string modelPath = "Weights/phenex_64_adamw_best.txt";

        Tokenizer tokenizer;

        LanguageModel model(
            tokenizer.size(),
            modelSize,
            hiddenSize,
            contextSize
        );

        if (shouldTrain) {
            AdamW optimizer(0.0003);

            if (continueTraining) {
                model.load(modelPath);
                optimizer.load(modelPath + ".adamw");
            }

            Dataset training("Data/training.txt", tokenizer, contextSize);

            Dataset validation("Data/validation.txt", tokenizer, contextSize);

            Trainer trainer(
                model, training, validation, optimizer
            );

            trainer.fit(epochs, modelPath);

            std::cout << "Training beendet.\n";
            
        } else {
            model.load(modelPath);
        }

        std::cout << "\nGenerierter Text:\n"
                  << Generation::generate(
                         model,
                         tokenizer,
                         "Am nächsten Morgen",
                         100,
                         contextSize,
                         0.7f
                     )
                  << '\n';

    } catch (const std::exception& error) {
        std::cerr << "Fehler: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
