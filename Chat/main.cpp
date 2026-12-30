#include <cstddef>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../Train/Tokenizer.h"
#include "../Train/LanguageModel.h"
#include "../Train/Generation.h"

#ifndef PHENEX_PROJECT_DIR
#define PHENEX_PROJECT_DIR "."
#endif

int main() {
    try {
        using namespace phenex::gpu;

        constexpr std::size_t vocabularySize = 8192;
        constexpr std::size_t modelSize = 256;
        constexpr std::size_t hiddenSize = 1280;
        constexpr std::size_t contextSize = 256;
        constexpr std::size_t blockCount = 8;
        constexpr std::size_t headCount = 4;

        constexpr std::size_t newTokens = 150;
        constexpr float temperature = 0.7f;

        const std::filesystem::path projectRoot = PHENEX_PROJECT_DIR;

        const auto modelPath = projectRoot / "Weights" / "phenex_Vaocab8192_optimized.safetensors";

        const auto tokenizerPath = projectRoot / "Tokenizers" / "phenex_bpe8192.txt";

        if (!mx::is_available(Device::gpu)) {
            throw std::runtime_error("Keine MLX-GPU verfuegbar.");
        }

        
        Tokenizer tokenizer;
        tokenizer.load(tokenizerPath.string());

        if (tokenizer.size() != vocabularySize) {
            throw std::runtime_error(
                "Tokenizer muss 8192 Tokens haben."
            );
        }

        LanguageModel model(
            vocabularySize,
            modelSize,
            hiddenSize,
            contextSize,
            Device::gpu,
            blockCount,
            headCount
        );

        model.bindTokenizer(tokenizer);
        model.setComputeOptions(ComputePrecision::BFloat16, true);
        model.load(modelPath.string());

        std::cout << "Phenex geladen. Mit 'exit' beenden.\n";

        std::string frage;

        while (true) {
            std::cout << "\nDu: " << std::flush;

            if (!std::getline(std::cin, frage) || frage == "exit") {
                break;
            }

            if (frage.empty()) {
                continue;
            }

            const std::string prompt = "Frage: " + frage + "\nAntwort:";

            std::cout << "Phenex: " << std::flush;

            const std::string ergebnis = generate(
                model,
                tokenizer,
                prompt,
                newTokens,
                temperature
            );


            std::cout << ergebnis.substr(prompt.size()) << '\n';
        }

    } catch (const std::exception& error) {
        std::cerr << "Fehler: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
