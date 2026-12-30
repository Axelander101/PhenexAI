#pragma once

#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "LanguageModel.h"

namespace phenex::gpu {
class Tokenizer;

struct MultimodalExample {
    std::filesystem::path image;
    std::string question;
    std::string answer;
    TokenSequence inputs;
    TokenSequence targets;
    std::vector<float> lossMask;
};

class MultimodalDataset {
    std::vector<MultimodalExample> examples;
    std::mt19937 generator;
    std::size_t skipped = 0;
public:
    MultimodalDataset(const std::filesystem::path& manifest, const Tokenizer& tokenizer,
                      std::size_t maximumTextTokens, std::uint32_t seed = 42);
    std::size_t size() const;
    std::size_t skippedExamples() const;
    const MultimodalExample& get(std::size_t index) const;
    std::vector<std::size_t> shuffledIndices();
    std::string randomState() const;
    void restoreRandomState(const std::string& state);
    static std::string prompt(const std::string& question);
};
}
