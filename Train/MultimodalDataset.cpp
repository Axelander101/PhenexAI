#include "MultimodalDataset.h"
#include "Tokenizer.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace phenex::gpu {
MultimodalDataset::MultimodalDataset(const std::filesystem::path& manifest,
    const Tokenizer& tokenizer, std::size_t maximumTextTokens, std::uint32_t seed)
    : generator(seed) {
    if (maximumTextTokens < 2) throw std::invalid_argument("Textkontext ist zu klein.");
    std::ifstream input(manifest);
    if (!input) throw std::runtime_error("Bild-Text-Manifest konnte nicht geoeffnet werden.");
    std::string line;
    std::size_t lineNumber = 0;
    auto base = std::filesystem::absolute(manifest).parent_path();
    while (std::getline(input, line)) {
        ++lineNumber;
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        try {
            auto record = nlohmann::json::parse(line);
            MultimodalExample example;
            example.image = record.at("image").get<std::string>();
            if (example.image.empty()) throw std::invalid_argument("Bildpfad ist leer.");
            if (example.image.is_relative()) example.image = base / example.image;
            if (!std::filesystem::is_regular_file(example.image)) throw std::invalid_argument("Bilddatei fehlt.");
            example.image = std::filesystem::canonical(example.image);
            example.question = record.value("question", std::string("Beschreibe das Bild."));
            example.answer = record.contains("answer") ? record.at("answer").get<std::string>()
                                                       : record.at("caption").get<std::string>();
            if (example.answer.empty()) throw std::invalid_argument("Antwort/Beschreibung ist leer.");
            auto question = tokenizer.encode(prompt(example.question));
            auto answer = tokenizer.encode(example.answer + "\n\n");
            auto combined = question;
            combined.insert(combined.end(), answer.begin(), answer.end());
            if (combined.size() - 1 > maximumTextTokens) { ++skipped; continue; }
            example.inputs.assign(combined.begin(), combined.end() - 1);
            example.targets.assign(combined.begin() + 1, combined.end());
            example.lossMask.assign(example.inputs.size(), 0.0f);
            std::fill(example.lossMask.begin() + question.size() - 1, example.lossMask.end(), 1.0f);
            examples.push_back(std::move(example));
        } catch (const std::exception& e) {
            throw std::runtime_error("Manifest-Zeile " + std::to_string(lineNumber) + ": " + e.what());
        }
    }
    if (!input.eof()) throw std::runtime_error("Bild-Text-Manifest konnte nicht vollstaendig gelesen werden.");
    if (examples.empty()) throw std::runtime_error("Keine passenden Bild-Text-Beispiele vorhanden.");
}
std::size_t MultimodalDataset::size() const { return examples.size(); }
std::size_t MultimodalDataset::skippedExamples() const { return skipped; }
const MultimodalExample& MultimodalDataset::get(std::size_t index) const { return examples.at(index); }
std::vector<std::size_t> MultimodalDataset::shuffledIndices() {
    std::vector<std::size_t> indices(examples.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), generator);
    return indices;
}
std::string MultimodalDataset::randomState() const {
    std::ostringstream stream; stream << generator; return stream.str();
}
void MultimodalDataset::restoreRandomState(const std::string& state) {
    std::istringstream stream(state); std::mt19937 restored;
    if (!(stream>>restored)) throw std::invalid_argument("Ungueltiger Zufallszustand.");
    generator=restored;
}
std::string MultimodalDataset::prompt(const std::string& question) {
    return "Frage: " + question + "\nAntwort: ";
}
}
