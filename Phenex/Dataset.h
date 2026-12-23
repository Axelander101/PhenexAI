#pragma once

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "Tokenizer.h"

struct TrainingExample {
    std::vector<std::size_t> inputs;
    std::vector<std::size_t> targets;
};

class Dataset {
private:
    std::vector<TrainingExample> examples;
    std::mt19937 generator{42};

    std::vector<std::size_t> tokenIds;
    std::size_t windowSize = 0;
    
public:
    Dataset(const std::string& path, const Tokenizer& tokenizer, std::size_t sequenceLength) {
        
        if (sequenceLength == 0) {
            throw std::invalid_argument(
                "Sequenzlaenge muss positiv sein."
            );
        }

        std::ifstream file(path, std::ios::binary);

        if (!file) {
            throw std::runtime_error(
                "Textdatei konnte nicht geoeffnet werden: " + path
            );
        }

        std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

        if (file.bad()) {
            throw std::runtime_error("Fehler beim Lesen der Textdatei.");
        }

        auto ids = tokenizer.encode(text);
        
        tokenIds = ids;
        windowSize = sequenceLength;

        if (ids.size() <= sequenceLength) {
            throw std::runtime_error(
                "Text braucht mindestens Sequenzlaenge + 1 Tokens."
            );
        }

        for (std::size_t start = 0; sequenceLength < ids.size() - start; start += sequenceLength) {
            TrainingExample example;

            for (std::size_t i = 0; i < sequenceLength; ++i) {
                example.inputs.push_back(ids[start + i]);
                example.targets.push_back(ids[start + i + 1]);
            }

            examples.push_back(std::move(example));
        }
    }

    void shuffle() {
        std::shuffle(examples.begin(), examples.end(), generator);
    }

    const std::vector<TrainingExample>& getExamples() const {
        return examples;
    }

    std::size_t size() const {
        return examples.size();
    }
    
    void resample() {
        std::uniform_int_distribution<std::size_t> distribution(0, tokenIds.size() - windowSize - 1);

        for (auto& example : examples) {
            std::size_t start = distribution(generator);

            for (std::size_t i = 0; i < windowSize; ++i) {
                example.inputs[i] = tokenIds[start + i];
                example.targets[i] = tokenIds[start + i + 1];
            }
        }
    }
};
