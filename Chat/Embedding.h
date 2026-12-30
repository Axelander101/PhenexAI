#pragma once

#include "Optimizer.h"


#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>
#include <fstream>
#include <iomanip>
#include <limits>

#include "Serialization.h"

class Embedding {
    
private:
    std::vector<std::vector<float>> weights;

public:
    void applyAdamW(AdamW& optimizer,
                    const std::vector<std::vector<float>>& gradient,
                    const std::string& name) {
        optimizer.update(name, weights, gradient, true);
    }


    Embedding(std::size_t vocabularySize, std::size_t dimension) {
        if (vocabularySize == 0 || dimension == 0) {
            throw std::invalid_argument("Groessen muessen positiv sein.");
        }

        std::mt19937 generator(42);
        std::normal_distribution<float> distribution(0.0f, 0.02f);

        weights.resize(vocabularySize, std::vector<float>(dimension));

        for (auto& tokenVector : weights) {
            for (float& value : tokenVector) {
                value = distribution(generator);
            }
        }
    }

    const std::vector<float>& get(std::size_t tokenId) const {
        return weights.at(tokenId);
    }

    
    std::vector<std::vector<float>> forward(const std::vector<std::size_t>& tokenIds) const {
        std::vector<std::vector<float>> result;
        result.reserve(tokenIds.size());

        for (std::size_t id : tokenIds) {
            result.push_back(get(id));
        }

        return result;
    }
    
    void save(const std::string& path) const {
        std::ofstream file(path);

        if (!file) {
            throw std::runtime_error("Embedding-Datei konnte nicht erstellt werden");
        }

        file << std::setprecision(std::numeric_limits<float>::max_digits10);
        

        file << weights.size() << ' ' << weights.at(0).size() << '\n';

        for (const auto& row : weights) {
            for (float value : row) {
                file << value << ' ';
            }

            file << '\n';
        }

        if (!file) {
            throw std::runtime_error("Fehler beim Speichern der Embeddings");
        }
    }

    void load(const std::string& path) {
        std::ifstream file(path);

        if (!file) {
            throw std::runtime_error("Embedding-Datei konnte nicht geöffnet werden");
        }

        std::size_t rows;
        std::size_t columns;

        if (!(file >> rows >> columns)) {
            throw std::runtime_error("Ungültige Embedding-Datei");
        }

        if (rows != weights.size() || columns != weights.at(0).size()) {
            throw std::runtime_error("Die Embedding-Dimensionen passen nicht");
        }

        auto loadedWeights = weights;

        for (auto& row : loadedWeights) {
            for (float& value : row) {
                if (!(file >> value)) {
                    throw std::runtime_error("Embedding-Datei ist unvollständig");
                }
            }
        }

        weights = loadedWeights;
    }
    
    void applyGradient(std::size_t tokenId, const std::vector<float>& gradient, float learningRate) {
        auto& row = weights.at(tokenId);

        if (gradient.size() != row.size()) {
            throw std::invalid_argument("Falsche Embedding-Gradientengroesse.");
        }

        for (std::size_t i = 0; i < row.size(); ++i) {
            row[i] -= learningRate * gradient[i];
        }
    }
    
    
    void save(std::ostream& file) const {
        Serialization::write(file, weights);
    }

    void load(std::istream& file) {
        Serialization::read(file, weights);
    }
};
