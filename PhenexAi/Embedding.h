#pragma once

#include <cstddef>
#include <random>
#include <vector>

#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <stdexcept>

class Embedding {
private:
    std::vector<std::vector<float>> weights;

public:
    Embedding(std::size_t vocabularySize, std::size_t embeddingSize) {
        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(-0.1f, 0.1f);

        for (std::size_t i = 0; i < vocabularySize; ++i) {
            std::vector<float> row;

            for (std::size_t j = 0; j < embeddingSize; ++j) {
                row.push_back(distribution(generator));
            }

            weights.push_back(row);
        }
    }
    
    
    std::vector<float> getEmbedding (std::size_t tokenId) const{
        return weights.at(tokenId);
    }
    
    
    std::vector<float> encodeContext(const std::vector<std::size_t>& tokenIds) const {
        std::vector<float> result;

        for (auto tokenId : tokenIds) {
            std::vector<float> values = getEmbedding(tokenId);

            result.insert(result.end(), values.begin(), values.end());
        }

        return result;
    }
    
    
    void update(std::size_t tokenId, const std::vector<float>& gradients, float learningRate) {
        
        std::vector<float>& row = weights.at(tokenId);

        if (row.size() != gradients.size()) {
            throw std::invalid_argument(
                "Row ist nicht gleich lang wie Gradients"
            );
        }

        for (std::size_t i = 0; i < gradients.size(); ++i) {
            row[i] -= learningRate * gradients[i];
        }
        
    }
    
    
    void backward(const std::vector<std::size_t>& tokenIds, const std::vector<float>& inputGradients,
                  float learningRate) {
        
        const std::size_t embeddingSize = weights.at(0).size();

        if (inputGradients.size() != tokenIds.size() * embeddingSize) {
            throw std::invalid_argument(
                "Die Anzahl der Eingabegradienten passt nicht zum Kontext"
            );
        }

        for (std::size_t position = 0; position < tokenIds.size(); ++position) {
            
            std::vector<float> gradients;

            for (std::size_t j = 0; j < embeddingSize; ++j) {
                gradients.push_back(
                    inputGradients[position * embeddingSize + j]
                );
            }

            update(tokenIds[position], gradients, learningRate);
        }
    }
    
    
    std::vector<std::vector<float>> encodeSequence(const std::vector<std::size_t>& tokenIds) const {
        std::vector<std::vector<float>> result;
        
        for (auto tokenId: tokenIds){
            result.push_back(getEmbedding(tokenId));
        }
        
        
        return result;
    }
    
    
    void save(const std::string& path) const {
        std::ofstream file(path);

        if (!file) {
            throw std::runtime_error("Embedding-Datei konnte nicht erstellt werden");
        }

        file << std::setprecision(std::numeric_limits<float>::max_digits10);

        // Dimensionen speichern.
        file << weights.size() << ' '
             << weights.at(0).size() << '\n';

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

        // Erst vollständig laden, danach die gespeicherten Werte ersetzen.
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
};

