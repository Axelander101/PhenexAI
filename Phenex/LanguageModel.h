#pragma once

#include "Optimizer.h"

#include <cstddef>
#include <random>
#include <cmath>
#include <stdexcept>
#include <fstream>
#include <string>
#include <utility>

#include "TransformerBlock.h"
#include "Embedding.h"
#include "Serialization.h"

class LanguageModel {
private:
    std::size_t vocabularySize;
    std::size_t modelSize;
    std::size_t hiddenSize;
    std::size_t maxSequenceLength;

    Embedding embedding;
    matrix positions;

    TransformerBlok block;
    LayerNorm finalNorm;

    matrix outputWeights;
    std::vector<float> outputBias;

    matrix gradPositions;
    matrix gradOutputWeights;
    std::vector<float> gradOutputBias;
    
    
    std::vector<std::size_t> cachedIds;
    matrix cachedH;
    matrix cachedU;

    matrix gradEmbedding;
    bool hasCache = false;

public:
    void step(AdamW& optimizer) {
        optimizer.beginStep();
        embedding.applyAdamW(optimizer, gradEmbedding, "embedding");
        optimizer.update("positions", positions, gradPositions, true);
        optimizer.update("output/weights", outputWeights, gradOutputWeights, true);
        optimizer.update("output/bias", outputBias, gradOutputBias, false);
        block.step(optimizer, "block0");
        finalNorm.step(optimizer, "finalNorm");
        hasCache = false;
    }


    LanguageModel(std::size_t vocabularySize, std::size_t modelSize, std::size_t hiddenSize, std::size_t maxSequenceLength)
        : vocabularySize(vocabularySize), modelSize(modelSize), hiddenSize(hiddenSize), maxSequenceLength(maxSequenceLength),
          embedding(vocabularySize, modelSize), block(modelSize, hiddenSize), finalNorm(modelSize, 1e-5f){
        
        if (maxSequenceLength == 0) {
            throw std::invalid_argument(
                "MaxSequenceLength muss groesser als 0 sein."
            );
        }

        // Die anderen Groessen pruefen bereits die Unterbausteine.
        std::mt19937 generator(123);

        std::normal_distribution<float> positionDistribution(0.0f, 0.02f);

        std::normal_distribution<float> outputDistribution(0.0f,std::sqrt(1.0f / static_cast<float>(modelSize)));

        positions.assign(maxSequenceLength, std::vector<float>(modelSize));

        for (auto& row : positions) {
            for (float& value : row) {
                value = positionDistribution(generator);
            }
        }

        outputWeights.assign(modelSize,std::vector<float>(vocabularySize));

        for (auto& row : outputWeights) {
            for (float& value : row) {
                value = outputDistribution(generator);
            }
        }

        outputBias.assign(vocabularySize, 0.0f);

        gradPositions.assign(maxSequenceLength, std::vector<float>(modelSize, 0.0f));

        gradOutputWeights.assign(modelSize, std::vector<float>(vocabularySize, 0.0f));

        gradOutputBias.assign(vocabularySize, 0.0f);
        
        gradEmbedding.assign(vocabularySize, std::vector<float>(modelSize, 0.0f));
    }
    
    
    matrix forward(const std::vector<std::size_t>& ids){
        hasCache = false;
        
        if (ids.size() < 1){
            throw std::invalid_argument("Es muss mindestens ein Element in Ids geben");
        }
        
        if (ids.size() > maxSequenceLength){
            throw std::invalid_argument("Ids ist zu gross, mach entweder max sequence grösser oder input kleiner");
        }
        
        matrix x;
        
        for (std::size_t i = 0; i < ids.size(); ++i) {
            
            if (ids[i] >= vocabularySize){
                throw std::invalid_argument("Token Id ist zu gross");
            }
            
            const auto& tokenEmbedding = embedding.get(ids[i]);
            
            std::vector<float> tokenVector(modelSize);
            
            for (std::size_t j = 0; j < modelSize; ++j) {
                tokenVector[j] = tokenEmbedding[j] + positions[i][j];
            }
            
            x.push_back(tokenVector);
        }
        
        matrix h = block.forward(x);
        
        matrix u;
        
        for (std::size_t i=0; i< h.size(); ++i){
            std::vector<float> values = finalNorm.forward(h[i]);
            
            u.push_back(values);
        }
        
        matrix s;
        
        for (std::size_t i = 0; i < u.size(); ++i) {
            std::vector<float> values;
            
            for (std::size_t j = 0; j < vocabularySize; ++j) {
                float sum = outputBias[j];
                
                for (std::size_t k = 0; k < modelSize; ++k) {
                    sum += u[i][k] * outputWeights[k][j];
                }
                
                values.push_back(sum);
            }
            
            s.push_back(values);
        }
        
        
        cachedIds = ids;
        cachedH = h;
        cachedU = u;
        hasCache = true;
        
        return s;
    }
    
    
    
    void backward(const matrix& outputGradient) {
       
        if (!hasCache) {
            throw std::logic_error("Zuerst forward() aufrufen.");
        }

        if (outputGradient.size() != cachedIds.size()) {
            throw std::invalid_argument("Falsche Sequenzlaenge.");
        }

        for (const auto& row : outputGradient) {
            if (row.size() != vocabularySize) {
                throw std::invalid_argument("Falsche Gradientengroesse.");
            }
        }

        matrix gradU(cachedIds.size(), std::vector<float>(modelSize, 0.0f));

        for (std::size_t i = 0; i < cachedIds.size(); ++i) {
            for (std::size_t j = 0; j < vocabularySize; ++j) {
                float gradient = outputGradient[i][j];

                gradOutputBias[j] += gradient;

                for (std::size_t k = 0; k < modelSize; ++k) {
                    gradOutputWeights[k][j] += cachedU[i][k] * gradient;

                    gradU[i][k] += outputWeights[k][j] * gradient;
                }
            }
        }

        
        matrix gradH;

        for (std::size_t i = 0; i < cachedIds.size(); ++i) {
            finalNorm.forward(cachedH[i]);
            gradH.push_back(finalNorm.backward(gradU[i]));
        }

        matrix gradX = block.backward(gradH);

        
        for (std::size_t i = 0; i < cachedIds.size(); ++i) {
            for (std::size_t j = 0; j < modelSize; ++j) {
                gradEmbedding[cachedIds[i]][j] += gradX[i][j];
                gradPositions[i][j] += gradX[i][j];
            }
        }

        hasCache = false;
    }

    
    void zeroGrad() {
        for (auto& row : gradEmbedding) {
            std::fill(row.begin(), row.end(), 0.0f);
        }

        for (auto& row : gradPositions) {
            std::fill(row.begin(), row.end(), 0.0f);
        }

        for (auto& row : gradOutputWeights) {
            std::fill(row.begin(), row.end(), 0.0f);
        }

        std::fill(gradOutputBias.begin(), gradOutputBias.end(), 0.0f);

        block.zeroGrad();
        finalNorm.zeroGrad();
    }

    
    
    void step(float learningRate) {
        for (std::size_t i = 0; i < vocabularySize; ++i) {
            embedding.applyGradient(i, gradEmbedding[i], learningRate);
            outputBias[i] -= learningRate * gradOutputBias[i];
        }

        for (std::size_t i = 0; i < maxSequenceLength; ++i) {
            for (std::size_t j = 0; j < modelSize; ++j) {
                positions[i][j] -= learningRate * gradPositions[i][j];
            }
        }

        for (std::size_t i = 0; i < modelSize; ++i) {
            for (std::size_t j = 0; j < vocabularySize; ++j) {
                outputWeights[i][j] -= learningRate * gradOutputWeights[i][j];
            }
        }

        block.step(learningRate);
        finalNorm.step(learningRate);

        hasCache = false;
    }
    
    
    float train(const std::vector<std::size_t>& inputs, const std::vector<std::size_t>& targets, float learningRate, AdamW* optimizer = nullptr) {
        if (inputs.empty() || inputs.size() != targets.size()) {
            throw std::invalid_argument("Eingaben und Ziele passen nicht.");
        }

        for (std::size_t target : targets) {
            if (target >= vocabularySize) {
                throw std::invalid_argument("Ungueltige Ziel-ID.");
            }
        }

        zeroGrad();

        matrix logits = forward(inputs);
        matrix gradient = logits;

        float loss = 0.0f;
        float count = static_cast<float>(inputs.size());

        for (std::size_t i = 0; i < logits.size(); ++i) {
            float maximum = *std::max_element(
                logits[i].begin(), logits[i].end()
            );

            float sum = 0.0f;

            for (std::size_t j = 0; j < vocabularySize; ++j) {
                gradient[i][j] = std::exp(logits[i][j] - maximum);
                sum += gradient[i][j];
            }

            loss += std::log(sum) + (maximum - logits[i][targets[i]]);

            for (float& value : gradient[i]) {
                value /= sum;
            }

            gradient[i][targets[i]] -= 1.0f;

            for (float& value : gradient[i]) {
                value /= count;
            }
        }

        backward(gradient);
        if (optimizer != nullptr) {
            step(*optimizer);
        } else {
            step(learningRate);
        }

        return loss / count;
    }
    
    
    
    void save(const std::string& path) const {
        std::ofstream file(path);

        if (!file) {
            throw std::runtime_error("Modelldatei konnte nicht erstellt werden.");
        }

        // Formatversion und Architektur
        file << "PHENEX_LM_1\n";

        file << vocabularySize << ' '
             << modelSize << ' '
             << hiddenSize << ' '
             << maxSequenceLength << '\n';

        // Alle Modellparameter
        embedding.save(file);
        Serialization::write(file, positions);

        block.save(file);
        finalNorm.save(file);

        Serialization::write(file, outputWeights);
        Serialization::write(file, outputBias);

        file.close();

        if (!file) {
            throw std::runtime_error("Fehler beim Speichern des Modells.");
        }
    }

    void load(const std::string& path) {
        std::ifstream file(path);

        if (!file) {
            throw std::runtime_error("Modelldatei konnte nicht geoeffnet werden.");
        }

        std::string version;
        std::size_t savedVocabulary = 0;
        std::size_t savedModelSize = 0;
        std::size_t savedHiddenSize = 0;
        std::size_t savedMaxLength = 0;

        if (!(file >> version
                   >> savedVocabulary
                   >> savedModelSize
                   >> savedHiddenSize
                   >> savedMaxLength)
            || version != "PHENEX_LM_1") {
            throw std::runtime_error("Ungueltige Modelldatei.");
        }

        if (savedVocabulary != vocabularySize
            || savedModelSize != modelSize
            || savedHiddenSize != hiddenSize
            || savedMaxLength != maxSequenceLength) {
            throw std::runtime_error("Modellkonfiguration passt nicht.");
        }

        // Erst eine Kopie laden: Bei einem Lesefehler bleibt
        // das bisherige Modell unveraendert.
        LanguageModel loaded = *this;

        loaded.embedding.load(file);
        Serialization::read(file, loaded.positions);

        loaded.block.load(file);
        loaded.finalNorm.load(file);

        Serialization::read(file, loaded.outputWeights);
        Serialization::read(file, loaded.outputBias);

        loaded.zeroGrad();
        loaded.hasCache = false;
        loaded.cachedIds.clear();
        loaded.cachedH.clear();
        loaded.cachedU.clear();

        *this = std::move(loaded);
    }
    
    
    float evaluateLoss(const std::vector<std::size_t>& inputs, const std::vector<std::size_t>& targets) {
        
        if (inputs.empty() || inputs.size() != targets.size()) {
            throw std::invalid_argument("Eingaben und Ziele passen nicht.");
        }

        for (std::size_t target : targets) {
            if (target >= vocabularySize) {
                throw std::invalid_argument("Ungueltige Ziel-ID.");
            }
        }

        auto logits = forward(inputs);
        double loss = 0.0;

        for (std::size_t t = 0; t < logits.size(); ++t) {
            float maximum = *std::max_element(logits[t].begin(), logits[t].end());

            double sum = 0.0;

            for (float value : logits[t]) {
                sum += std::exp(static_cast<double>(value) - static_cast<double>(maximum));
            }

            loss += std::log(sum) + static_cast<double>(maximum) - static_cast<double>(logits[t][targets[t]]);
        }

        hasCache = false;

        return static_cast<float>(loss / static_cast<double>(inputs.size()));
    }
};
