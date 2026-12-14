#pragma once

#include "Embedding.h"
#include "PositionEmbedding.h"
#include "TransformerBlock.h"
#include "LayerNorm.h"
#include "OutputProjection.h"
#include "Network.h"
#include "MathUtils.h"

class LanguageModel {
private:
    Embedding tokenEmbedding;
    PositionEmbedding positionEmbedding;
    TransformerBlock block;
    LayerNorm finalNorm;
    OutputProjection projection;

public:
    LanguageModel(std::size_t vocabularySize, std::size_t maxSequenceLength,
                  std::size_t embeddingSize,std::size_t hiddenSize)
        
        : tokenEmbedding(vocabularySize, embeddingSize),
          positionEmbedding(maxSequenceLength, embeddingSize),
          block(embeddingSize, hiddenSize),
          finalNorm(embeddingSize),
          projection(embeddingSize, vocabularySize) {}
    
    
    matrix forward(const std::vector<std::size_t>& tokenIds) {
        matrix embedded = tokenEmbedding.encodeSequence(tokenIds);
        matrix positioned = positionEmbedding.forward(embedded);
        matrix transformed = block.forward(positioned);
        matrix normalized = finalNorm.forward(transformed);

        return projection.forward(normalized);
    }
    
    float loss(const matrix& logits, const std::vector<std::size_t>& targets) const {
        if (logits.size() == 0){
            throw std::invalid_argument("Logits dürfn nicht leer sein");
        }
        
        if (logits.size() != targets.size()) {
            throw std::invalid_argument("Jede Logit-Zeile braucht eine Ziel-ID");
        }
        
        matrix probabilitys = logits;
        
        for (std::size_t i=0; i < logits.size(); ++i){
            probabilitys[i] = softmax(logits[i]);
        }
        
        
        float totalLoss = 0.0f;

        for (std::size_t i = 0; i < probabilitys.size(); ++i) {
            float probability = probabilitys[i].at(targets[i]);

            probability = std::max(probability, 1e-7f);

            totalLoss -= std::log(probability);
        }

        return totalLoss / static_cast<float>(logits.size());
    }
    
    float train(const std::vector<std::size_t>& tokenIds, const std::vector<std::size_t>& targets, float learningRate){
        if (tokenIds.empty() || tokenIds.size() != targets.size()) {
            throw std::invalid_argument(
                "Eingaben und Ziele müssen gleich lang und nicht leer sein"
            );
        }

        matrix logits = forward(tokenIds);
        float currentLoss = loss(logits, targets);

        matrix logitsGradient;

        for (std::size_t row = 0; row < logits.size(); ++row) {
            auto gradient = softmax(logits[row]);
            
            gradient.at(targets[row]) -= 1.0f;

            for (float& value : gradient) {
                value /= static_cast<float>(logits.size());
            }

            logitsGradient.push_back(gradient);
        }
        
        matrix normalizedGradient = projection.backward(logitsGradient, learningRate);

        matrix transformedGradient = finalNorm.backward(normalizedGradient, learningRate);

        matrix positionedGradient = block.backward(transformedGradient, learningRate);

        matrix embeddingGradient = positionEmbedding.backward(positionedGradient, learningRate);
        
        std::vector<float> flatGradient;

        for (const auto& row : embeddingGradient) {
            flatGradient.insert(flatGradient.end(), row.begin(), row.end());
        }

        tokenEmbedding.backward(tokenIds, flatGradient, learningRate);

        return currentLoss;
    }
};
