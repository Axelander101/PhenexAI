#pragma once

#include "AttentionResidual.h"
#include "FeedForward.h"
#include "LayerNorm.h"

class TransformerBlock {
private:
    AttentionResidual attentionResidual;
    LayerNorm ffnNorm;
    FeedForward ffn;

public:
    TransformerBlock(std::size_t embeddingSize, std::size_t hiddenSize)
        : attentionResidual(embeddingSize),
          ffnNorm(embeddingSize),
          ffn(embeddingSize, hiddenSize) {}
    
    
    matrix forward(const matrix& input){
        matrix hidden = attentionResidual.forward(input);
        
        matrix normalized = ffnNorm.forward(hidden);
        
        matrix ffnOutput = ffn.forward(normalized);
        
        return add(hidden, ffnOutput);
    }
    
    matrix backward(const matrix& outputGradient, float learningRate) {
        matrix normalizedGradient = ffn.backward(outputGradient, learningRate);

        matrix throughNorm = ffnNorm.backward(normalizedGradient, learningRate);

        matrix hiddenGradient = add(outputGradient, throughNorm);

        return attentionResidual.backward(hiddenGradient, learningRate);
    }
};
