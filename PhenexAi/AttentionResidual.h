#pragma once

#include "Attention.h"
#include "Matrix.h"
#include "LayerNorm.h"

class AttentionResidual {
private:
    Attention attention;
    
    LayerNorm norm;

public:
    explicit AttentionResidual(std::size_t embeddingSize)
        : attention(embeddingSize), norm(embeddingSize) {}

    matrix forward(const matrix& input) {
        matrix normalized = norm.forward(input);
        matrix attentionOutput = attention.forward(normalized);

        return add(input, attentionOutput);
    }

    matrix backward(const matrix& outputGradient, float learningRate) {
        matrix normalizedGradient = attention.backward(outputGradient, learningRate);

        matrix throughNorm = norm.backward(normalizedGradient, learningRate);

        return add(outputGradient, throughNorm);
    }
};
