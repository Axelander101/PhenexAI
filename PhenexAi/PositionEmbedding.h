#pragma once

#include <random>
#include <vector>
#include "Matrix.h"

class PositionEmbedding {
    
private:
    matrix weights;
    
    
public:
    
    PositionEmbedding (std::size_t maxSequenceLength, std::size_t embeddingSize){
        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(-0.1f, 0.1f);
        
        for (std::size_t i=0; i <maxSequenceLength; ++i){
            std::vector<float> values;
            for (std::size_t j=0; j < embeddingSize; ++j){
                float value = distribution(generator);
                values.push_back(value);
            }
            
            weights.push_back(values);
        }
    }
    
    matrix forward(const matrix& input) const{
        if (input.size() > weights.size()){
            throw std::invalid_argument("Der Input ist zu gross (PositionEmmbeding)");
        }
        
        matrix result = input;
        
        for (std::size_t i=0; i < input.size(); ++i){
            
            if (input[i].size() != weights[i].size()) {
                throw std::invalid_argument("Eingabe und Positionsvektor sind unterschiedlich lang (PositionEmmbeding)");
            }
            
            for (std::size_t j=0; j <input[i].size(); ++j){
                result[i][j] += weights[i][j];
            }
        }
        
        
        return result;
    }
    
    matrix backward(const matrix& outputGradient, float learningRate){
        if (outputGradient.size() > weights.size()){
            throw std::invalid_argument("Der Input ist zu gross (PositionEmmbeding)");
        }
        
        
        for (std::size_t i=0; i < outputGradient.size(); ++i){
            if (outputGradient[i].size() != weights[i].size()){
                throw std::invalid_argument("Eingabe und Positionsvektor sind unterschiedlich lang (PositionEmmbeding)");
            }
        }
        
        for (std::size_t i=0; i < outputGradient.size(); ++i){
    
            for (std::size_t j=0; j <outputGradient[i].size(); ++j){
                weights[i][j] -= learningRate * outputGradient[i][j];
            }
        }
        
        return outputGradient;
    }
};
