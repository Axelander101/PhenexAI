#pragma once

#include <vector>
#include <random>
#include "Matrix.h"

class OutputProjection {

private:
    matrix weights;
    std::vector<float> bias;
    

    matrix cachedInput;
    
public:
    OutputProjection(std::size_t embeddingSize, std::size_t vocabularySize){
        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(-0.1f, 0.1f);
        
        bias = std::vector<float>(vocabularySize, 0.0f);
        
        for (std::size_t i=0; i < embeddingSize; ++i){
            std::vector<float> row;
            
            for (std::size_t j=0; j < vocabularySize; ++j){
                row.push_back(distribution(generator));
            }
            
            weights.push_back(row);
        }
    }
    
    
    matrix forward(const matrix& input){
        
        cachedInput = input;
        
        matrix values = multiply(input, weights);
        
        for (std::size_t i=0; i < values.size(); ++i){
            for (std::size_t j=0; j < values[i].size(); ++j){
                values[i][j] += bias[j];
            }
        }
        
        return values;
    }
    
    matrix backward(const matrix& outputGradient, float learningRate) {
        matrix dWeights = multiply(transpose(cachedInput), outputGradient);

        std::vector<float> dBias(bias.size(), 0.0f);

        for (std::size_t row = 0; row < outputGradient.size(); ++row) {
            for (std::size_t column = 0; column < outputGradient[row].size(); ++column) {

                dBias[column] += outputGradient[row][column];
            }
        }

        matrix dInput = multiply(outputGradient, transpose(weights));

        
        for (std::size_t row = 0; row < weights.size(); ++row) {
            for (std::size_t column = 0; column < weights[row].size(); ++column) {

                weights[row][column] -= learningRate * dWeights[row][column];
            }
        }

        for (std::size_t column = 0; column < bias.size(); ++column) {
            bias[column] -= learningRate * dBias[column];
        }
        
        return dInput;
    }
};

