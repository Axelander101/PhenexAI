#pragma once

#include <random>
#include <vector>
#include <algorithm>
#include "Matrix.h"


class FeedForward{
private:
    matrix w1;
    matrix w2;
    
    std::vector<float> b1;
    std::vector<float> b2;
    
    matrix cachedInput;
    matrix cachedHiddenRaw;
    matrix cachedHidden;
    
    
    matrix lastDW1;
    matrix lastDW2;
    std::vector<float> lastDB1;
    std::vector<float> lastDB2;
    
public:
    
    FeedForward(std::size_t embeddingSize, std::size_t hiddenSize){
        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(-0.1f, 0.1f);
        
        
        w1 = matrix(embeddingSize, std::vector<float>(hiddenSize));
        w2 = matrix(hiddenSize, std::vector<float>(embeddingSize));

        b1 = std::vector<float>(hiddenSize, 0.0f);
        b2 = std::vector<float>(embeddingSize, 0.0f);
        
        
        for (auto& row : w1) {
            for (float& value : row) {
                value = distribution(generator);
            }
        }

        for (auto& row : w2) {
            for (float& value : row) {
                value = distribution(generator);
            }
        }
        
    }
    
    matrix forward(const matrix& input){
        
        cachedInput = input;
        
        matrix hiddenraw = multiply(input, w1);
        
        matrix hidden = hiddenraw;
        
        for (std::size_t i=0; i < hiddenraw.size(); ++i){
            for (std::size_t j=0; j < hiddenraw[i].size(); ++j){
                hidden[i][j] = hiddenraw[i][j] + b1[j];
            }
        }
        
        cachedHiddenRaw = hiddenraw;
        
        for (auto& row : hidden){
            for (float& value : row){
                value = std::max(0.0f, value);
                
            }
        }
        
        cachedHidden = hidden;
        
        matrix output = multiply(hidden, w2);
        
        for (std::size_t i=0; i < output.size(); ++i){
            for (std::size_t j=0; j < output[i].size(); ++j){
                output[i][j] = output[i][j] + b2[j];
            }
        }
        
        
        return output;
    }
    
    
    
    matrix backward(const matrix& outputGradient, float learningRate) {
        matrix dW2 = multiply(transpose(cachedHidden), outputGradient);

        std::vector<float> db2(b2.size(), 0.0f);

        for (std::size_t row = 0; row < outputGradient.size(); ++row) {
            for (std::size_t column = 0; column < outputGradient[row].size();++column) {

                db2[column] += outputGradient[row][column];
            }
        }
        
        matrix dHidden = multiply(outputGradient, transpose(w2));

        matrix dHiddenRaw = dHidden;

        for (std::size_t row = 0; row < dHiddenRaw.size(); ++row) {
            for (std::size_t column = 0; column < dHiddenRaw[row].size();++column) {

                if (cachedHiddenRaw[row][column] <= 0.0f) {
                    dHiddenRaw[row][column] = 0.0f;
                }
            }
        }
        
        matrix dW1 = multiply(transpose(cachedInput), dHiddenRaw);

        std::vector<float> db1(b1.size(), 0.0f);

        for (std::size_t row = 0; row < dHiddenRaw.size(); ++row) {
            for (std::size_t column = 0; column < dHiddenRaw[row].size(); ++column) {

                db1[column] += dHiddenRaw[row][column];
            }
        }

        matrix dInput = multiply(dHiddenRaw, transpose(w1));
        
        
        lastDW1 = dW1;
        lastDW2 = dW2;
        lastDB1 = db1;
        lastDB2 = db2;
        
        
        
        for (std::size_t row = 0; row < w1.size(); ++row) {
            for (std::size_t column = 0; column < w1[row].size(); ++column) {
                w1[row][column] -= learningRate * dW1[row][column];
            }
        }

        for (std::size_t row = 0; row < w2.size(); ++row) {
            for (std::size_t column = 0; column < w2[row].size(); ++column) {
                w2[row][column] -= learningRate * dW2[row][column];
            }
        }

        for (std::size_t i = 0; i < b1.size(); ++i) {
            b1[i] -= learningRate * db1[i];
        }

        for (std::size_t i = 0; i < b2.size(); ++i) {
            b2[i] -= learningRate * db2[i];
        }
        
        
        
        return dInput;
    }
    
    
    void checkParameterGradients(const matrix& input, const matrix& outputGradient) {
        const float epsilon = 0.001f;

        auto evaluate = [&]() {
            matrix output = forward(input);
            float total = 0.0f;

            for (std::size_t row = 0; row < output.size(); ++row) {
                for (std::size_t column = 0;
                     column < output[row].size();
                     ++column) {

                    total += output[row][column]
                           * outputGradient[row][column];
                }
            }

            return total;
        };

        // Analytische Gradienten ohne Parameteränderung speichern.
        forward(input);
        backward(outputGradient, 0.0f);

        // Einen Vektor von Parametern prüfen.
        auto checkVector = [&](std::vector<float>& parameters,
                               const std::vector<float>& gradients) {
            float maxDifference = 0.0f;

            for (std::size_t i = 0; i < parameters.size(); ++i) {
                const float original = parameters[i];

                parameters[i] = original + epsilon;
                const float plus = evaluate();

                parameters[i] = original - epsilon;
                const float minus = evaluate();

                parameters[i] = original;

                const float numerical =
                    (plus - minus) / (2.0f * epsilon);

                maxDifference = std::max(
                    maxDifference,
                    std::abs(numerical - gradients[i])
                );
            }

            return maxDifference;
        };

        // Eine Matrix zeilenweise prüfen.
        auto checkMatrix = [&](matrix& parameters,
                               const matrix& gradients) {
            float maxDifference = 0.0f;

            for (std::size_t row = 0; row < parameters.size(); ++row) {
                maxDifference = std::max(
                    maxDifference,
                    checkVector(parameters[row], gradients[row])
                );
            }

            return maxDifference;
        };

        const float differenceW1 = checkMatrix(w1, lastDW1);
        const float differenceW2 = checkMatrix(w2, lastDW2);
        const float differenceB1 = checkVector(b1, lastDB1);
        const float differenceB2 = checkVector(b2, lastDB2);

        std::cout << "w1: " << differenceW1 << '\n';
        std::cout << "w2: " << differenceW2 << '\n';
        std::cout << "b1: " << differenceB1 << '\n';
        std::cout << "b2: " << differenceB2 << '\n';

        forward(input);
    }
    
};
