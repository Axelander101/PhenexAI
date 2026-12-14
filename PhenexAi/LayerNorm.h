#pragma once

#include <cmath>
#include "Matrix.h"

class LayerNorm {
private:
    float epsilon = 0.00001f;
    
    std::vector<float> gamma;
    std::vector<float> beta;
    
    matrix cachedNormalized;
    std::vector<float> cachedInverseStd;
    
    std::vector<float> lastGammaGradients;
    std::vector<float> lastBetaGradients;

public:
    LayerNorm(std::size_t embeddingSize){
        for (std::size_t i=0; i < embeddingSize; ++i){
            gamma.push_back(1);
            beta.push_back(0);
        }
    }
    
    
    matrix forward(const matrix& input) {
        matrix result = input;
      
        cachedNormalized = input;
        cachedInverseStd.resize(input.size());
        

        for (std::size_t rowIndex = 0; rowIndex < input.size(); ++rowIndex) {
            const auto& row = input[rowIndex];

            if (row.empty()) {
                throw std::invalid_argument("Die Zeile darf nicht leer sein");
            }
            
            if (gamma.size() != row.size()){
                throw std::invalid_argument("Input ist nicht gleich gross wie gamma");
            }

            float sum = 0.0f;

            for (float value : row) {
                sum += value;
            }

            float mean = sum / static_cast<float>(row.size());

            float variance = 0.0f;

            for (float value : row) {
                float difference = value - mean;
                variance += difference * difference;
            }

            variance /= static_cast<float>(row.size());

            float nenner = std::sqrt(variance + epsilon);
            
            cachedInverseStd[rowIndex] = 1.0f / nenner;

            for (std::size_t columnIndex = 0; columnIndex < row.size(); ++columnIndex) {

                float centered = row[columnIndex] - mean;
                float normalized = centered / nenner;
                
                
                cachedNormalized[rowIndex][columnIndex] = normalized;

                result[rowIndex][columnIndex] = gamma[columnIndex] * normalized + beta[columnIndex];
            }
            
        }

        return result;
    }
    
    
    matrix backward(const matrix& outputGradient, float learningRate){
        
        if (cachedNormalized.empty()) {
            throw std::invalid_argument("Zuerst forward aufrufen");
        }
        
        if (outputGradient.size() != cachedNormalized.size()) {
            throw std::invalid_argument("Die Zeilenanzahl passt nicht");
        }
        
        for (std::size_t row = 0; row < outputGradient.size(); ++row) {
            if (outputGradient[row].size() != cachedNormalized[row].size()) {
                throw std::invalid_argument("Die Spaltenanzahl passt nicht");
            }
        }
        
        matrix inputGradient = outputGradient;
        
        std::vector<float> gammaGradients(gamma.size(), 0.0f);
        std::vector<float> betaGradients(beta.size(), 0.0f);
        
        for (std::size_t row = 0; row < outputGradient.size(); ++row) {
            std::vector<float> g(outputGradient[row].size(), 0.0f);
            
            float gSum = 0.0f;
            float sumGNormalized = 0.0f;
            
            // g und beide Summen für diese Zeile berechnen.
            for (std::size_t column = 0;
                 column < outputGradient[row].size();
                 ++column) {
                
                gammaGradients[column] +=
                outputGradient[row][column]
                * cachedNormalized[row][column];
                
                betaGradients[column] += outputGradient[row][column];
                
                g[column] = outputGradient[row][column] * gamma[column];
                
                gSum += g[column];
                
                sumGNormalized +=
                g[column] * cachedNormalized[row][column];
            }
            
            // Erst mit den fertigen Summen die Eingabegradienten berechnen.
            float d = static_cast<float>(outputGradient[row].size());
            
            for (std::size_t column = 0;
                 column < outputGradient[row].size();
                 ++column) {
                
                inputGradient[row][column] =
                cachedInverseStd[row] / d
                * (d * g[column]
                   - gSum
                   - cachedNormalized[row][column] * sumGNormalized);
            }
        }
        
        for (std::size_t column = 0; column < gamma.size(); ++column) {
            gamma[column] -= learningRate * gammaGradients[column];
            beta[column] -= learningRate * betaGradients[column];
        }
        
        lastGammaGradients = gammaGradients;
        lastBetaGradients = betaGradients;
        
        return inputGradient;
    }
    
    
    void checkParameterGradients(const matrix& input, const matrix& outputGradient) {
        
        const float epsilon = 0.001f;

        // Testfunktion: gewichtete Summe der Ausgabe.
        auto evaluate = [&]() {
            matrix output = forward(input);
            float value = 0.0f;

            for (std::size_t row = 0; row < output.size(); ++row) {
                for (std::size_t column = 0;
                     column < output[row].size();
                     ++column) {

                    value += output[row][column]
                           * outputGradient[row][column];
                }
            }

            return value;
        };

        // Gradienten berechnen, ohne Parameter zu verändern.
        forward(input);
        backward(outputGradient, 0.0f);

        auto check = [&](std::vector<float>& parameters,
                         const std::vector<float>& gradients,
                         const char* name) {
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

                const float difference =
                    std::abs(numerical - gradients[i]);

                maxDifference = std::max(maxDifference, difference);

                std::cout << name << "[" << i << "]"
                          << " Numerisch: " << numerical
                          << ", Backprop: " << gradients[i]
                          << '\n';
            }

            std::cout << name << ": groesster Unterschied = "
                      << maxDifference << '\n';
        };

        check(gamma, lastGammaGradients, "Gamma");
        check(beta, lastBetaGradients, "Beta");

        // Cache auf die unveränderten Parameter zurücksetzen.
        forward(input);
    }
};
