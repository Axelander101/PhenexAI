#pragma once

#include "Matrix.h"
#include <random>
#include <cmath>
#include <limits>

using matrix = std::vector<std::vector<float>>;


class Attention {
private:
    matrix Wq;
    matrix Wk;
    matrix Wv;
    
    matrix cachedInput;
    matrix cachedQ;
    matrix cachedK;
    matrix cachedV;
    matrix cachedAttentionWeights;
    
    matrix lastDWq;
    matrix lastDWk;
    matrix lastDWv;
    
    
    std::vector<float> softmax(const std::vector<float>& values) const {
        const float maximum =
            *std::max_element(values.begin(), values.end());

        std::vector<float> result;
        float sum = 0.0f;

        for (float value : values) {
            float exponential = std::exp(value - maximum);
            result.push_back(exponential);
            sum += exponential;
        }

        for (float& value : result) {
            value /= sum;
        }

        return result;
    }

public:
    explicit Attention(std::size_t embeddingSize) {
        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(-0.1f, 0.1f);
        
        for (std::size_t matrixIndex=0; matrixIndex < 3; ++matrixIndex){
            
            for (std::size_t row=0; row < embeddingSize; ++row){
                std::vector<float> werte;
                
                for (std::size_t column=0; column < embeddingSize; ++column){
                    float value = distribution(generator);
                    werte.push_back(value);
                }
                
                
                if (matrixIndex == 0) Wq.push_back(werte);
                else if (matrixIndex == 1) Wk.push_back(werte);
                else Wv.push_back(werte);
            }
        }
    }
    
    matrix forward(const matrix& input) {
        matrix Q = multiply(input, Wq);
        matrix K = multiply(input, Wk);
        matrix V = multiply(input, Wv);
        
        
        matrix scores = multiply(Q, transpose(K));
        
        const float scale = std::sqrt(static_cast<float>(Q.at(0).size()));

        for (auto& row : scores) {
            for (float& value : row) {
                value /= scale;
            }
        }
        
        for (std::size_t row = 0; row < scores.size(); ++row) {
            for (std::size_t column = 0;
                 column < scores[row].size();
                 ++column) {

                if (column > row) {
                    scores[row][column] =
                        -std::numeric_limits<float>::infinity();
                }
            }
        }

        
        matrix attentionWeights;

        for (const auto& row : scores) {
            attentionWeights.push_back(softmax(row));
        }

        
        matrix output = multiply(attentionWeights, V);
        
        cachedInput = input;
        cachedQ = Q;
        cachedK = K;
        cachedV = V;
        cachedAttentionWeights = attentionWeights;
        
        return output;
    }
    
    
    
    matrix backward(const matrix& outputGradient, float learningRate) {
        
        matrix dV = multiply(transpose(cachedAttentionWeights), outputGradient);

        matrix dA = multiply(outputGradient, transpose(cachedV));

        matrix dScores(dA.size(), std::vector<float>(dA.at(0).size(), 0.0f));

        for (std::size_t row = 0; row < dA.size(); ++row) {
            float sum = 0.0f;

            for (std::size_t column = 0; column < dA[row].size(); ++column) {
                sum += dA[row][column] * cachedAttentionWeights[row][column];
            }

            for (std::size_t column = 0; column < dA[row].size(); ++column) {
                dScores[row][column] = cachedAttentionWeights[row][column] * (dA[row][column] - sum);
            }
        }
        
        const float scale =
            std::sqrt(static_cast<float>(cachedQ.at(0).size()));

        for (auto& row : dScores) {
            for (float& value : row) {
                value /= scale;
            }
        }
        
        matrix dQ = multiply(dScores, cachedK);

        matrix dK = multiply(transpose(dScores), cachedQ);
        
        
        matrix inputTransposed = transpose(cachedInput);

        matrix dWq = multiply(inputTransposed, dQ);
        matrix dWk = multiply(inputTransposed, dK);
        matrix dWv = multiply(inputTransposed, dV);
        
        lastDWq = dWq;
        lastDWk = dWk;
        lastDWv = dWv;
        
        matrix dInput = multiply(dQ, transpose(Wq));
        matrix dInputFromK = multiply(dK, transpose(Wk));
        matrix dInputFromV = multiply(dV, transpose(Wv));

        for (std::size_t row = 0; row < dInput.size(); ++row) {
            for (std::size_t column = 0; column < dInput[row].size(); ++column) {
                dInput[row][column] += dInputFromK[row][column] + dInputFromV[row][column];
            }
        }
        
        for (std::size_t row = 0; row < Wq.size(); ++row) {
            for (std::size_t column = 0; column < Wq[row].size(); ++column) {
                Wq[row][column] -= learningRate * dWq[row][column];
                Wk[row][column] -= learningRate * dWk[row][column];
                Wv[row][column] -= learningRate * dWv[row][column];
            }
        }

        return dInput;
    }
    
    
    void checkWeightGradients(const matrix& input) {
        const float epsilon = 0.001f;

        
        auto evaluate = [&]() {
            matrix output = forward(input);
            float sum = 0.0f;

            for (const auto& row : output) {
                for (float value : row) {
                    sum += value;
                }
            }

            return sum;
        };


        matrix output = forward(input);

        matrix outputGradient(output.size(), std::vector<float>(output.at(0).size(), 1.0f));

        backward(outputGradient, 0.0f);

        auto check = [&](matrix& weights, const matrix& gradients, const char* name) {
            
            float maxDifference = 0.0f;

            for (std::size_t row = 0; row < weights.size(); ++row) {
                for (std::size_t column = 0;
                     column < weights[row].size();
                     ++column) {

                    const float original = weights[row][column];

                    weights[row][column] = original + epsilon;
                    const float plus = evaluate();

                    weights[row][column] = original - epsilon;
                    const float minus = evaluate();

                    weights[row][column] = original;

                    const float numerical =
                        (plus - minus) / (2.0f * epsilon);

                    const float difference = std::abs(
                        numerical - gradients[row][column]
                    );

                    maxDifference = std::max(maxDifference, difference);
                }
            }

            std::cout << name << ": groesster Unterschied = "
                      << maxDifference << '\n';
        };

        check(Wq, lastDWq, "Wq");
        check(Wk, lastDWk, "Wk");
        check(Wv, lastDWv, "Wv");

        
        forward(input);
    }
    
};
