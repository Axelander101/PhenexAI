#pragma once

#include "Optimizer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "Matrix.h"
#include "Serialization.h"

class Attention {
private:
    std::size_t modelSize;

    matrix Wq;
    matrix Wk;
    matrix Wv;

    matrix gradWq;
    matrix gradWk;
    matrix gradWv;

    matrix cachedInput;
    matrix cachedQ;
    matrix cachedK;
    matrix cachedV;
    matrix cachedAttentionWeights;

    bool hasCache = false;

    // Form einer Matrix pruefen.
    void checkShape(const matrix& values, std::size_t rows, std::size_t columns) const {
        if (values.size() != rows) {
            throw std::invalid_argument("Falsche Zeilenanzahl.");
        }

        for (const auto& row : values) {
            if (row.size() != columns) {
                throw std::invalid_argument("Falsche Spaltenanzahl.");
            }
        }
    }

    
    std::vector<float> softmax(const std::vector<float>& values) const {
        
        float maximum =*std::max_element(values.begin(), values.end());

        std::vector<float> result(values.size());
        float sum = 0.0f;

        for (std::size_t i = 0; i < values.size(); ++i) {
            result[i] = std::exp(values[i] - maximum);
            sum += result[i];
        }

        for (float& value : result) {
            value /= sum;
        }

        return result;
    }

public:
    void step(AdamW& optimizer, const std::string& name) {
        optimizer.update(name + "/Wq", Wq, gradWq, true);
        optimizer.update(name + "/Wk", Wk, gradWk, true);
        optimizer.update(name + "/Wv", Wv, gradWv, true);
        hasCache = false;
    }


    explicit Attention(std::size_t embeddingSize) : modelSize(embeddingSize) {

        if (modelSize == 0) {
            throw std::invalid_argument("ModelSize muss positiv sein.");
        }

        std::mt19937 generator(42);

        std::normal_distribution<float> distribution(0.0f, std::sqrt(1.0f / static_cast<float>(modelSize)));

        Wq.assign(modelSize, std::vector<float>(modelSize));
        Wk.assign(modelSize, std::vector<float>(modelSize));
        Wv.assign(modelSize, std::vector<float>(modelSize));

        for (std::size_t i = 0; i < modelSize; ++i) {
            for (std::size_t j = 0; j < modelSize; ++j) {
                Wq[i][j] = distribution(generator);
                Wk[i][j] = distribution(generator);
                Wv[i][j] = distribution(generator);
            }
        }

        gradWq.assign(modelSize, std::vector<float>(modelSize, 0.0f));
        gradWk.assign(modelSize, std::vector<float>(modelSize, 0.0f));
        gradWv.assign(modelSize, std::vector<float>(modelSize, 0.0f));
    }

    
    matrix forward(const matrix& input) {
        hasCache = false;

        if (input.empty()) {
            throw std::invalid_argument("Eingabe darf nicht leer sein.");
        }

        checkShape(input, input.size(), modelSize);

        matrix Q = multiply(input, Wq);
        matrix K = multiply(input, Wk);
        matrix V = multiply(input, Wv);

        matrix scores = multiply(Q, transpose(K));

        float scale = std::sqrt(static_cast<float>(modelSize));

        // Skalierung und kausale Maske
        for (std::size_t i = 0; i < scores.size(); ++i) {
            for (std::size_t j = 0; j < scores[i].size(); ++j) {
                if (j > i) {
                    scores[i][j] = -std::numeric_limits<float>::infinity();
                } else {
                    scores[i][j] /= scale;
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

        hasCache = true;

        return output;
    }
    

    matrix backward(const matrix& outputGradient) {
        if (!hasCache) {
            throw std::logic_error("Zuerst forward() aufrufen.");
        }

        checkShape(outputGradient, cachedInput.size(), modelSize);

        // output = attentionWeights * V
        matrix dV = multiply(transpose(cachedAttentionWeights), outputGradient);

        matrix dA = multiply(outputGradient, transpose(cachedV));

        matrix dScores(dA.size(), std::vector<float>(dA.size(), 0.0f));

        float scale = std::sqrt(static_cast<float>(modelSize));

        // Durch zeilenweise Softmax und Skalierung zurueck
        for (std::size_t i = 0; i < dA.size(); ++i) {
            float sum = 0.0f;

            for (std::size_t j = 0; j < dA[i].size(); ++j) {
                sum += dA[i][j] * cachedAttentionWeights[i][j];
            }

            for (std::size_t j = 0; j < dA[i].size(); ++j) {
                if (j <= i) {
                    dScores[i][j] = cachedAttentionWeights[i][j]* (dA[i][j] - sum) / scale;
                }
            }
        }

        matrix dQ = multiply(dScores, cachedK);
        matrix dK = multiply(transpose(dScores), cachedQ);

        matrix inputTransposed = transpose(cachedInput);

        matrix dWq = multiply(inputTransposed, dQ);
        matrix dWk = multiply(inputTransposed, dK);
        matrix dWv = multiply(inputTransposed, dV);

        // Gradienten sammeln, Gewichte noch nicht veraendern
        for (std::size_t i = 0; i < modelSize; ++i) {
            for (std::size_t j = 0; j < modelSize; ++j) {
                gradWq[i][j] += dWq[i][j];
                gradWk[i][j] += dWk[i][j];
                gradWv[i][j] += dWv[i][j];
            }
        }

        // Alle drei Wege zur Eingabe zusammenfuehren
        matrix dInput = multiply(dQ, transpose(Wq));
        matrix dInputFromK = multiply(dK, transpose(Wk));
        matrix dInputFromV = multiply(dV, transpose(Wv));

        for (std::size_t i = 0; i < dInput.size(); ++i) {
            for (std::size_t j = 0; j < modelSize; ++j) {
                dInput[i][j] += dInputFromK[i][j] + dInputFromV[i][j];
            }
        }

        return dInput;
    }

    void zeroGrad() {
        for (std::size_t i = 0; i < modelSize; ++i) {
            std::fill(gradWq[i].begin(), gradWq[i].end(), 0.0f);
            std::fill(gradWk[i].begin(), gradWk[i].end(), 0.0f);
            std::fill(gradWv[i].begin(), gradWv[i].end(), 0.0f);
        }
    }

    void step(float learningRate) {
        for (std::size_t i = 0; i < modelSize; ++i) {
            for (std::size_t j = 0; j < modelSize; ++j) {
                Wq[i][j] -= learningRate * gradWq[i][j];
                Wk[i][j] -= learningRate * gradWk[i][j];
                Wv[i][j] -= learningRate * gradWv[i][j];
            }
        }

        hasCache = false;
    }
    
    void save(std::ostream& file) const {
        Serialization::write(file, Wq);
        Serialization::write(file, Wk);
        Serialization::write(file, Wv);
    }

    void load(std::istream& file) {
        Serialization::read(file, Wq);
        Serialization::read(file, Wk);
        Serialization::read(file, Wv);

        hasCache = false;
        zeroGrad();
    }
};
