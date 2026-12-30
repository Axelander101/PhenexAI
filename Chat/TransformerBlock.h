#pragma once

#include "Optimizer.h"

#include <cstddef>
#include <stdexcept>

#include "Attention.h"
#include "LayerNorm.h"
#include "FeedForward.h"
#include "Serialization.h"

class TransformerBlok {
private:
    std::size_t modelSize;

    LayerNorm norm1;
    Attention attention;
    LayerNorm norm2;
    FF feedForward;

    
    matrix cachedInput;
    matrix cachedHidden;

    
    bool hasCache = false;

    
    void checkShape(const matrix& values) const {
        if (values.empty()) {
            throw std::invalid_argument("Matrix darf nicht leer sein.");
        }

        for (const auto& row : values) {
            if (row.size() != modelSize) {
                throw std::invalid_argument("Falsche Tokenbreite.");
            }
        }
    }

public:
    void step(AdamW& optimizer, const std::string& name) {
        norm1.step(optimizer, name + "/norm1");
        attention.step(optimizer, name + "/attention");
        norm2.step(optimizer, name + "/norm2");
        feedForward.step(optimizer, name + "/ff");
        hasCache = false;
    }


    TransformerBlok(std::size_t modelSize, std::size_t hiddenSize) : modelSize(modelSize),
    norm1(modelSize, 1e-5f), attention(modelSize), norm2(modelSize, 1e-5f), feedForward(modelSize, hiddenSize){}

    
    matrix forward(const matrix& input) {
        hasCache = false;
        checkShape(input);

        matrix normalizedInput;

        for (const auto& token : input) {
            normalizedInput.push_back(norm1.forward(token));
        }

        matrix attentionOutput = attention.forward(normalizedInput);

        matrix hidden = input;

        for (std::size_t t = 0; t < hidden.size(); ++t) {
            for (std::size_t i = 0; i < modelSize; ++i) {
                hidden[t][i] += attentionOutput[t][i];
            }
        }

        matrix output = hidden;

        for (std::size_t t = 0; t < hidden.size(); ++t) {
            auto normalizedToken = norm2.forward(hidden[t]);
            auto ffOutput = feedForward.forward(normalizedToken);

            for (std::size_t i = 0; i < modelSize; ++i) {
                output[t][i] += ffOutput[i];
            }
        }

        cachedInput = input;
        cachedHidden = hidden;
        hasCache = true;

        return output;
    }

    
    
    matrix backward(const matrix& outputGradient) {
        if (!hasCache) {
            throw std::logic_error("Zuerst forward() aufrufen.");
        }

        checkShape(outputGradient);

        if (outputGradient.size() != cachedInput.size()) {
            throw std::invalid_argument("Falsche Sequenzlaenge.");
        }


        matrix gh = outputGradient;

        for (std::size_t t = 0; t < outputGradient.size(); ++t) {

            auto normalizedToken = norm2.forward(cachedHidden[t]);
            feedForward.forward(normalizedToken);

            auto gn2 = feedForward.backward(outputGradient[t]);
            auto normGradient = norm2.backward(gn2);

            for (std::size_t i = 0; i < modelSize; ++i) {
                gh[t][i] += normGradient[i];
            }
        }

        matrix gn1 = attention.backward(gh);

        matrix gx = gh;

        for (std::size_t t = 0; t < gn1.size(); ++t) {
            
            norm1.forward(cachedInput[t]);

            auto normGradient = norm1.backward(gn1[t]);

            for (std::size_t i = 0; i < modelSize; ++i) {
                gx[t][i] += normGradient[i];
            }
        }

        hasCache = false;
        return gx;
    }

    
    void zeroGrad() {
        norm1.zeroGrad();
        attention.zeroGrad();
        norm2.zeroGrad();
        feedForward.zeroGrad();
    }

    
    void step(float learningRate) {
        norm1.step(learningRate);
        attention.step(learningRate);
        norm2.step(learningRate);
        feedForward.step(learningRate);

        hasCache = false;
    }
    
    
    void save(std::ostream& file) const {
        norm1.save(file);
        attention.save(file);
        norm2.save(file);
        feedForward.save(file);
    }

    void load(std::istream& file) {
        norm1.load(file);
        attention.load(file);
        norm2.load(file);
        feedForward.load(file);

        hasCache = false;
    }
};
