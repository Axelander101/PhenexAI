#pragma once

#include "Optimizer.h"

#include <cmath>
#include <algorithm>
#include <vector>

#include "Serialization.h"

class LayerNorm {
    
private:
    
    float epsilon;
    
    std::vector<float> gamma;
    std::vector<float> beta;
    std::vector<float> gradGamma;
    std::vector<float> gradBeta;
    
    std::size_t modelSize;
    
    
    std::vector<float> normX;
    float lastR;
    
public:
    void step(AdamW& optimizer, const std::string& name) {
        optimizer.update(name + "/gamma", gamma, gradGamma, false);
        optimizer.update(name + "/beta", beta, gradBeta, false);
        normX.clear();
    }


    
    LayerNorm (std::size_t modelSize, float epsilon) : modelSize(modelSize), epsilon(epsilon){
        if (epsilon <= 0 || modelSize == 0){
            throw std::invalid_argument("Epsilon muss grösser sein als 0 und modelsize muss grösser sein als 0");
        }
        
        gamma.assign(modelSize, 1.0f);
        beta.assign(modelSize, 0.0f);
        gradGamma.assign(modelSize, 0.0f);
        gradBeta.assign(modelSize, 0.0f);
    }
    
    
    std::vector<float> forward(const std::vector<float>& input){
        
        if (modelSize != input.size()){
            throw std::invalid_argument("Input muss gleich lang sein wie modelSize");
        }
        
        float value = 1.0f / modelSize;
        float muSum = 0;
        
        for (std::size_t i=0; i < modelSize; ++i){
            muSum += input[i];
        }
        
        float mu = value * muSum;
        
        
        float vSum = 0;
        
        for (std::size_t i=0; i < modelSize; ++i){
            vSum += (input[i] - mu) * (input[i] - mu);
        }
        
        float v = value * vSum;
        
        
        float r = 1 / sqrt(v + epsilon);
        
        std::vector<float> x;
        
        for (std::size_t i=0; i < modelSize; ++i){
            x.push_back((input[i] - mu) * r);
        }
        
        std::vector<float> y;
        
        for (std::size_t i=0; i< modelSize; ++i){
            y.push_back(gamma[i]* x[i] + beta[i]);
        }
        
        normX = x;
        
        lastR = r;
        
        return y;
    }
    
    
    std::vector<float> backward(const std::vector<float>& outputGradient){
        if (outputGradient.size() != modelSize){
            throw std::invalid_argument("Outputgradient muss gleich gross sein wie modelsize");
        }
        
        if (normX.size() != modelSize) {
            throw std::logic_error("Zuerst forward() aufrufen");
        }
        
        for (std::size_t i=0; i < gradGamma.size(); ++i){
            gradGamma[i] += outputGradient[i] * normX[i];
            
            gradBeta[i] += outputGradient[i];
        }
        
        std::vector<float> g;
        
        for (std::size_t i=0; i < outputGradient.size(); ++i){
            g.push_back(outputGradient[i]*gamma[i]);
        }
        
        float a;
        float b;
        
        float sum = 0;
        for (std::size_t i=0; i < g.size(); ++i){
            sum += g[i];
        }
        
        a = sum * (1.0f /modelSize);
        
        sum = 0;
        for (std::size_t i=0; i < g.size(); ++i){
            sum += g[i] * normX[i];
        }
        
        b = sum * (1.0f / modelSize);
        
        
        std::vector<float> inputGradient;
        
        for (std::size_t i=0; i < g.size(); ++i){
            float value = lastR*(g[i] - a - normX[i] * b);
            
            inputGradient.push_back(value);
        }
        
        return inputGradient;
    }
    
    void zeroGrad(){
        std::fill(gradGamma.begin(), gradGamma.end(), 0.0f);
        std::fill(gradBeta.begin(), gradBeta.end(), 0.0f);
    }
    
    void step(float learningRate) {
        for (std::size_t i = 0; i < modelSize; ++i) {
            gamma[i] -= learningRate * gradGamma[i];
            beta[i]  -= learningRate * gradBeta[i];
        }
    }
    
    
    void save(std::ostream& file) const {
        Serialization::write(file, gamma);
        Serialization::write(file, beta);
        Serialization::write(file, epsilon);
    }

    void load(std::istream& file) {
        Serialization::read(file, gamma);
        Serialization::read(file, beta);
        Serialization::read(file, epsilon);

        if (epsilon <= 0.0f) {
            throw std::runtime_error("Ungueltiges Epsilon.");
        }

        normX.clear();
        zeroGrad();
    }
};
