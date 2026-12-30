#pragma once

#include "Optimizer.h"

#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

#include "Matrix.h"
#include "Layer.h"
#include "Serialization.h"


class FF {
    
private:
    matrix weights1;
    matrix weights2;
    std::vector<float> bias1;
    std::vector<float> bias2;
    
    
    std::vector<float> lastInput;
    std::vector<float> lastHidden;
    
    std::vector<std::vector<float>> gradWeights1;
    std::vector<std::vector<float>> gradWeights2;
    
    std::vector<float> gradBias1;
    std::vector<float> gradBias2;
    
public:
    void step(AdamW& optimizer, const std::string& name) {
        optimizer.update(name + "/W1", weights1, gradWeights1, true);
        optimizer.update(name + "/b1", bias1, gradBias1, false);
        optimizer.update(name + "/W2", weights2, gradWeights2, true);
        optimizer.update(name + "/b2", bias2, gradBias2, false);
        lastInput.clear();
        lastHidden.clear();
    }


    
    FF(std::size_t modelSize, std::size_t hiddenSize){
        
        if (modelSize <= 0 || hiddenSize <= 0){
            throw std::invalid_argument("ModelSize und HiddenSize müssen grösser als 0 sein");
        }
        
        std::mt19937 generator(42);
        
        std::normal_distribution<float> distribution1(0.0f, std::sqrt(2.0f / static_cast<float>(modelSize)));
        
        std::normal_distribution<float> distribution2(0.0f, std::sqrt(1.0f / static_cast<float>(hiddenSize)));
        
        for (std::size_t i=0; i < modelSize; ++i){
            std::vector<float> weight;
            for (std::size_t j=0; j < hiddenSize; ++j){
                float value = distribution1(generator);
                
                weight.push_back(value);
            }
            
            weights1.push_back(weight);
        }
        
        for (std::size_t i=0; i < hiddenSize; ++i){
            std::vector<float> weight;
            for (std::size_t j=0; j < modelSize; ++j){
                float value = distribution2(generator);
                
                weight.push_back(value);
            }
            
            weights2.push_back(weight);
        }
        
        
        bias1.resize(hiddenSize, 0.0f);
        bias2.resize(modelSize, 0.0f);
        
        
        //Backwards
        gradWeights1.assign(modelSize, std::vector<float>(hiddenSize, 0.0f));
        gradWeights2.assign(hiddenSize, std::vector<float>(modelSize, 0.0f));
        
        gradBias1.assign(hiddenSize, 0.0f);
        gradBias2.assign(modelSize, 0.0f);
    }
    
    
    
    std::vector<float> forward(const std::vector<float>& input) {
        
        //Für backwards
        lastInput = input;
        
        if (input.size() != weights1.size()) {
            throw std::invalid_argument("Input muss gleich gross sein wie weights1");
        }
        
        
        std::vector<float> hiddenResults(bias1.size());
        
        for (std::size_t i = 0; i < hiddenResults.size(); ++i) {
            float sum = bias1[i];
            
            for (std::size_t j = 0; j < input.size(); ++j) {
                sum += input[j] * weights1[j][i];
            }
            
            
            hiddenResults[i] = std::max(0.0f, sum);
        }
        
        
        std::vector<float> outputs(bias2.size());
        
        for (std::size_t j = 0; j < outputs.size(); ++j) {
            float sum = bias2[j];
            
            for (std::size_t k = 0; k < hiddenResults.size(); ++k) {
                sum += hiddenResults[k] * weights2[k][j];
            }
            
            outputs[j] = sum;
        }
        
        lastInput = input;
        lastHidden = hiddenResults;
        
        return outputs;
    }
    
    
    std::vector<float> backward(const std::vector<float>& outputGradient) {
        
        if (lastInput.empty() || lastHidden.empty()) {
            throw std::logic_error("Zuerst forward() aufrufen.");
        }
        
        if (outputGradient.size() != bias2.size()) {
            throw std::invalid_argument("Falsche Gradientengroesse.");
        }
        
        std::vector<float> hiddenGradient(lastHidden.size(), 0.0f);
        std::vector<float> inputGradient(lastInput.size(), 0.0f);
        
        // Zweite Schicht
        for (std::size_t k = 0; k < outputGradient.size(); ++k) {
            gradBias2[k] += outputGradient[k];
            
            for (std::size_t j = 0; j < lastHidden.size(); ++j) {
                gradWeights2[j][k] +=
                lastHidden[j] * outputGradient[k];
                
                hiddenGradient[j] +=
                weights2[j][k] * outputGradient[k];
            }
        }
        
        // ReLU und erste Schicht
        for (std::size_t j = 0; j < lastHidden.size(); ++j) {
            // ReLU-Ableitung: 0 bei inaktiven Neuronen
            if (lastHidden[j] <= 0.0f) {
                hiddenGradient[j] = 0.0f;
            }
            
            gradBias1[j] += hiddenGradient[j];
            
            for (std::size_t i = 0; i < lastInput.size(); ++i) {
                gradWeights1[i][j] +=
                lastInput[i] * hiddenGradient[j];
                
                inputGradient[i] +=
                weights1[i][j] * hiddenGradient[j];
            }
        }
        
        return inputGradient;
    }
    
    
    void zeroGrad() {
        for (auto& row : gradWeights1) {
            std::fill(row.begin(), row.end(), 0.0f);
        }
        
        for (auto& row : gradWeights2) {
            std::fill(row.begin(), row.end(), 0.0f);
        }
        
        std::fill(gradBias1.begin(), gradBias1.end(), 0.0f);
        std::fill(gradBias2.begin(), gradBias2.end(), 0.0f);
    }
    
    void step(float learningRate) {
        
        // Erste Schicht
        for (std::size_t i = 0; i < weights1.size(); ++i) {
            for (std::size_t j = 0; j < weights1[i].size(); ++j) {
                weights1[i][j] -= learningRate * gradWeights1[i][j];
            }
        }
        
        for (std::size_t j = 0; j < bias1.size(); ++j) {
            bias1[j] -= learningRate * gradBias1[j];
        }
        
        // Zweite Schicht
        for (std::size_t j = 0; j < weights2.size(); ++j) {
            for (std::size_t k = 0; k < weights2[j].size(); ++k) {
                weights2[j][k] -= learningRate * gradWeights2[j][k];
            }
        }
        
        for (std::size_t k = 0; k < bias2.size(); ++k) {
            bias2[k] -= learningRate * gradBias2[k];
        }
    }
    
    void save(std::ostream& file) const {
        Serialization::write(file, weights1);
        Serialization::write(file, bias1);
        Serialization::write(file, weights2);
        Serialization::write(file, bias2);
    }

    void load(std::istream& file) {
        Serialization::read(file, weights1);
        Serialization::read(file, bias1);
        Serialization::read(file, weights2);
        Serialization::read(file, bias2);

        lastInput.clear();
        lastHidden.clear();
        zeroGrad();
    }
};
