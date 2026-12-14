#pragma once

#include <algorithm>
#include <vector>
#include <random>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <stdexcept>

#include "Layer.h"
#include "MathUtils.h"

class Network {
private:
    float learnRate;
    Layer hiddenLayer;
    Layer outputLayer;
    float loss = 0;
    
    int hiddenSize = 212;

public:
    explicit Network(std::size_t inputCount, std::size_t vocabularySize,std::size_t hiddenSize = 16,
                     float rate = 0.005f) : learnRate(rate) {
        
        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(-0.1f, 0.1f);

        for (std::size_t i = 0; i < hiddenSize; ++i) {
            std::vector<float> weights;

            for (std::size_t j = 0; j < inputCount; ++j) {
                weights.push_back(distribution(generator));
            }

            hiddenLayer.addNeuron(Neuron(weights, 0.0f));
        }

        for (std::size_t i = 0; i < vocabularySize; ++i) {
            std::vector<float> weights;

            for (std::size_t j = 0; j < hiddenSize; ++j) {
                weights.push_back(distribution(generator));
            }

            outputLayer.addNeuron(Neuron(weights, 0.0f));
        }
    }

    
    
    std::vector<float> predict(const std::vector<float>& inputs) const {
        std::vector<float> hidden = hiddenLayer.getOutput(inputs);

        for (float& value : hidden) {
            value = std::max(0.0f, value);
        }

        std::vector<float> logits = outputLayer.getOutput(hidden);
        
        return softmax(logits);
    }
    
    
    float crossEntropy(const std::vector<float>& probabilities,std::size_t targetId) const{
        float probability = probabilities.at(targetId);
        probability = std::max(probability, 1e-7f);
        return -std::log(probability);
    }
    
    
    
    float lossFunction(float prediction, float target) const {
        float difference = prediction - target;
        return difference * difference;
    }
    
    
    float averageLoss(
        const std::vector<std::vector<float>>& inputs,
        const std::vector<std::size_t>& targets
    ) const {
        float total = 0.0f;

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            total += crossEntropy(predict(inputs[i]), targets[i]);
        }

        return total / inputs.size();
    }
    

    
    std::vector<float> train(const std::vector<float>& inputs, std::size_t targetId) {
        // Vorwärtslauf: versteckte Schicht
        std::vector<float> hiddenRaw = hiddenLayer.getOutput(inputs);
        std::vector<float> hidden(hiddenRaw.size());

        for (std::size_t i = 0; i < hiddenRaw.size(); ++i) {
            //std::cout << hiddenRaw[i] << " ";
            hidden[i] = std::max(0.0f, hiddenRaw[i]);
        }
        

        
        std::vector<float> logits = outputLayer.getOutput(hidden);
        std::vector<float> probabilities = softmax(logits);
        
        
        std::vector<float> outputDeltas = probabilities;
        outputDeltas.at(targetId) -= 1.0f;

        
        
        // Gradienten für die versteckte Schicht berechnen.
        std::vector<float> hiddenDeltas(hidden.size(), 0.0f);

        for (std::size_t i = 0; i < hidden.size(); ++i) {
            float error = 0.0f;

            for (std::size_t k = 0; k < outputLayer.size(); ++k) {
                error += outputDeltas[k]
                       * outputLayer.getNeuron(k).getWeights()[i];
            }

            float reluDerivative = hiddenRaw[i] > 0.0f ? 1.0f : 0.0f;
            hiddenDeltas[i] = error * reluDerivative;
        }

        
        std::vector<float> inputGradients(inputs.size(), 0.0f);

        for (std::size_t i = 0; i < hiddenLayer.size(); ++i) {
            const auto& weights = hiddenLayer.getNeuron(i).getWeights();

            for (std::size_t j = 0; j < inputs.size(); ++j) {
                inputGradients[j] += hiddenDeltas[i] * weights[j];
            }
        }
        
        
        
        // Alle Ausgabeneuronen aktualisieren.
        for (std::size_t k = 0; k < outputLayer.size(); ++k) {
            std::vector<float> gradients(hidden.size());

            for (std::size_t i = 0; i < hidden.size(); ++i) {
                gradients[i] = outputDeltas[k] * hidden[i];
            }

            outputLayer.getNeuron(k).updateWeights(
                gradients, outputDeltas[k], learnRate
            );
        }

        
        // Alle versteckten Neuronen aktualisieren.
        for (std::size_t i = 0; i < hidden.size(); ++i) {
            std::vector<float> gradients(inputs.size());

            for (std::size_t j = 0; j < inputs.size(); ++j) {
                gradients[j] = hiddenDeltas[i] * inputs[j];
            }

            hiddenLayer.getNeuron(i).updateWeights(
                gradients, hiddenDeltas[i], learnRate
            );
        }
        
        return inputGradients;
    }
    
    
    
    void save(const std::string& path) const {
        std::ofstream file(path);

        if (!file) {
            throw std::runtime_error("Modelldatei konnte nicht erstellt werden");
        }

        // Genug Stellen speichern, um float-Werte wiederherzustellen.
        file << std::setprecision(std::numeric_limits<float>::max_digits10);

        hiddenLayer.save(file);
        outputLayer.save(file);

        if (!file) {
            throw std::runtime_error("Fehler beim Speichern");
        }
    }

    void load(const std::string& path) {
        std::ifstream file(path);

        if (!file) {
            throw std::runtime_error("Modelldatei konnte nicht geöffnet werden");
        }

        hiddenLayer.load(file);
        outputLayer.load(file);
    }
};
