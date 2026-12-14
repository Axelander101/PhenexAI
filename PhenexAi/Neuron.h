#pragma once

#include <vector>
#include <stdexcept>
#include <istream>
#include <ostream>
#include <stdexcept>

class Neuron {
private:
    std::vector<float> weights;
    float bias;

public:
    Neuron(const std::vector<float>& neuronWeights, float neuronBias)
        : weights(neuronWeights), bias(neuronBias) {}

    
    
    float getOutput(const std::vector<float>& inputs) const {
        if (inputs.size() != weights.size()) {
            throw std::invalid_argument(
                "Die Anzahl der Eingaben muss der Anzahl der Gewichte entsprechen."
            );
        }

        float sum = bias;

        for (std::size_t i = 0; i < weights.size(); ++i) {
            sum += weights[i] * inputs[i];
        }

        return sum;
    }

    const std::vector<float>& getWeights() const {
        return weights;
    }

    void updateWeights(const std::vector<float>& gradients, float biasGradient, float learnRate) {
        
        if (gradients.size() != weights.size()) {
            throw std::invalid_argument("Gradienten und Gewichte haben verschiedene Größen.");
        }

        for (std::size_t i = 0; i < weights.size(); ++i) {
            weights[i] -= learnRate * gradients[i];
            
        }
        

        bias -= learnRate * biasGradient;
        
        
    }
    
    void save(std::ostream& file) const {
        for (float weight : weights) {
            file << weight << ' ';
        }

        file << bias << '\n';
    }

    void load(std::istream& file) {
        for (float& weight : weights) {
            if (!(file >> weight)) {
                throw std::runtime_error("Gewichte konnten nicht geladen werden");
            }
        }

        if (!(file >> bias)) {
            throw std::runtime_error("Bias konnte nicht geladen werden");
        }
    }
};
