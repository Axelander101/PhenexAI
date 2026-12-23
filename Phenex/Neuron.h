#pragma once

#include <vector>
#include <random>


class Neuron {

private:
    
    std::vector<float> weights;
    
    float bias;
    
public:
    Neuron (const std::vector<float> neuronWeights, float neuronBias) : weights(neuronWeights), bias(neuronBias){}
    
    
    
    float getOutput(const std::vector<float>& inputs) const {
        
        
        if (inputs.size() != weights.size()) {
            throw std::invalid_argument("Die Anzahl der Eingaben muss der Anzahl der Gewichte entsprechen");
        }

        float sum = bias;

        for (std::size_t i = 0; i < weights.size(); ++i) {
            sum += weights[i] * inputs[i];
        }

        return sum;
    }
    
    
    void updateWeights(std::vector<float> newWeights, float newBias){
        
        if (newWeights.size() != weights.size()){
            throw std::invalid_argument("NewWeights muss gleich lang sein wie Weights");
        }
        
        bias = newBias;
        
        for (std::size_t i=0; i < newWeights.size(); ++i){
            weights[i] = newWeights[i];
        }
        
    }

    std::vector<float> getWeights(){
        return weights;
    }
    
    float getBias(){
        return bias;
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

