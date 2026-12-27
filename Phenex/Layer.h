#pragma once

#include <vector>
#include <algorithm>

#include "Neuron.h"

class Layer {

private:
    
    std::vector<Neuron> neurons;
    
    std::vector<float> lastOutput;
    
public:
    
    void addNeuron(const Neuron& neuron){
        neurons.push_back(neuron);
    }
    
    
    std::vector<Neuron> getNeurons(){
        return neurons;
    }
    
    std::vector<float> getLastOutput(){
        return lastOutput;
    }
    
    std::vector<float> output (std::vector<float> input){
        
        std::vector<float> output;
        
        lastOutput.clear();
        
        for (std::size_t i=0; i < neurons.size(); ++i){
            
            
            float value = neurons[i].getOutput(input);
            
            
            lastOutput.push_back(value);
            
            output.push_back(std::max(0.0f, value));
            
            
            
        }
        
        
        return output;
    }
    
    std::vector<std::vector<float>> getWeigts(){
        std::vector<std::vector<float>> weights;
        
        for (std::size_t i=0; i < neurons.size(); ++i){
            std::vector<float> weight = neurons[i].getWeights();
            
            weights.push_back(weight);
        }
        
        
        return weights;
    }
    
    std::vector<float> getBias(){
        std::vector<float> biases;
        
        for (std::size_t i=0; i < neurons.size(); ++i){
            float bias = neurons[i].getBias();
            
            biases.push_back(bias);
        }
        
        return biases;
    }
    
    void updateWeights(std::vector<std::vector<float>> newWeights, std::vector<float> newBiases){
        if (newWeights.size() != neurons.size()){
            throw std::invalid_argument("newWeights muss gleich viele neue Gewichte haben wie Neuronen");
        }
        
        for (std::size_t i=0; i < neurons.size(); ++i){
            neurons[i].updateWeights(newWeights[i], newBiases[i]);
            
        }
    }
    
    void save(std::ostream& file) const {
        for (const Neuron& neuron : neurons) {
            neuron.save(file);
        }
    }

    void load(std::istream& file) {
        for (Neuron& neuron : neurons) {
            neuron.load(file);
        }
    }
    
};
