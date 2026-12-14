#pragma once

#include <vector>
#include "Neuron.h"

class Layer {
private:
    std::vector<Neuron> neurons;

public:
    void addNeuron(const Neuron& neuron) {
        neurons.push_back(neuron);
    }

    std::size_t size() const {
        return neurons.size();
    }

    Neuron& getNeuron(std::size_t index) {
        return neurons.at(index);
    }

    const Neuron& getNeuron(std::size_t index) const {
        return neurons.at(index);
    }

    std::vector<float> getOutput(const std::vector<float>& inputs) const {
        std::vector<float> outputs;

        for (const Neuron& neuron : neurons) {
            outputs.push_back(neuron.getOutput(inputs));
        }

        return outputs;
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
