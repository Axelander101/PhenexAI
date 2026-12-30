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
#include "Neuron.h"
#include "MathUtils.h"


class Network {

private:
    
    Layer hiddenLayer;
    Layer outputLayer;
    
    float learnRate;
    
public:
    Network(std::size_t inputSize, float learningRate, std::size_t hiddenSize, std::size_t vocabularySize) : learnRate(learningRate) {

        std::mt19937 generator(42);
        std::uniform_real_distribution<float> distribution(-0.1f, 0.1f);

        // Versteckte Schicht
        for (std::size_t i = 0; i < hiddenSize; ++i) {
            std::vector<float> weights(inputSize);

            for (float& weight : weights) {
                weight = distribution(generator);
            }

            hiddenLayer.addNeuron(Neuron(weights, 0.0f));
        }

        // Ein Ausgabeneuron pro Token
        for (std::size_t i = 0; i < vocabularySize; ++i) {
            std::vector<float> weights(hiddenSize);

            for (float& weight : weights) {
                weight = distribution(generator);
            }

            outputLayer.addNeuron(Neuron(weights, 0.0f));
        }
    }
    
    
    void train(const std::vector<std::vector<float>>& inputs,const std::vector<std::size_t>& targets) {
        if (inputs.size() != targets.size()) {
            throw std::invalid_argument("Anzahl der Eingaben und Ziele passt nicht.");
        }

        for (std::size_t i = 0; i < inputs.size(); ++i) {

            auto hidden = hiddenLayer.output(inputs[i]);


            auto outputNeurons = outputLayer.getNeurons();

            if (outputNeurons.empty() || targets[i] >= outputNeurons.size()) {
                throw std::invalid_argument("Ungueltige Ziel-ID oder Ausgabegroesse.");
            }

            std::vector<float> probabilities;

            for (const auto& neuron : outputNeurons) {
                probabilities.push_back(neuron.getOutput(hidden));
            }

            float maximum = *std::max_element(
                probabilities.begin(), probabilities.end()
            );

            float sum = 0.0f;

            for (float& value : probabilities) {
                value = std::exp(value - maximum);
                sum += value;
            }

            for (float& value : probabilities) {
                value /= sum;
            }

            auto outputDelta = probabilities;
            outputDelta[targets[i]] -= 1.0f;

            auto outputWeights = outputLayer.getWeigts();
            auto outputBiases = outputLayer.getBias();

            auto hiddenWeights = hiddenLayer.getWeigts();
            auto hiddenBiases = hiddenLayer.getBias();

            
            std::vector<float> hiddenDelta(hidden.size(), 0.0f);

            for (std::size_t j = 0; j < hidden.size(); ++j) {
                for (std::size_t r = 0; r < outputDelta.size(); ++r) {
                    hiddenDelta[j] += outputWeights[r][j] * outputDelta[r];
                }

                if (hidden[j] <= 0.0f) {
                    hiddenDelta[j] = 0.0f;
                }
            }

            
            for (std::size_t r = 0; r < outputDelta.size(); ++r) {
                for (std::size_t j = 0; j < hidden.size(); ++j) {
                    outputWeights[r][j] -= learnRate * outputDelta[r] * hidden[j];
                }

                outputBiases[r] -= learnRate * outputDelta[r];
            }

            
            for (std::size_t j = 0; j < hidden.size(); ++j) {
                for (std::size_t k = 0; k < inputs[i].size(); ++k) {
                    hiddenWeights[j][k] -= learnRate * hiddenDelta[j] * inputs[i][k];
                }

                hiddenBiases[j] -= learnRate * hiddenDelta[j];
            }

            outputLayer.updateWeights(outputWeights, outputBiases);
            hiddenLayer.updateWeights(hiddenWeights, hiddenBiases);
        }
    }
    

    std::vector<float> getLoss(const std::vector<std::vector<float>>& inputs, const std::vector<std::size_t>& targets) {
        if (inputs.size() != targets.size()) {
            throw std::invalid_argument("Eingaben und Ziele passen nicht.");
        }

        std::vector<float> losses;
        auto neurons = outputLayer.getNeurons();

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            auto hidden = hiddenLayer.output(inputs[i]);

            std::vector<float> logits;

            for (const auto& neuron : neurons) {
                logits.push_back(neuron.getOutput(hidden));
            }

            if (logits.empty() || targets[i] >= logits.size()) {
                throw std::invalid_argument("Ungueltige Ziel-ID.");
            }

            float maximum = *std::max_element(logits.begin(), logits.end());

            float sum = 0.0f;

            for (float value : logits) {
                sum += std::exp(value - maximum);
            }

            losses.push_back(
                std::log(sum) + (maximum - logits[targets[i]])
            );
        }

        return losses;
    }

    
    std::size_t getOutput(const std::vector<float>& input) {
        auto hidden = hiddenLayer.output(input);
        auto neurons = outputLayer.getNeurons();

        if (neurons.empty()) {
            throw std::runtime_error("Keine Ausgabeneuronen vorhanden.");
        }

        std::size_t bestId = 0;
        float bestValue = neurons[0].getOutput(hidden);

        for (std::size_t i = 1; i < neurons.size(); ++i) {
            float value = neurons[i].getOutput(hidden);

            if (value > bestValue) {
                bestValue = value;
                bestId = i;
            }
        }

        return bestId;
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
