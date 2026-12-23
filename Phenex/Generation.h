#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "LanguageModel.h"
#include "Tokenizer.h"

namespace Generation {


    inline std::vector<std::size_t> prepareContext(const std::vector<std::size_t>& ids, std::size_t maxSequenceLength) {
        if (ids.empty() || maxSequenceLength == 0) {
            throw std::invalid_argument("Ungueltiger Kontext.");
        }
        
        std::size_t count = std::min(ids.size(), maxSequenceLength);
        
        return std::vector<std::size_t>(
                                        ids.end() - static_cast<std::ptrdiff_t>(count),
                                        ids.end()
                                        );
    }


    inline std::size_t selectNextToken(const std::vector<float>& logits, float temperature,std::mt19937& generator) {
        if (logits.empty()) {
            throw std::invalid_argument("Keine Logits vorhanden.");
        }
        
        if (!std::isfinite(temperature) || temperature < 0.0f) {
            throw std::invalid_argument("Ungueltige Temperatur.");
        }
        
        for (float value : logits) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("Logits enthalten NaN oder Unendlich.");
            }
        }
        
        auto best = std::max_element(logits.begin(), logits.end());
        
        if (temperature == 0.0f) {
            return static_cast<std::size_t>(best - logits.begin());
        }
        
        double maximum = static_cast<double>(*best);
        std::vector<double> weights;
        weights.reserve(logits.size());
        
        for (float value : logits) {
            weights.push_back(std::exp((static_cast<double>(value) - maximum)/ static_cast<double>(temperature)));
        }
        
        std::discrete_distribution<std::size_t> distribution(weights.begin(), weights.end());
        
        return distribution(generator);
    }

    inline std::string generate(LanguageModel& model, const Tokenizer& tokenizer, const std::string& startText, std::size_t maxNewTokens,
                                std::size_t maxSequenceLength, float temperature = 0.0f) {
        
        if (startText.empty() || maxSequenceLength == 0) {
            throw std::invalid_argument(
                                        "Starttext und Kontextlaenge muessen vorhanden sein."
                                        );
        }
        
        if (!std::isfinite(temperature) || temperature < 0.0f) {
            throw std::invalid_argument("Ungueltige Temperatur.");
        }
        
        std::mt19937 generator(std::random_device{}());
        auto ids = tokenizer.encode(startText);
        
        for (std::size_t step = 0; step < maxNewTokens; ++step) {
            auto context = prepareContext(ids, maxSequenceLength);
            auto logits = model.forward(context);
            
            if (logits.size() != context.size() || logits.back().size() != tokenizer.size()) {
                throw std::runtime_error("Unerwartete Modellausgabe.");
            }
            
            std::size_t nextId = selectNextToken(logits.back(), temperature, generator);
            
            ids.push_back(nextId);
        }
        
        return tokenizer.decode(ids);
    }

}
