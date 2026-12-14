#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

inline std::vector<float> softmax(const std::vector<float>& logits) {
    if (logits.empty()) {
        throw std::invalid_argument("Softmax-Eingabe ist leer");
    }

    const float maximum =
        *std::max_element(logits.begin(), logits.end());

    std::vector<float> result;
    float sum = 0.0f;

    for (float value : logits) {
        float exponential = std::exp(value - maximum);
        result.push_back(exponential);
        sum += exponential;
    }

    for (float& value : result) {
        value /= sum;
    }

    return result;
}
