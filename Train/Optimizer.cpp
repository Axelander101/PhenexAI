#include "Optimizer.h"

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace phenex::gpu {

std::string precise(double value) {
    std::ostringstream text;
    text << std::setprecision(17) << value;
    return text.str();
}

double parseReal(const Metadata& metadata, const std::string& key) {
    const std::string& text = metadata.at(key);
    std::size_t parsedCharacters = 0;
    double value = std::stod(text, &parsedCharacters);

    if (parsedCharacters != text.size() || !std::isfinite(value)) {
        throw std::runtime_error("Ungueltige Metadaten: " + key);
    }
    return value;
}

std::uint64_t parseCount(const Metadata& metadata, const std::string& key) {
    const std::string& text = metadata.at(key);
    if (text.empty() || text[0] == '-') {
        throw std::runtime_error("Ungueltiger Zaehler.");
    }

    std::size_t parsedCharacters = 0;
    auto value = std::stoull(text, &parsedCharacters);
    if (parsedCharacters != text.size()) {
        throw std::runtime_error("Ungueltiger Zaehler.");
    }
    return value;
}

std::vector<Tensor> AdamW::proposeUpdate(const std::vector<Tensor>& input) {
    const auto& value = input[0];
    const auto& rawGradient = input[1];
    const auto& previousMean = input[2];
    const auto& previousSquareMean = input[3];
    const auto& gradientScale = input[4];
    const auto& beta1 = input[5];
    const auto& beta1Complement = input[6];
    const auto& beta2 = input[7];
    const auto& beta2Complement = input[8];
    const auto& correction1 = input[9];
    const auto& correction2 = input[10];
    const auto& rate = input[11];
    const auto& epsilon = input[12];
    const auto& decay = input[13];

    auto gradient = rawGradient * gradientScale;
    auto firstMoment = previousMean * beta1 + gradient * beta1Complement;
    auto secondMoment = previousSquareMean * beta2
                      + mx::square(gradient) * beta2Complement;
    auto correctedMean = firstMoment / correction1;
    auto correctedSquareMean = secondMoment / correction2;
    auto denominator = mx::sqrt(correctedSquareMean) + epsilon;
    auto nextValue = value * decay - rate * correctedMean / denominator;
    return {nextValue, firstMoment, secondMoment};
}

void AdamW::checkSettings() const {
    bool validLearningRate = std::isfinite(learningRate) && learningRate > 0.0;
    bool validBeta1 = std::isfinite(beta1) && beta1 >= 0.0 && beta1 < 1.0;
    bool validBeta2 = std::isfinite(beta2) && beta2 >= 0.0 && beta2 < 1.0;
    bool validEpsilon = std::isfinite(epsilon) && epsilon > 0.0;
    bool validDecay = std::isfinite(weightDecay) && weightDecay >= 0.0;
    bool validClipping = std::isfinite(clippingNorm) && clippingNorm >= 0.0;

    if (!validLearningRate || !validBeta1 || !validBeta2 || !validEpsilon
        || !validDecay || !validClipping || learningRate * weightDecay >= 1.0) {
        throw std::invalid_argument("Ungueltige AdamW-Einstellungen.");
    }
}

AdamW::AdamW(double learningRate, double beta1, double beta2,
             double epsilon, double weightDecay, double clippingNorm)
    : learningRate(learningRate),
      beta1(beta1),
      beta2(beta2),
      epsilon(epsilon),
      weightDecay(weightDecay),
      clippingNorm(clippingNorm) {
    checkSettings();
}

void AdamW::setLearningRate(double newLearningRate) {
    if (!std::isfinite(newLearningRate) || newLearningRate <= 0.0
        || newLearningRate * weightDecay >= 1.0) {
        throw std::invalid_argument("Ungueltige AdamW-Lernrate.");
    }
    learningRate = newLearningRate;
}

double AdamW::getLearningRate() const {
    return learningRate;
}

std::uint64_t AdamW::stepCount() const {
    return steps;
}

std::vector<Tensor> AdamW::stepSettings() const {
    if (steps == std::numeric_limits<std::uint64_t>::max()) {
        throw std::logic_error("AdamW-Schrittzaehler ist voll.");
    }
    auto nextStep = steps + 1;
    return {
        Tensor(static_cast<float>(clippingNorm)),
        Tensor(static_cast<float>(beta1)),
        Tensor(static_cast<float>(1.0 - beta1)),
        Tensor(static_cast<float>(beta2)),
        Tensor(static_cast<float>(1.0 - beta2)),
        Tensor(static_cast<float>(1.0 - std::pow(beta1, static_cast<double>(nextStep)))),
        Tensor(static_cast<float>(1.0 - std::pow(beta2, static_cast<double>(nextStep)))),
        Tensor(static_cast<float>(learningRate)),
        Tensor(static_cast<float>(epsilon)),
        Tensor(static_cast<float>(1.0 - learningRate * weightDecay))
    };
}

std::vector<Tensor> AdamW::proposeStep(
    const std::vector<Parameter*>& parameters, const std::vector<Tensor>& settings,
    std::optional<Tensor> loss, Device device, bool compileUpdates,
    const std::vector<Tensor>& decayFactors) {
    if (parameters.empty() || settings.size() != settingCount
        || (!decayFactors.empty() && decayFactors.size() != parameters.size())) {
        throw std::logic_error("AdamW-Eingaben passen nicht.");
    }

    Tensor squaredNorm(0.0f);
    for (Parameter* parameter : parameters) {
        if (parameter->gradient.shape() != parameter->value.shape()) {
            throw std::invalid_argument("Gradientform falsch.");
        }
        squaredNorm = squaredNorm + mx::sum(mx::square(parameter->gradient));
    }
    Tensor gradientNorm = mx::sqrt(squaredNorm);
    const auto& clip = settings[0];
    auto safeNorm = mx::where(mx::greater(gradientNorm, Tensor(0.0f)),
                              gradientNorm, Tensor(1.0f));
    auto needsClipping = mx::logical_and(mx::greater(clip, Tensor(0.0f)),
                                        mx::greater(gradientNorm, clip));
    auto gradientScale = mx::where(needsClipping, clip / safeNorm, Tensor(1.0f));

    std::vector<Tensor> results;
    results.reserve(1 + parameters.size() * 3);
    results.push_back(Tensor(true));
    std::vector<Tensor> validityChecks{mx::all(mx::isfinite(gradientNorm))};
    if (loss) validityChecks.push_back(mx::all(mx::isfinite(*loss)));
    static auto compiledUpdate = mx::compile(&AdamW::proposeUpdate);

    for (std::size_t i = 0; i < parameters.size(); ++i) {
        Parameter* parameter = parameters[i];
        Tensor decayFactor = decayFactors.empty()
            ? (parameter->decay ? settings[9] : Tensor(1.0f)) : decayFactors[i];
        std::vector<Tensor> input{
            parameter->value, parameter->gradient, parameter->m, parameter->v,
            gradientScale, settings[1], settings[2], settings[3], settings[4],
            settings[5], settings[6], settings[7], settings[8],
            decayFactor
        };
        auto update = compileUpdates && device == Device::gpu
            ? compiledUpdate(input) : proposeUpdate(input);
        for (const Tensor& value : update) {
            results.push_back(value);
            validityChecks.push_back(mx::all(mx::isfinite(value)));
        }
    }
    results[0] = mx::all(mx::stack(validityChecks));
    return results;
}

void AdamW::commitStep(const std::vector<Parameter*>& parameters,
                      const std::vector<Tensor>& proposal, std::optional<Tensor> loss) {
    if (proposal.size() != 1 + parameters.size() * 3) {
        throw std::logic_error("AdamW-Ergebnis passt nicht.");
    }
    std::vector<Tensor> evaluation{proposal[0]};
    if (loss) evaluation.push_back(*loss);
    mx::eval(evaluation);
    if (!proposal[0].item<bool>()) {
        throw std::runtime_error("Loss, Gradient oder AdamW-Update ist NaN/Inf.");
    }

    // Erst nach erfolgreicher Pruefung den gesamten Zustand ersetzen.
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        parameters[i]->value = proposal[1 + 3 * i];
        parameters[i]->m = proposal[2 + 3 * i];
        parameters[i]->v = proposal[3 + 3 * i];
    }
    ++steps;
}

void AdamW::step(const std::vector<Parameter*>& parameters, Device device,
                 std::optional<Tensor> loss) {
    DeviceScope scope(device);
    auto settings = stepSettings();
    auto proposal = proposeStep(parameters, settings, loss, device, true);
    commitStep(parameters, proposal, loss);
}

Metadata AdamW::metadata() const {

    return {
        {"adamw.lr", precise(learningRate)},
        {"adamw.beta1", precise(beta1)},
        {"adamw.beta2", precise(beta2)},
        {"adamw.epsilon", precise(epsilon)},
        {"adamw.decay", precise(weightDecay)},
        {"adamw.clip", precise(clippingNorm)},
        {"adamw.steps", std::to_string(steps)}
    };
}

void AdamW::restore(const Metadata& metadata) {
    AdamW loaded(
        parseReal(metadata, "adamw.lr"),
        parseReal(metadata, "adamw.beta1"),
        parseReal(metadata, "adamw.beta2"),
        parseReal(metadata, "adamw.epsilon"),
        parseReal(metadata, "adamw.decay"),
        parseReal(metadata, "adamw.clip")
    );
    loaded.steps = parseCount(metadata, "adamw.steps");
    *this = loaded;
}

} // namespace phenex::gpu
