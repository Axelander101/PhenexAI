#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class AdamW {
private:
    struct State {
        std::vector<float> m;
        std::vector<float> v;
    };

    double learningRate;
    double beta1;
    double beta2;
    double epsilon;
    double weightDecay;
    std::uint64_t steps = 0;
    std::map<std::string, State> states;

    void checkSettings() const {
        if (!std::isfinite(learningRate) || learningRate <= 0.0
            || !std::isfinite(beta1) || beta1 < 0.0 || beta1 >= 1.0
            || !std::isfinite(beta2) || beta2 < 0.0 || beta2 >= 1.0
            || !std::isfinite(epsilon) || epsilon <= 0.0
            || !std::isfinite(weightDecay) || weightDecay < 0.0
            || learningRate * weightDecay >= 1.0) {
            throw std::invalid_argument("Ungueltige AdamW-Einstellungen.");
        }
    }

public:
    explicit AdamW(
        double learningRate = 0.0003,
        double beta1 = 0.9,
        double beta2 = 0.999,
        double epsilon = 1e-8,
        double weightDecay = 0.01
    ) : learningRate(learningRate), beta1(beta1), beta2(beta2),
        epsilon(epsilon), weightDecay(weightDecay) {
        checkSettings();
    }

    float getLearningRate() const {
        return static_cast<float>(learningRate);
    }

    std::uint64_t stepCount() const { return steps; }

    // Genau einmal vor allen Updates eines Trainingsschritts aufrufen.
    void beginStep() {
        if (steps == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("AdamW-Schrittzaehler ist voll.");
        }
        ++steps;
    }

    void update(
        const std::string& name,
        std::vector<float>& parameter,
        const std::vector<float>& gradient,
        bool decay = true
    ) {
        if (steps == 0 || name.empty() || parameter.empty()
            || parameter.size() != gradient.size()) {
            throw std::invalid_argument("Ungueltiger AdamW-Parameter.");
        }

        for (std::size_t i = 0; i < parameter.size(); ++i) {
            if (!std::isfinite(parameter[i]) || !std::isfinite(gradient[i])) {
                throw std::runtime_error("Parameter oder Gradient ist nicht endlich.");
            }
        }

        auto& state = states[name];
        if (state.m.empty()) {
            state.m.assign(parameter.size(), 0.0f);
            state.v.assign(parameter.size(), 0.0f);
        }
        if (state.m.size() != parameter.size()
            || state.v.size() != parameter.size()) {
            throw std::invalid_argument("AdamW-Zustand passt nicht: " + name);
        }

        const double correction1 = 1.0 - std::pow(beta1, static_cast<double>(steps));
        const double correction2 = 1.0 - std::pow(beta2, static_cast<double>(steps));
        const double factor = decay ? 1.0 - learningRate * weightDecay : 1.0;

        for (std::size_t i = 0; i < parameter.size(); ++i) {
            const double g = gradient[i];
            state.m[i] = static_cast<float>(beta1 * state.m[i] + (1.0 - beta1) * g);
            state.v[i] = static_cast<float>(beta2 * state.v[i] + (1.0 - beta2) * g * g);

            const double mHat = state.m[i] / correction1;
            const double vHat = state.v[i] / correction2;
            const double value = factor * parameter[i]
                - learningRate * mHat / (std::sqrt(vHat) + epsilon);

            if (!std::isfinite(value)
                || std::abs(value) > std::numeric_limits<float>::max()
                || !std::isfinite(state.v[i])) {
                throw std::runtime_error("AdamW-Update ist nicht endlich.");
            }
            parameter[i] = static_cast<float>(value);
        }
    }

    void update(
        const std::string& name,
        std::vector<std::vector<float>>& parameter,
        const std::vector<std::vector<float>>& gradient,
        bool decay = true
    ) {
        if (parameter.size() != gradient.size()) {
            throw std::invalid_argument("AdamW-Matrixgroessen passen nicht.");
        }
        for (std::size_t row = 0; row < parameter.size(); ++row) {
            update(name + "/" + std::to_string(row), parameter[row], gradient[row], decay);
        }
    }

    void save(const std::string& path) const {
        std::ofstream file(path);
        if (!file) throw std::runtime_error("AdamW-Datei konnte nicht erstellt werden.");

        file << std::setprecision(std::numeric_limits<double>::max_digits10);
        file << "PHENEX_ADAMW_1\n" << learningRate << ' ' << beta1 << ' '
             << beta2 << ' ' << epsilon << ' ' << weightDecay << '\n'
             << steps << ' ' << states.size() << '\n';

        for (const auto& entry : states) {
            file << std::quoted(entry.first) << ' ' << entry.second.m.size() << '\n';
            for (float value : entry.second.m) file << value << ' ';
            file << '\n';
            for (float value : entry.second.v) file << value << ' ';
            file << '\n';
        }
        file.close();
        if (!file) throw std::runtime_error("Fehler beim Speichern von AdamW.");
    }

    void load(const std::string& path) {
        std::ifstream file(path);
        std::string version;
        double lr, b1, b2, eps, wd;
        std::uint64_t countSteps;
        std::size_t countStates;
        if (!(file >> version >> lr >> b1 >> b2 >> eps >> wd >> countSteps >> countStates)
            || version != "PHENEX_ADAMW_1") {
            throw std::runtime_error("Ungueltige AdamW-Datei.");
        }

        AdamW loaded(lr, b1, b2, eps, wd);
        loaded.steps = countSteps;
        for (std::size_t n = 0; n < countStates; ++n) {
            std::string name;
            std::size_t size;
            if (!(file >> std::quoted(name) >> size) || name.empty() || size == 0
                || loaded.states.count(name) != 0) {
                throw std::runtime_error("Ungueltiger AdamW-Zustand.");
            }
            State state;
            state.m.resize(size);
            state.v.resize(size);
            for (float& value : state.m) {
                if (!(file >> value) || !std::isfinite(value)) {
                    throw std::runtime_error("Ungueltiger AdamW-Mittelwert.");
                }
            }
            for (float& value : state.v) {
                if (!(file >> value) || !std::isfinite(value) || value < 0.0f) {
                    throw std::runtime_error("Ungueltiges AdamW-Quadratmittel.");
                }
            }
            loaded.states.emplace(name, std::move(state));
        }
        *this = std::move(loaded);
    }
};
