#pragma once

#include <optional>
#include <unordered_map>

#include "Core.h"

namespace phenex::gpu {

using Metadata = std::unordered_map<std::string, std::string>;

// Einstellungen werden im Checkpoint als Text mit ausreichender Genauigkeit abgelegt.
std::string precise(double value);

double parseReal(const Metadata& metadata, const std::string& key);

std::uint64_t parseCount(const Metadata& metadata, const std::string& key);

class AdamW {
private:
    friend class LanguageModel;
    static constexpr std::size_t settingCount = 10;

    double learningRate;
    double beta1;
    double beta2;
    double epsilon;
    double weightDecay;
    double clippingNorm;
    std::uint64_t steps = 0;

    // Reine Tensorrechnung: MLX kann diese Schritte zu GPU-Kernels verbinden.
    // Alle Werte werden uebergeben; Gewichte werden hier noch nicht ersetzt.
    static std::vector<Tensor> proposeUpdate(const std::vector<Tensor>& input);

    void checkSettings() const;

    // Aktuelle Lernrate und Bias-Korrekturen als dynamische Graph-Eingaben.
    std::vector<Tensor> stepSettings() const;

    // Ergebnis: gueltig, dann je Parameter neuer Wert, m und v.
    static std::vector<Tensor> proposeStep(
        const std::vector<Parameter*>& parameters,
        const std::vector<Tensor>& settings, std::optional<Tensor> loss,
        Device device, bool compileUpdates,
        const std::vector<Tensor>& decayFactors = {});

    void commitStep(const std::vector<Parameter*>& parameters,
                    const std::vector<Tensor>& proposal,
                    std::optional<Tensor> loss);

public:
    AdamW(double learningRate = 0.0003, double beta1 = 0.9, double beta2 = 0.999,
          double epsilon = 1e-8, double weightDecay = 0.01, double clippingNorm = 1.0);

    void setLearningRate(double newLearningRate);

    double getLearningRate() const;

    std::uint64_t stepCount() const;

    void step(const std::vector<Parameter*>& parameters, Device device,
              std::optional<Tensor> loss = std::nullopt);

    Metadata metadata() const;

    void restore(const Metadata& metadata);
};

} // namespace phenex::gpu
