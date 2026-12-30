#include "Trainer.h"
#include "TrainingControl.h"
#include "Dataset.h"
#include "LanguageModel.h"
#include "Optimizer.h"
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>

namespace phenex::gpu {
void Trainer::fitBackground(TrainingControl& control, const std::string& latest,
    const std::string& best, const std::string& dataSignature, const Metadata& saved,
    std::size_t epochs, std::size_t evaluationEvery, double saveEverySeconds) {
    using Clock = std::chrono::steady_clock;
    std::uint64_t epoch = 1, examples = 0, batches = 0;
    double totalLoss = 0, bestLoss = std::numeric_limits<double>::infinity();
    if (trainingSize() == 0 || validation.size() == 0)
        throw std::invalid_argument("Training und Validierung duerfen nicht leer sein.");
    if (saved.contains("background/version")) {
        if (saved.at("background/version") != "1" || saved.at("background/data") != dataSignature
            || parseCount(saved, "background/batch") != batchSize)
            throw std::runtime_error("Fortsetzungsdaten passen nicht. Anderen Ausgabeordner waehlen.");
        epoch = parseCount(saved, "background/epoch");
        examples = parseCount(saved, "background/examples");
        batches = parseCount(saved, "background/batches");
        totalLoss = parseReal(saved, "background/totalLoss");
        if (saved.contains("background/bestLoss")) bestLoss = parseReal(saved, "background/bestLoss");
        auto savedPercent = saved.contains("background/extraPercent") ? parseCount(saved, "background/extraPercent") : 0;
        if (savedPercent != extraPercent)
            throw std::runtime_error("Mischanteil geaendert. Neuen Ausgabeordner waehlen.");
        training.restoreRandomState(saved.at("background/random"));
        if (extraTraining) extraTraining->restoreRandomState(saved.at("background/extraRandom"));
        if (epoch == 0 || examples > trainingSize() || !std::isfinite(totalLoss) || totalLoss < 0)
            throw std::runtime_error("Ungueltiger Trainingsfortschritt.");
    }
    auto progress = [&](const std::string& phase) {
        control.progress(phase, epoch, examples, trainingSize(), optimizer.stepCount(),
                         examples ? totalLoss / examples : -1);
    };
    auto metadata = [&] {
        Metadata m{{"background/version", "1"}, {"background/data", dataSignature},
            {"background/batch", std::to_string(batchSize)}, {"background/epoch", std::to_string(epoch)},
            {"background/examples", std::to_string(examples)}, {"background/batches", std::to_string(batches)},
            {"background/totalLoss", precise(totalLoss)}, {"background/random", training.randomState()}};
        if (extraTraining) {
            m["background/extraPercent"] = std::to_string(extraPercent);
            m["background/extraRandom"] = extraTraining->randomState();
        }
        if (std::isfinite(bestLoss)) m["background/bestLoss"] = precise(bestLoss);
        return m;
    };
    auto lastSave = Clock::now();
    auto save = [&] {
        progress("saving");
        model.save(latest, &optimizer, metadata());
        lastSave = Clock::now();
        std::cout << "Fortsetzungsstand gespeichert: " << latest << std::endl;
    };
    auto evaluate = [&](const Dataset& data) -> std::optional<double> {
        progress("validation");
        double sum = 0;
        std::size_t first = 0;
        while (first < data.size()) {
            auto count = control.beforeWork(std::min(batchSize, data.size() - first));
            if (!count) return std::nullopt;
            auto start = Clock::now();
            auto batch = data.validationBatch(first, count);
            sum += model.evaluateBatch(batch.inputs, batch.targets) * count;
            first += count;
            control.completedWork(std::chrono::duration<double>(Clock::now() - start).count());
        }
        return sum / data.size();
    };
    auto validation = [&]() -> std::optional<double> {
        auto primary = evaluate(this->validation);
        if (!primary || !extraValidation) return primary;
        auto secondary = evaluate(*extraValidation);
        if (!secondary) return std::nullopt;
        std::cout << "Validierung Sprache: " << *primary << " | Programmieren: " << *secondary << std::endl;
        double weight = extraPercent / 100.0;
        return (1 - weight) * *primary + weight * *secondary;
    };
    auto checkBest = [&]() -> bool {
        auto loss = validation();
        if (!loss) return false;
        std::cout << "Validierung: " << *loss << std::endl;
        if (*loss < bestLoss) {
            bestLoss = *loss;
            model.save(best, &optimizer, metadata());
        }
        save();
        return true;
    };
    // Bei bestehendem Stand nicht jedes Mal dieselbe volle Validierung wiederholen.
    if (!std::isfinite(bestLoss) && !checkBest()) {
        save(); control.finish("stopped"); return;
    }
    std::size_t finishedEpochs = 0;
    while (epochs == 0 || finishedEpochs < epochs) {
        while (examples < trainingSize()) {
            progress("training");
            auto count = std::min(batchSize, trainingSize() - static_cast<std::size_t>(examples));
            auto randomBefore = training.randomState();
            auto extraRandomBefore = extraTraining ? extraTraining->randomState() : "";
            auto batch = trainingBatch(count, (epoch - 1) * trainingSize() + examples);
            updateLearningRate();
            auto loss = model.trainAccumulated(batch.inputs, batch.targets, optimizer,
                [&](std::size_t remaining) { return control.beforeWork(remaining); },
                [&](double seconds) { control.completedWork(seconds); });
            if (!loss) {
                // Noch nicht aktualisierte Mikrobatches werden beim Fortsetzen wiederholt.
                training.restoreRandomState(randomBefore);
                if (extraTraining) extraTraining->restoreRandomState(extraRandomBefore);
                save(); control.finish("stopped"); return;
            }
            totalLoss += *loss * count;
            examples += count;
            ++batches;
            progress("training");
            if (batches % 100 == 0) std::cout << "Epoche " << epoch << " | Fenster " << examples
                << '/' << trainingSize() << " | Training: " << totalLoss / examples << std::endl;
            if (std::chrono::duration<double>(Clock::now() - lastSave).count() >= saveEverySeconds) save();
            if (evaluationEvery && batches % evaluationEvery == 0 && examples < trainingSize()) {
                if (!checkBest()) { save(); control.finish("stopped"); return; }
            }
        }
        if (!checkBest()) { save(); control.finish("stopped"); return; }
        ++epoch; examples = 0; batches = 0; totalLoss = 0;
        ++finishedEpochs;
        save();
    }
    control.finish("finished");
}
}
