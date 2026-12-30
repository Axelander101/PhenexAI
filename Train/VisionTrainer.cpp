#include "VisionTrainer.h"

#include <nlohmann/json.hpp>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace phenex::gpu {
VisionTrainer::VisionTrainer(MultimodalModel& model, MultimodalDataset& training,
    const MultimodalDataset& validation, VisionFeatureCache& features, AdamW& optimizer,
    TrainingControl& control, std::string encoderFingerprint, std::size_t batchSize)
    : model(model),training(training),validation(validation),features(features),optimizer(optimizer),
      control(control),encoderFingerprint(std::move(encoderFingerprint)),batchSize(batchSize) {
    if (batchSize == 0 || batchSize > 8) throw std::invalid_argument("Bild-Batchgroesse muss zwischen 1 und 8 liegen.");
    std::unordered_set<std::string> images;
    for (std::size_t i=0;i<training.size();++i) images.insert(training.get(i).image.string());
    for (std::size_t i=0;i<validation.size();++i)
        if (images.contains(validation.get(i).image.string()))
            throw std::invalid_argument("Training und Validierung duerfen nicht dieselbe Bilddatei verwenden.");
}
void VisionTrainer::fit(std::size_t epochs, const std::filesystem::path& output,
    const std::string& dataFingerprint) {
    using Clock = std::chrono::steady_clock;
    std::size_t epoch = 1, position = 0;
    std::vector<std::size_t> order;
    double totalLoss = 0, targetCount = 0, bestLoss = std::numeric_limits<double>::infinity();
    auto latest = output / "latest", best = output / "best";
    if (std::filesystem::exists(latest/"model.json")) {
        nlohmann::json state;
        { std::ifstream input(latest/"model.json"); input >> state; }
        auto saved = state.at("training").get<Metadata>();
        if (saved.at("data") != dataFingerprint || parseCount(saved,"batch") != batchSize)
            throw std::runtime_error("Bild-Trainingsdaten oder Batchgroesse passen nicht zum Fortsetzungsstand.");
        epoch = parseCount(saved,"epoch"); position = parseCount(saved,"position");
        order = nlohmann::json::parse(saved.at("order")).get<std::vector<std::size_t>>();
        training.restoreRandomState(saved.at("random"));
        totalLoss = parseReal(saved,"totalLoss"); targetCount = parseReal(saved,"targetCount");
        if (saved.contains("bestLoss")) bestLoss = parseReal(saved,"bestLoss");
        if (epoch == 0 || position > order.size()) throw std::runtime_error("Ungueltige Bild-Trainingsposition.");
        auto sorted = order; std::sort(sorted.begin(),sorted.end());
        if (!order.empty()) {
            if (order.size() != training.size()) throw std::runtime_error("Ungueltige Bild-Trainingsreihenfolge.");
            for (std::size_t i = 0; i < sorted.size(); ++i)
                if (sorted[i] != i) throw std::runtime_error("Ungueltige Bild-Trainingsindizes.");
        }
        if (!std::isfinite(totalLoss) || !std::isfinite(targetCount) || targetCount < 0)
            throw std::runtime_error("Ungueltiger gespeicherter Bild-Loss.");
    }
    auto progress = [&](const std::string& phase) {
        control.progress(phase,epoch,position,training.size(),optimizer.stepCount(),targetCount?totalLoss/targetCount:-1);
    };
    auto metadata = [&] {
        Metadata saved{{"data",dataFingerprint},{"batch",std::to_string(batchSize)},
            {"epoch",std::to_string(epoch)},{"position",std::to_string(position)},
            {"order",nlohmann::json(order).dump()},{"random",training.randomState()},
            {"totalLoss",precise(totalLoss)},{"targetCount",precise(targetCount)}};
        if (std::isfinite(bestLoss)) saved["bestLoss"] = precise(bestLoss);
        return saved;
    };
    auto lastSave = Clock::now();
    auto save = [&] {
        progress("saving");
        model.save(latest,optimizer,encoderFingerprint,metadata());
        lastSave = Clock::now();
        std::cout << "Bild-Fortsetzungsstand gespeichert: " << latest << std::endl;
    };
    auto batch = [&](const MultimodalDataset& dataset, const std::vector<std::size_t>& indices,
        std::size_t first, std::vector<const MultimodalExample*>& examples) {
        std::vector<Tensor> encoded;
        auto count = std::min(batchSize,indices.size()-first);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& example = dataset.get(indices[first+i]);
            encoded.push_back(features.get(example.image,&control));
            examples.push_back(&example);
        }
        return mx::concatenate(encoded,0);
    };
    auto answerTokens = [](const std::vector<const MultimodalExample*>& examples) {
        double count = 0;
        for (auto* example : examples) count = std::accumulate(example->lossMask.begin(),example->lossMask.end(),count);
        return count;
    };
    auto evaluate = [&] {
        progress("validation");
        std::vector<std::size_t> indices(validation.size()); std::iota(indices.begin(),indices.end(),0);
        double lossSum = 0, count = 0;
        for (std::size_t first = 0; first < indices.size(); first += batchSize) {
            std::vector<const MultimodalExample*> examples;
            auto encoded = batch(validation,indices,first,examples);
            if (control.beforeWork(1) == 0) throw VisionTrainingStopped();
            auto start = Clock::now();
            double tokens = answerTokens(examples);
            lossSum += model.evaluateFeatures(encoded,examples)*tokens; count += tokens;
            control.completedWork(std::chrono::duration<double>(Clock::now()-start).count());
        }
        double loss = lossSum / count;
        std::cout << "Bild-Validierung: " << loss << std::endl;
        if (loss < bestLoss) { bestLoss = loss; model.save(best,optimizer,encoderFingerprint,metadata()); }
        save();
    };
    try {
        if (!std::isfinite(bestLoss)) evaluate();
        std::size_t completedEpochs = 0;
        while (epochs == 0 || completedEpochs < epochs) {
            if (order.empty()) order = training.shuffledIndices();
            while (position < order.size()) {
                progress("training");
                std::vector<const MultimodalExample*> examples;
                auto encoded = batch(training,order,position,examples);
                if (control.beforeWork(1) == 0) throw VisionTrainingStopped();
                auto start = Clock::now();
                double tokens = answerTokens(examples);
                float loss = model.trainFeatures(encoded,examples,optimizer);
                totalLoss += loss * tokens; targetCount += tokens; position += examples.size();
                control.completedWork(std::chrono::duration<double>(Clock::now()-start).count());
                progress("training");
                if (optimizer.stepCount()%20==0) std::cout << "Bild-Epoche " << epoch << " | Beispiel " << position
                    << '/' << training.size() << " | Loss " << totalLoss/targetCount << std::endl;
                if (std::chrono::duration<double>(Clock::now()-lastSave).count() >= 300) save();
            }
            evaluate();
            ++epoch; position=0; totalLoss=0; targetCount=0; order.clear(); ++completedEpochs;
            save();
        }
        control.finish("finished");
    } catch (const VisionTrainingStopped&) { save(); control.finish("stopped"); }
}
}
