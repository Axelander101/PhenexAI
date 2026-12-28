#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>

#include "Tokenizer.h"
#include "Generation.h"
#include "Dataset.h"
#include "LanguageModel.h"
#include "Optimizer.h"
#include "Trainer.h"

using namespace phenex::gpu;
using TokenBatch = std::vector<std::vector<std::size_t>>;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("TEST FEHLGESCHLAGEN: " + message);
    }
}

void requireClose(const Tensor& actual, const Tensor& expected,
                  double relativeTolerance = 1e-3, double absoluteTolerance = 1e-4) {
    require(actual.shape() == expected.shape(), "Tensorformen");
    bool equal = mx::allclose(actual, expected, relativeTolerance,
                              absoluteTolerance, false, Device::cpu).item<bool>();
    require(equal, "Tensorwerte");
}

void testFeedForward() {
    FeedForward feedForward(8, 16, "ff", Device::gpu);
    auto input = normal({2, 3, 8}, 1.0f, Device::gpu);
    auto cpuOutput = feedForward.forward(input, Device::cpu);
    auto gpuOutput = feedForward.forward(input, Device::gpu);

    requireClose(cpuOutput, gpuOutput);
    require(gpuOutput.shape() == mx::Shape({2, 3, 8}), "FF Batchform");

    bool rejected = false;
    try {
        feedForward.forward(mx::zeros({2, 3, 7}));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Falsche FF-Breite abgelehnt");
    std::cout << "PASS: FeedForward CPU/GPU, Batches und Groessenpruefung\n";
}

void testModelAndGradients(LanguageModel& model, LanguageModel& reference,
                           const TokenBatch& inputs, const TokenBatch& targets) {
    requireClose(model.forwardBatch(inputs), reference.forwardBatch(inputs));

    double batchLoss = model.evaluateBatch(inputs, targets);
    double singleLoss = (model.evaluateLoss(inputs[0], targets[0])
                       + model.evaluateLoss(inputs[1], targets[1])) / 2.0;
    require(std::abs(batchLoss - singleLoss) < 1e-4,
            "Batch-Loss ist Mittel der Einzelfaelle");

    float gpuLoss = model.gradients(inputs, targets);
    float cpuLoss = reference.gradients(inputs, targets);
    require(std::abs(gpuLoss - cpuLoss) < 1e-4, "CPU/GPU-Loss");

    auto gpuParameters = model.parameters();
    auto cpuParameters = reference.parameters();
    require(gpuParameters.size() == cpuParameters.size(), "Parameteranzahl");
    for (std::size_t i = 0; i < gpuParameters.size(); ++i) {
        requireClose(gpuParameters[i]->gradient, cpuParameters[i]->gradient,
                     3e-3, 3e-4);
    }
    std::cout << "PASS: Gesamtes Modell CPU/GPU inkl. aller Gradienten und Batch-Loss\n";
}

void testNumericalGradients(LanguageModel& reference,
                            const TokenBatch& inputs, const TokenBatch& targets) {
    DeviceScope scope(Device::cpu);
    const float epsilon = 0.0002f;

    // Pro Parametergruppe die Stelle mit dem groessten Gradienten pruefen.
    for (Parameter* parameter : reference.parameters()) {
        auto flatGradient = mx::reshape(parameter->gradient, {-1});
        auto index = mx::argmax(mx::abs(flatGradient)).item<std::uint32_t>();
        float analytic = mx::take(flatGradient, static_cast<int>(index), 0).item<float>();

        Tensor original = parameter->value;
        auto indices = mx::arange(static_cast<int>(original.size()), mx::uint32);
        auto mask = mx::astype(mx::equal(indices, Tensor(index)), mx::float32);
        auto flatValue = mx::reshape(original, {-1});

        parameter->value = mx::reshape(flatValue + mask * Tensor(epsilon), original.shape());
        float plus = reference.evaluateBatch(inputs, targets);
        parameter->value = mx::reshape(flatValue - mask * Tensor(epsilon), original.shape());
        float minus = reference.evaluateBatch(inputs, targets);
        parameter->value = original;

        float numerical = (plus - minus) / (2.0f * epsilon);
        float tolerance = 0.006f + 0.025f * std::abs(numerical);
        require(std::abs(analytic - numerical) < tolerance,
                "Numerischer Gradient: " + parameter->name
                + " analytic=" + std::to_string(analytic)
                + " numerical=" + std::to_string(numerical));
    }
    std::cout << "PASS: Numerische Gradientenstichprobe fuer JEDE Parametergruppe\n";
}

void testCausalMask(LanguageModel& model) {
    auto original = model.forward({72, 101, 108, 108});
    auto changedLastToken = model.forward({72, 101, 108, 32});
    Tensor earlierPositions({0, 1, 2}, mx::int32);
    requireClose(mx::take(original, earlierPositions, 0),
                 mx::take(changedLastToken, earlierPositions, 0), 0, 1e-6);
    std::cout << "PASS: Kausale Maske verhindert Zukunftsinformation\n";
}

void testAdamW() {
    Parameter scalar("scalar", Tensor({1.0f}), true, Device::gpu);
    scalar.gradient = Tensor({2.0f});
    AdamW optimizer(0.1, 0.9, 0.999, 1e-8, 0.01, 0);
    optimizer.step({&scalar}, Device::gpu);
    require(std::abs(scalar.value.item<float>() - 0.899f) < 1e-6, "AdamW-Zahlenwert");

    auto firstMoment = scalar.m;
    auto secondMoment = scalar.v;
    optimizer.setLearningRate(0.01);
    require(optimizer.stepCount() == 1, "Lernratenwechsel behaelt Schrittzaehler");
    requireClose(scalar.m, firstMoment, 0, 0);
    requireClose(scalar.v, secondMoment, 0, 0);
    optimizer.step({&scalar}, Device::gpu);
    require(std::abs(scalar.value.item<float>() - 0.8889101f) < 1e-6,
            "AdamW setzt mit neuer Lernrate und vorhandenen Momenten fort");

    for (double invalidRate : {0.0, -1.0, 100.0,
                              std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
        auto previousMetadata = optimizer.metadata();
        bool rejected = false;
        try {
            optimizer.setLearningRate(invalidRate);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "Ungueltige Lernrate abgelehnt");
        require(optimizer.metadata() == previousMetadata,
                "Ungueltige Lernrate veraendert AdamW-Zustand nicht");
    }

    Parameter bias("bias", Tensor({1.0f}), false, Device::gpu);
    bias.gradient = Tensor({0.0f});
    AdamW biasOptimizer(0.1, 0.9, 0.999, 1e-8, 0.01, 0);
    biasOptimizer.step({&bias}, Device::gpu);
    require(bias.value.item<float>() == 1.0f, "Bias ohne Decay");
    std::cout << "PASS: AdamW inkl. Bias-Korrektur und Decay-Ausnahmen\n";
}

void testLearningAndCheckpoints(LanguageModel& model, const TokenBatch& inputs,
                                const TokenBatch& targets,
                                const std::filesystem::path& folder) {
    AdamW optimizer(0.001);
    float before = model.evaluateBatch(inputs, targets);
    for (int step = 0; step < 150; ++step) {
        model.trainBatch(inputs, targets, optimizer);
    }
    float after = model.evaluateBatch(inputs, targets);
    require(after < before * 0.5f, "Lerntest");
    require(optimizer.stepCount() == 150, "Ein Optimiererschritt pro Batch");

    auto checkpoint = (folder / "trained.safetensors").string();
    model.save(checkpoint, &optimizer);
    LanguageModel loaded(256, 8, 16, 8, Device::gpu, model.blockCount(), 4);
    AdamW restored;
    loaded.load(checkpoint, &restored);
    requireClose(model.forwardBatch(inputs), loaded.forwardBatch(inputs), 0, 0);

    // Fortsetzen mit kleinerer Lernrate nach dem Laden des AdamW-Zustands.
    optimizer.setLearningRate(0.0001);
    restored.setLearningRate(0.0001);
    require(restored.stepCount() == 150, "Lernratenwechsel nach Laden behaelt Zaehler");
    require(std::abs(parseReal(restored.metadata(), "adamw.lr") - 0.0001) < 1e-12,
            "Neue Lernrate nach Laden aktiv");

    for (int step = 0; step < 3; ++step) {
        model.trainBatch(inputs, targets, optimizer);
        loaded.trainBatch(inputs, targets, restored);
    }
    requireClose(model.forwardBatch(inputs), loaded.forwardBatch(inputs), 1e-5, 1e-5);
    require(restored.stepCount() == 153, "Schrittzaehler wiederhergestellt");
    std::cout << "PASS: Lernen " << before << " -> " << after
              << ", Checkpoint und identisches Fortsetzen\n";

    // Defektes Laden darf den bisherigen Modellzustand nicht aendern.
    auto brokenCheckpoint = (folder / "broken.safetensors").string();
    {
        std::ofstream file(brokenCheckpoint, std::ios::binary);
        file << "broken";
    }
    auto previousOutput = loaded.forwardBatch(inputs);
    bool rejected = false;
    try {
        loaded.load(brokenCheckpoint, &restored);
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected, "Defekter Checkpoint abgelehnt");
    requireClose(previousOutput, loaded.forwardBatch(inputs), 0, 0);

    // Fehlgeschlagenes Speichern darf die alte Datei nicht zerstoeren.
    Parameter* parameter = loaded.parameters().back();
    auto originalValue = parameter->value;
    parameter->value = mx::full(originalValue.shape(),
                               Tensor(std::numeric_limits<float>::quiet_NaN()));
    rejected = false;
    try {
        loaded.save(checkpoint, &restored);
    } catch (const std::exception&) {
        rejected = true;
    }
    parameter->value = originalValue;
    require(rejected, "NaN wird nicht gespeichert");
    loaded.load(checkpoint, &restored);
    require(restored.stepCount() == 150,
            "Alter Checkpoint nach fehlgeschlagenem Speichern erhalten");
    std::cout << "PASS: Fehlerhafte Checkpoints abgefangen; alter Stand bleibt erhalten\n";
}

void testLegacyFormatAndGeneration(LanguageModel& model, const TokenBatch& inputs,
                                   const std::filesystem::path& folder) {
    auto filename = (folder / "legacy.txt").string();
    auto before = model.forwardBatch(inputs);
    bool rejected = false;
    try { model.importCPU(filename); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "Altes CPU-Format wegen Architekturwechsel abgelehnt");
    rejected = false;
    try { model.exportCPU(filename); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected && !std::filesystem::exists(filename), "Kein falsches Legacy-Format geschrieben");
    requireClose(before, model.forwardBatch(inputs), 0, 0);
    require(generate(model, "Hell", 3, 0.0f).size() == 7, "Generierung");
    std::cout << "PASS: Legacy-Schutz und GPU-Generierung\n";
}

void testOriginalCPUFixture(const std::string& filename) {
    LanguageModel model(256, 8, 16, 8, Device::gpu);
    bool rejected = false;
    try { model.importCPU(filename); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "CPU-Fixture der alten Architektur abgelehnt");

}

void testBlockConfiguration() {
    bool rejected = false;
    try {
        LanguageModel invalid(256, 8, 16, 8, Device::gpu, 0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Modell ohne Bloecke abgelehnt");

    LanguageModel small(256, 8, 16, 8, Device::gpu, 2);
    require(small.blockCount() == 2 && small.parameterCount() == 5672,
            "Zwei-Block-Parameterzahl");
    std::set<std::string> names;
    for (Parameter* parameter : small.parameters()) {
        require(names.insert(parameter->name).second, "Eindeutige Parameternamen");
    }
    require(names.count("blocks/0/attention/Wq") == 1
            && names.count("blocks/1/attention/Wq") == 1,
            "Beide Bloecke haben eigene Attention-Gewichte");

    LanguageModel actualSize(256, 256, 1280, 128, Device::gpu, 2);
    require(actualSize.parameterCount() == 2622976, "Parameterzahl des neuen Phenex");
    std::cout << "PASS: Zwei getrennte Bloecke, eindeutige Namen und Parameterzahlen\n";
}

void testBlockCheckpointMetadata(LanguageModel& model, const TokenBatch& inputs,
                                 const std::filesystem::path& folder) {
    auto filename = (folder / "two-blocks.safetensors").string();
    model.save(filename);
    auto [tensors, metadata] = mx::load_safetensors(filename, Device::cpu);
    require(metadata.at("format") == "PHENEX_GPU_3"
            && parseCount(metadata, "blocks") == 2, "Blockzahl im Checkpoint");

    // Unterschiedliche Norm-Einstellungen pro Block muessen erhalten bleiben.
    metadata["block.0.eps1"] = precise(1e-4);
    metadata["block.0.eps2"] = precise(2e-4);
    metadata["block.1.eps1"] = precise(3e-4);
    metadata["block.1.eps2"] = precise(4e-4);
    auto customFile = (folder / "custom-norms.safetensors").string();
    mx::save_safetensors(customFile, tensors, metadata);
    LanguageModel loaded(256, 8, 16, 8, Device::gpu, 2, 4);
    loaded.load(customFile);
    auto expectedOutput = loaded.forwardBatch(inputs);
    loaded.save(filename);
    auto [savedTensors, savedMetadata] = mx::load_safetensors(filename, Device::cpu);
    for (const std::string key : {"block.0.eps1", "block.0.eps2", "block.1.eps1", "block.1.eps2"}) {
        require(std::abs(parseReal(savedMetadata, key) - parseReal(metadata, key)) < 1e-9,
                "Norm-Einstellung gespeichert: " + key);
    }
    LanguageModel restored(256, 8, 16, 8, Device::gpu, 2, 4);
    restored.load(filename);
    requireClose(expectedOutput, restored.forwardBatch(inputs), 0, 0);

    LanguageModel oneBlock(256, 8, 16, 8, Device::gpu, 1);
    auto previous = oneBlock.forwardBatch(inputs);
    bool rejected = false;
    try {
        oneBlock.load(filename);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "Zwei-Block-Checkpoint in Ein-Block-Modell abgelehnt");
    requireClose(previous, oneBlock.forwardBatch(inputs), 0, 0);

    auto oneBlockFile = (folder / "one-block.safetensors").string();
    oneBlock.save(oneBlockFile);
    auto [oneTensors, oneMetadata] = mx::load_safetensors(oneBlockFile, Device::cpu);
    require(oneMetadata.at("format") == "PHENEX_GPU_3", "Auch ein Block verwendet neues Format");
    LanguageModel legacyRestored(256, 8, 16, 8, Device::gpu, 1);
    legacyRestored.load(oneBlockFile);
    requireClose(previous, legacyRestored.forwardBatch(inputs), 0, 0);
    previous = restored.forwardBatch(inputs);
    rejected = false;
    try {
        restored.load(oneBlockFile);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "Ein-Block-Checkpoint in Zwei-Block-Modell abgelehnt");
    requireClose(previous, restored.forwardBatch(inputs), 0, 0);

    // Auch ungueltige Norm-Einstellungen duerfen kein halbes Laden ausloesen.
    metadata["block.1.eps2"] = "1e300";
    mx::save_safetensors(customFile, tensors, metadata);
    rejected = false;
    try {
        restored.load(customFile);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "Zu grosses Epsilon abgelehnt");
    requireClose(previous, restored.forwardBatch(inputs), 0, 0);
    std::cout << "PASS: Blockzahl, alle Norm-Einstellungen und sichere Formatpruefung\n";
}

void testPreviousGPUCheckpoint(const std::string& filename) {
    // Diese Datei wurde noch vom bisherigen Ein-Block-Code gespeichert.
    LanguageModel model(256, 8, 16, 8, Device::gpu, 1);
    AdamW optimizer;
    auto before = model.forward({72, 101, 108, 108});
    bool rejected = false;
    try { model.load(filename, &optimizer); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected && optimizer.stepCount() == 0, "Alter GPU-Checkpoint sicher abgelehnt");
    requireClose(before, model.forward({72, 101, 108, 108}), 0, 0);

}

void testByteDataset(const std::filesystem::path& folder) {
    auto filename = (folder / "bytes.bin").string();
    std::vector<unsigned char> bytes(1024);
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = i % 256;
    {
        std::ofstream file(filename, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    constexpr std::size_t context = 17;
    Dataset dataset(filename, context, 42);
    require(dataset.size() == 60, "Fensterzahl des Byte-Datensatzes");
    std::mt19937 reference(42);
    std::uniform_int_distribution<std::size_t> start(0, bytes.size() - context - 1);
    for (int step = 0; step < 7; ++step) {
        auto batch = dataset.randomBatch(32);
        for (std::size_t row = 0; row < batch.inputs.size(); ++row) {
            auto offset = start(reference);
            for (std::size_t t = 0; t < context; ++t) {
                require(batch.inputs[row][t] == bytes[offset + t], "Eingabe-Byte unveraendert");
                require(batch.targets[row][t] == bytes[offset + t + 1], "Ziel-Byte unveraendert");
            }
        }
    }
    auto validation = dataset.validationBatch(58, 10);
    require(validation.inputs.size() == 2, "Letzter Validierungsbatch begrenzt");
    for (std::size_t row = 0; row < validation.inputs.size(); ++row) {
        for (std::size_t t = 0; t < context; ++t) {
            require(validation.inputs[row][t] == bytes[(58 + row) * context + t],
                    "Feste Validierungsfenster unveraendert");
            require(validation.targets[row][t] == bytes[(58 + row) * context + t + 1],
                    "Validierungsziele um ein Byte verschoben");
        }
    }
    bool rejected = false;
    try {
        Dataset tooShort(filename, bytes.size());
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "Zu kurze Datei abgelehnt");
    std::cout << "PASS: Speicherarmer Byte-Lader, alle Bytewerte und identische Fenster\n";
}

void testLearningRateSchedule(const std::filesystem::path& folder) {
    auto textFile = (folder / "schedule-data.txt").string();
    {
        // Identische Fenster machen den Vergleich unabhaengig vom Dataset-RNG.
        std::ofstream text(textFile, std::ios::binary);
        text << std::string(25, 'A');
    }
    Dataset training(textFile, 4);
    Dataset validation(textFile, 4);
    LanguageModel boundaryModel(256, 8, 16, 4, Device::gpu);
    AdamW boundaryOptimizer(0.001);
    Trainer boundaries(boundaryModel, training, validation, boundaryOptimizer, 2);

    const std::vector<std::pair<std::uint64_t, double>> cases{
        {0, 0.0005}, {1, 0.00075}, {2, 0.001}, {3, 0.000875},
        {4, 0.00075}, {6, 0.0005}, {100, 0.0005}
    };
    for (const auto& [steps, expectedRate] : cases) {
        auto state = boundaryOptimizer.metadata();
        state["adamw.steps"] = std::to_string(steps);
        boundaryOptimizer.restore(state);
        boundaries.setLearningRateSchedule(0.001, 0.0005, 2, 4);
        require(std::abs(boundaryOptimizer.getLearningRate() - expectedRate) < 1e-12,
                "Lernratenplan: Warmup, Absenkung und Untergrenze");
        require(boundaryOptimizer.stepCount() == steps, "Zeitplan behaelt Schrittzaehler");
    }
    auto previousState = boundaryOptimizer.metadata();
    bool rejected = false;
    try {
        boundaries.setLearningRateSchedule(0.001, 0.0005, 2, 0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && boundaryOptimizer.metadata() == previousState,
            "Ungueltiger Lernratenplan veraendert Zustand nicht");
    rejected = false;
    try {
        boundaries.setLearningRateSchedule(std::numeric_limits<double>::quiet_NaN(),
                                            0.0005, 2, 4);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && boundaryOptimizer.metadata() == previousState,
            "NaN im Zeitplan abgelehnt");

    auto initial = (folder / "schedule-initial.safetensors").string();
    auto continuousFile = (folder / "schedule-continuous.safetensors").string();
    auto resumedFile = (folder / "schedule-resumed.safetensors").string();
    LanguageModel continuous(256, 8, 16, 4, Device::gpu);
    continuous.save(initial);
    AdamW continuousOptimizer(0.001);
    Trainer fullRun(continuous, training, validation, continuousOptimizer, 2);
    fullRun.setLearningRateSchedule(0.001, 0.0005, 2, 4);
    fullRun.fit(2, continuousFile, 0);
    require(continuousOptimizer.stepCount() == 6, "Sechs Updates ueber zwei Epochen");

    LanguageModel interrupted(256, 8, 16, 4, Device::gpu);
    interrupted.load(initial);
    AdamW firstOptimizer(0.001);
    Trainer firstRun(interrupted, training, validation, firstOptimizer, 2);
    firstRun.setLearningRateSchedule(0.001, 0.0005, 2, 4);
    firstRun.fit(1, resumedFile, 0);
    require(firstOptimizer.stepCount() == 3, "Drei Updates vor Unterbrechung");

    LanguageModel resumed(256, 8, 16, 4, Device::gpu);
    AdamW restored;
    resumed.load(resumedFile, &restored);
    Trainer secondRun(resumed, training, validation, restored, 2);
    secondRun.setLearningRateSchedule(0.001, 0.0005, 2, 4);
    require(restored.stepCount() == 3
            && std::abs(restored.getLearningRate() - 0.000875) < 1e-12,
            "Zeitplan setzt nach Laden an der richtigen Stelle fort");
    secondRun.fit(1, resumedFile, 0);
    require(restored.stepCount() == 6, "Zeitplan laeuft ueber Programmgrenze weiter");
    require(std::abs(restored.getLearningRate() - 0.0005) < 1e-12,
            "Endlernrate nach Fortsetzung erreicht");

    auto uninterruptedParameters = continuous.parameters();
    auto resumedParameters = resumed.parameters();
    for (std::size_t i = 0; i < uninterruptedParameters.size(); ++i) {
        requireClose(uninterruptedParameters[i]->value, resumedParameters[i]->value, 1e-5, 1e-5);
        requireClose(uninterruptedParameters[i]->m, resumedParameters[i]->m, 1e-5, 1e-5);
        requireClose(uninterruptedParameters[i]->v, resumedParameters[i]->v, 1e-5, 1e-5);
    }
    std::cout << "PASS: Lernratenplan, Epochenwechsel und identische Checkpoint-Fortsetzung\n";
}

void testAtomicOptimizerValidation() {
    for (int scenario = 0; scenario < 4; ++scenario) {
        Parameter parameter("checked", Tensor({1.0f}), true, Device::gpu);
        parameter.gradient = Tensor({2.0f});
        AdamW optimizer(0.001);
        Tensor loss(1.0f);
        if (scenario == 0) loss = Tensor(std::numeric_limits<float>::quiet_NaN());
        if (scenario == 1) parameter.gradient = Tensor({1e30f}); // Norm laeuft ueber.
        if (scenario == 2) parameter.gradient = Tensor({std::numeric_limits<float>::quiet_NaN()});
        if (scenario == 3) {
            parameter.gradient = Tensor({0.0f});
            parameter.m = Tensor({-std::numeric_limits<float>::max()});
        }
        auto originalValue = parameter.value;
        auto originalMean = parameter.m;
        auto originalSquareMean = parameter.v;
        auto originalMetadata = optimizer.metadata();
        bool rejected = false;
        try {
            optimizer.step({&parameter}, Device::gpu, loss);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "Nichtendlicher Loss, Norm oder Update abgelehnt");
        requireClose(originalValue, parameter.value, 0, 0);
        requireClose(originalMean, parameter.m, 0, 0);
        requireClose(originalSquareMean, parameter.v, 0, 0);
        require(optimizer.metadata() == originalMetadata,
                "Fehlgeschlagenes GPU-Update veraendert AdamW nicht");
    }
    Parameter valid("valid", Tensor({1.0f}), true, Device::gpu);
    valid.gradient = Tensor({2.0f});
    AdamW optimizer(0.001);
    optimizer.step({&valid}, Device::gpu, Tensor(1.0f));
    require(optimizer.stepCount() == 1
            && std::abs(valid.value.item<float>() - 0.99899f) < 1e-6,
            "Gemeinsam ausgewerteter gueltiger Loss erlaubt ein Update");
    std::cout << "PASS: Gemeinsame GPU-Auswertung behaelt NaN/Inf-Pruefungen und atomare Updates\n";
}


void compareTrainingState(LanguageModel& actual, LanguageModel& expected) {
    auto a = actual.parameters();
    auto b = expected.parameters();
    require(a.size() == b.size(), "Gleiche Parameterzahl nach kompiliertem Schritt");
    for (std::size_t i = 0; i < a.size(); ++i) {
        requireClose(a[i]->value, b[i]->value, 2e-3, 2e-5);
        requireClose(a[i]->gradient, b[i]->gradient, 2e-3, 2e-5);
        requireClose(a[i]->m, b[i]->m, 2e-3, 2e-5);
        requireClose(a[i]->v, b[i]->v, 2e-3, 2e-5);
    }
}

void testCompiledTraining(const std::filesystem::path& folder) {
    LanguageModel compiled(256, 8, 16, 8, Device::gpu, 2, 4);
    LanguageModel direct(256, 8, 16, 8, Device::gpu, 2, 4);
    direct.setCompiledTraining(false);
    require(compiled.usesCompiledTraining() && !direct.usesCompiledTraining(),
            "GPU-Trainingskompilierung ist gezielt umschaltbar");
    AdamW compiledOptimizer(0.002, 0.9, 0.999, 1e-8, 0.03, 0.1);
    AdamW directOptimizer = compiledOptimizer;
    auto file = (folder / "compiled-step.safetensors").string();
    compiled.save(file, &compiledOptimizer);
    direct.load(file, &directOptimizer);

    TokenBatch inputs{{72, 101, 108, 108}, {101, 108, 108, 111}};
    TokenBatch targets{{101, 108, 108, 111}, {108, 108, 111, 32}};
    for (int step = 0; step < 7; ++step) {
        if (step == 2) {
            // Bestehenden Compiler-Cache mit geaenderten Eingaben verwenden.
            compiledOptimizer.setLearningRate(0.0002);
            directOptimizer.setLearningRate(0.0002);
            for (LanguageModel* model : {&compiled, &direct}) {
                model->parameters()[2]->decay = true;
                for (auto parameter : model->parameters()) {
                    parameter->value = parameter->value + Tensor(0.001f);
                }
            }
        }
        if (step == 3) {
            for (AdamW* optimizer : {&compiledOptimizer, &directOptimizer}) {
                auto metadata = optimizer->metadata();
                metadata["adamw.beta1"] = "0.8";
                metadata["adamw.beta2"] = "0.95";
                metadata["adamw.epsilon"] = "0.000001";
                metadata["adamw.clip"] = "0";
                metadata["adamw.decay"] = "0.04";
                optimizer->restore(metadata);
            }
        }
        TokenBatch x = step == 4 ? TokenBatch{{1, 2, 3}} : inputs;
        TokenBatch y = step == 4 ? TokenBatch{{2, 3, 4}} : targets;
        float compiledLoss = compiled.trainBatch(x, y, compiledOptimizer);
        float directLoss = direct.trainBatch(x, y, directOptimizer);
        require(std::abs(compiledLoss - directLoss) < 1e-4,
                "Kompilierter und direkter Batch-Loss stimmen ueberein");
        require(compiledOptimizer.metadata() == directOptimizer.metadata(),
                "Lernrate, AdamW-Einstellungen und Schrittzaehler bleiben dynamisch");
        compareTrainingState(compiled, direct);
        (void)compiled.evaluateBatch(inputs, targets);
    }

    // Kopieren/Bewegen darf keinen Verweis auf das urspruengliche this behalten.
    LanguageModel copied = compiled;
    LanguageModel moved = std::move(copied);
    AdamW movedOptimizer = compiledOptimizer;
    float movedLoss = moved.trainBatch(inputs, targets, movedOptimizer);
    float originalLoss = compiled.trainBatch(inputs, targets, compiledOptimizer);
    require(std::abs(movedLoss - originalLoss) < 1e-4,
            "Kompiliertes Modell bleibt nach Kopieren und Bewegen korrekt");
    compareTrainingState(moved, compiled);

    compiled.save(file, &compiledOptimizer);
    auto [tensors, metadata] = mx::load_safetensors(file, Device::cpu);
    metadata["block.0.eps1"] = "0.01";
    metadata["block.0.eps2"] = "0.002";
    metadata["block.1.eps1"] = "0.03";
    metadata["block.1.eps2"] = "0.004";
    metadata["epsFinal"] = "0.001";
    mx::save_safetensors(file, tensors, metadata);
    compiled.load(file, &compiledOptimizer); // Vorher bereits kompiliert.
    direct.load(file, &directOptimizer);
    float compiledLoss = compiled.trainBatch(inputs, targets, compiledOptimizer);
    float directLoss = direct.trainBatch(inputs, targets, directOptimizer);
    require(std::abs(compiledLoss - directLoss) < 1e-4,
            "Neue Norm-Epsilons aus Checkpoint erreichen den Graphen");
    compareTrainingState(compiled, direct);

    // Fehler im Graphen duerfen weder Gewichte noch AdamW teilweise aendern.
    compiled.parameters().front()->m = mx::full(
        compiled.parameters().front()->m.shape(),
        Tensor(std::numeric_limits<float>::quiet_NaN()));
    auto parameters = compiled.parameters();
    std::vector<Tensor> values, means, squares;
    for (auto p : parameters) {
        values.push_back(p->value);
        means.push_back(p->m);
        squares.push_back(p->v);
    }
    auto state = compiledOptimizer.metadata();
    bool rejected = false;
    try { compiled.trainBatch(inputs, targets, compiledOptimizer); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "NaN im kompilierten Update wird abgewiesen");
    require(compiledOptimizer.metadata() == state, "AdamW-Zaehler bleibt bei Fehler erhalten");
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        require(parameters[i]->value.id() == values[i].id()
                && parameters[i]->m.id() == means[i].id()
                && parameters[i]->v.id() == squares[i].id(),
                "Ungueltiger kompilierter Schritt ersetzt keinen Zustand");
    }
    LanguageModel cpu(256, 8, 16, 8, Device::cpu);
    require(!cpu.usesCompiledTraining(), "CPU-Referenz bleibt direkt");
    std::cout << "PASS: Voller Trainingsgraph, dynamischer Zustand, Formen, Kopieren und sicheres Laden\n";
}


void copyAttentionWeights(Attention& source, Attention& target) {
    auto a = source.parameters(), b = target.parameters();
    for (std::size_t i = 0; i < a.size(); ++i) b[i]->value = a[i]->value;
}

void testFastAttentionPath() {
    for (auto [width, length] : std::vector<std::pair<int, int>>{{64, 17}, {256, 257}}) {
        Attention reference(width, "attention", Device::gpu, 4);
        Attention fast(width, "attention", Device::gpu, 4);
        copyAttentionWeights(reference, fast);
        fast.setFastAttention(true);
        auto input = normal({2, length, width}, 0.2f, Device::gpu);
        auto gradient = normal(input.shape(), 0.01f, Device::gpu);
        auto expected = reference.forward(input);
        auto actual = fast.forward(input);
        requireClose(actual, expected, 1e-3, 5e-5);
        auto dx = fast.backward(gradient);
        auto expectedDx = reference.backward(gradient);
        requireClose(dx, expectedDx, 2e-3, 2e-4);
        auto a = fast.parameters(), b = reference.parameters();
        for (std::size_t i = 0; i < a.size(); ++i) {
            requireClose(a[i]->gradient, b[i]->gradient, 2e-3, 2e-4);
        }
        auto positions = mx::reshape(mx::arange(length), {1, length, 1});
        auto changed = input + mx::astype(mx::greater(positions, Tensor(length / 2)),
                                         mx::float32) * Tensor(10.0f);
        auto changedOutput = fast.forward(changed);
        auto prefix = mx::slice(actual, {0, 0, 0}, {2, length / 2 + 1, width});
        auto changedPrefix = mx::slice(changedOutput, {0, 0, 0},
                                      {2, length / 2 + 1, width});
        requireClose(prefix, changedPrefix, 1e-4, 1e-5);
    }
    std::cout << "PASS: MLX-Attention Forward/Backward, Parametergradienten und kausale Maske\n";
}

void requireFP32State(LanguageModel& model) {
    for (auto p : model.parameters()) {
        require(p->value.dtype() == mx::float32 && p->gradient.dtype() == mx::float32
                && p->m.dtype() == mx::float32 && p->v.dtype() == mx::float32,
                "Mastergewichte, Gradienten und AdamW bleiben FP32");
        require(finite(p->value) && finite(p->gradient) && finite(p->m) && finite(p->v),
                "Mixed-Precision-Zustand ist endlich");
    }
}

void testMixedPrecision(const std::filesystem::path& folder) {
    LanguageModel reference(256, 64, 128, 32, Device::gpu, 2, 4);
    auto checkpoint = (folder / "precision-initial.safetensors").string();
    reference.save(checkpoint);
    TokenBatch inputs(4), targets(4);
    for (std::size_t b = 0; b < inputs.size(); ++b) {
        for (std::size_t t = 0; t < 32; ++t) {
            inputs[b].push_back((b * 7 + t * 3) % 256);
            targets[b].push_back((b * 7 + (t + 1) * 3) % 256);
        }
    }
    float expectedLoss = reference.gradients(inputs, targets);
    for (ComputePrecision precision : {ComputePrecision::Float32,
                                      ComputePrecision::BFloat16,
                                      ComputePrecision::Float16}) {
        LanguageModel model(256, 64, 128, 32, Device::gpu, 2, 4);
        model.load(checkpoint);
        model.setComputeOptions(precision, true);
        float loss = model.gradients(inputs, targets);
        double limit = precision == ComputePrecision::BFloat16 ? 0.03 : 0.005;
        require(std::abs(loss - expectedLoss) < limit, "Loss bleibt nahe der FP32-Referenz");
        double difference = 0, referenceNorm = 0, dot = 0, actualNorm = 0;
        auto a = model.parameters(), b = reference.parameters();
        for (std::size_t i = 0; i < a.size(); ++i) {
            auto delta = a[i]->gradient - b[i]->gradient;
            difference += mx::sum(mx::square(delta)).item<float>();
            referenceNorm += mx::sum(mx::square(b[i]->gradient)).item<float>();
            actualNorm += mx::sum(mx::square(a[i]->gradient)).item<float>();
            dot += mx::sum(a[i]->gradient * b[i]->gradient).item<float>();
        }
        double relativeError = std::sqrt(difference / referenceNorm);
        double cosine = dot / std::sqrt(referenceNorm * actualNorm);
        std::cout << "Praezision " << precisionName(precision)
                  << " | Lossabweichung: " << std::abs(loss - expectedLoss)
                  << " | Gradient rel. L2: " << relativeError
                  << " | Kosinus: " << cosine << '\n';
        double gradientLimit = precision == ComputePrecision::BFloat16 ? 0.12 : 0.04;
        require(relativeError < gradientLimit && cosine > 0.99,
                "Mixed-Gradient inkl. Loss-Unscaling bleibt nahe FP32");
        requireFP32State(model);

        AdamW optimizer(0.0003);
        double initial = model.evaluateBatch(inputs, targets);
        for (int step = 0; step < 100; ++step) {
            float trainingLoss = model.trainBatch(inputs, targets, optimizer);
            require(std::isfinite(trainingLoss), "100 Mixed-Trainingsschritte sind endlich");
        }
        double final = model.evaluateBatch(inputs, targets);
        require(final < initial * 0.5, "Mixed-Precision-Modell lernt auf festem Testbatch");
        requireFP32State(model);

        auto filename = (folder / (std::string(precisionName(precision)) + ".safetensors")).string();
        model.save(filename, &optimizer);
        LanguageModel loaded(256, 64, 128, 32, Device::gpu, 2, 4);
        loaded.setComputeOptions(precision, true);
        AdamW restored;
        loaded.load(filename, &restored);
        requireClose(model.forwardBatch(inputs), loaded.forwardBatch(inputs), 1e-5, 1e-5);
        float next = model.trainBatch(inputs, targets, optimizer);
        float resumed = loaded.trainBatch(inputs, targets, restored);
        require(std::abs(next - resumed) < 1e-4, "Mixed-Checkpoint wird korrekt fortgesetzt");
        require(optimizer.metadata() == restored.metadata(), "AdamW-Fortsetzung bleibt gleich");
        compareTrainingState(model, loaded);

        // Wechsel nach bereits erfolgter Kompilierung darf keinen alten Graphen nutzen.
        loaded.setComputeOptions(ComputePrecision::Float32, false);
        loaded.setCompiledTraining(false);
        model.setComputeOptions(ComputePrecision::Float32, false);
        float direct = loaded.trainBatch(inputs, targets, restored);
        float compiled = model.trainBatch(inputs, targets, optimizer);
        require(std::abs(direct - compiled) < 1e-4, "Praezisions-/Attention-Wechsel verwirft alten Graphen");
        compareTrainingState(model, loaded);
        std::cout << "PASS: " << precisionName(precision) << " Lernen " << initial
                  << " -> " << final << ", FP32-Masterzustand und Checkpoint-Fortsetzung\n";
    }
}


void testBPE(const std::filesystem::path& folder) {
    auto rules = (folder / "exact-bpe.txt").string();
    {
        std::ofstream file(rules);
        file << "PHENEX_BYTE_BPE_1\nASCII_SPACE_PREFIX_64_V1\n3\n97 98\n256 99\n32 257\n";
    }
    Tokenizer exact;
    exact.load(rules);
    require(exact.encode("abc abc") == std::vector<std::size_t>({257, 258}),
            "Bekannte BPE-Regeln und Wortgrenzen liefern erwartete IDs");
    require(exact.decode({257, 258}) == "abc abc", "BPE-IDs ueber 255 werden korrekt dekodiert");
    std::string bytes;
    for (int i = 0; i < 256; ++i) bytes.push_back(static_cast<char>(i));
    std::string unicode = "Grüße, Straße, Universität! 😀 中文\r\n\t  " + bytes;
    require(exact.decode(exact.encode(unicode)) == unicode, "Alle Bytes, UTF-8, NUL und Whitespace verlustfrei");
    auto fingerprint = exact.fingerprint();
    auto badRules = (folder / "broken-bpe.txt").string();
    { std::ofstream file(badRules); file << "PHENEX_BYTE_BPE_1\nASCII_SPACE_PREFIX_64_V1\n2\n999 1\n"; }
    bool rejected = false;
    try { exact.load(badRules); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected && exact.fingerprint() == fingerprint, "Ungueltiger Tokenizer ersetzt gueltigen Zustand nicht");
    rejected = false;
    try { (void)exact.decode({exact.size()}); } catch (const std::out_of_range&) { rejected = true; }
    require(rejected, "Ungueltige Token-ID wird erkannt");

    std::string streamText(65535, 'a');
    streamText += "  abc abc\r\nUniversitäten😀";
    auto streamFile = (folder / "stream.txt").string();
    { std::ofstream file(streamFile, std::ios::binary); file.write(streamText.data(), streamText.size()); }
    std::vector<std::size_t> streamed;
    exact.encodeFile(streamFile, [&](const std::vector<Tokenizer::Id>& ids) {
        streamed.insert(streamed.end(), ids.begin(), ids.end());
    });
    require(streamed == exact.encode(streamText), "Streaming und Text-Encoding sind an Blockgrenzen identisch");

    auto textFile = (folder / "bpe-corpus.txt").string();
    auto cacheFile = (folder / "bpe-corpus.bin").string();
    std::string corpus = "abc";
    for (int i = 0; i < 200; ++i) corpus += " abc";
    { std::ofstream file(textFile); file << corpus; }
    auto encoded = exact.encode(corpus);
    Dataset data(textFile, exact, 8, cacheFile);
    auto batch = data.validationBatch(0, 2);
    require(data.tokenCount() == encoded.size() && data.sourceByteCount() == corpus.size(), "BPE-Corpuszaehler stimmen");
    require(batch.inputs[0] == std::vector<std::size_t>(encoded.begin(), encoded.begin() + 8)
            && batch.targets[0] == std::vector<std::size_t>(encoded.begin() + 1, encoded.begin() + 9),
            "BPE-Fenster und naechste Ziele korrekt verschoben");
    require(data.bytesInTargets(batch) == 64, "Ziel-Bytezaehlung fuer Bits/Byte stimmt");
    auto cacheHash = sha256File(cacheFile);
    Dataset cached(textFile, exact, 8, cacheFile);
    require(sha256File(cacheFile) == cacheHash && cached.validationBatch(0, 2).targets == batch.targets,
            "Gueltiger Cache wird unveraendert wiederverwendet");
    {
        std::fstream file(cacheFile, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(-1, std::ios::end); file.put(char(127));
    }
    Dataset repaired(textFile, exact, 8, cacheFile);
    require(sha256File(cacheFile) == cacheHash && repaired.validationBatch(0, 2).targets == batch.targets,
            "Beschaedigter Token-Payload wird erkannt und neu erstellt");
    auto otherRules = (folder / "other-bpe.txt").string();
    { std::ofstream file(otherRules); file << "PHENEX_BYTE_BPE_1\nASCII_SPACE_PREFIX_64_V1\n3\n97 98\n256 99\n0 1\n"; }
    Tokenizer other; other.load(otherRules);
    Dataset changed(textFile, other, 8, cacheFile);
    auto expectedChanged = other.encode(corpus);
    require(changed.tokenCount() == expectedChanged.size(), "Geaenderter Tokenizer erzwingt neuen Cache");
    corpus[0] = 'z';
    { std::ofstream file(textFile); file << corpus; }
    Dataset sourceChanged(textFile, other, 8, cacheFile);
    require(sourceChanged.validationBatch(0, 1).inputs[0][0] == 'z', "Geaenderter Text erzwingt neuen Cache");
    rejected = false;
    try { Dataset invalid(textFile, other, 8, textFile); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Token-Cache kann die Textdatei nicht ersetzen");

    LanguageModel metrics(exact.size(), 8, 16, 8, Device::gpu);
    metrics.bindTokenizer(exact);
    // Festes Corpus mit ausschliesslich vier Byte langen Ziel-Tokens.
    { std::ofstream file(textFile); file << "abc"; for (int i = 0; i < 200; ++i) file << " abc"; }
    Dataset metricCorpus(textFile, exact, 8, (folder / "metric-corpus.bin").string());
    AdamW metricOptimizer;
    Trainer trainer(metrics, metricCorpus, metricCorpus, metricOptimizer, 4);
    double tokenLoss = trainer.validate();
    require(std::abs(trainer.validationBitsPerByte() - tokenLoss / (4 * std::log(2.0))) < 1e-6,
            "Bits/Byte statt unvergleichbarem Byte-/BPE-Tokenloss");

    std::string sample;
    for (int repeat = 0; repeat < 3; ++repeat) {
        for (int i = 0; i < 10000; ++i) {
            int number = i;
            sample += " Token";
            for (int c = 0; c < 4; ++c) { sample.push_back('a' + number % 26); number /= 26; }
        }
    }
    sample += " Grüße Universität Straße 😀\n";
    Tokenizer tokenizer;
    tokenizer.train(sample, 4096);
    require(tokenizer.size() == 4096 && tokenizer.decode(tokenizer.encode(unicode)) == unicode,
            "Gelerntes 4096er-Vokabular und verlustfreier Byte-Fallback");
    Tokenizer deterministic;
    deterministic.train(sample, 4096);
    require(tokenizer.fingerprint() == deterministic.fingerprint(), "BPE-Training ist deterministisch");
    auto tokenizerFile = (folder / "bpe4096.txt").string();
    tokenizer.save(tokenizerFile);
    Tokenizer loadedTokenizer; loadedTokenizer.load(tokenizerFile);
    require(tokenizer.encode(sample) == loadedTokenizer.encode(sample), "Gespeicherter Tokenizer behaelt alle IDs");

    LanguageModel model(4096, 64, 128, 16, Device::gpu, 2);
    model.bindTokenizer(tokenizer);
    model.setComputeOptions(ComputePrecision::BFloat16, true);
    TokenBatch inputs(2), targets(2);
    for (int b = 0; b < 2; ++b) for (int t = 0; t < 16; ++t) {
        inputs[b].push_back(4000 + (t + b) % 16);
        targets[b].push_back(4000 + (t + b + 1) % 16);
    }
    AdamW optimizer(0.001);
    float first = model.evaluateBatch(inputs, targets);
    for (int i = 0; i < 100; ++i) require(std::isfinite(model.trainBatch(inputs, targets, optimizer)), "BPE-GPU-Training endlich");
    float last = model.evaluateBatch(inputs, targets);
    require(last < first - 2.0f, "4096er-GPU-Modell lernt Ziel-IDs ueber 255");
    requireFP32State(model);
    auto checkpoint = (folder / "bpe4096.safetensors").string();
    model.save(checkpoint, &optimizer);
    LanguageModel restored(4096, 64, 128, 16, Device::gpu, 2);
    restored.bindTokenizer(loadedTokenizer);
    restored.setComputeOptions(ComputePrecision::BFloat16, true);
    AdamW restoredOptimizer;
    restored.load(checkpoint, &restoredOptimizer);
    requireClose(model.forwardBatch(inputs), restored.forwardBatch(inputs), 1e-5, 1e-5);
    require(std::abs(model.trainBatch(inputs, targets, optimizer)
                     - restored.trainBatch(inputs, targets, restoredOptimizer)) < 1e-4,
            "BPE-Checkpoint setzt Modell und AdamW korrekt fort");
    compareTrainingState(model, restored);
    require(generate(restored, loadedTokenizer, "abc", 3, 0.0f).rfind("abc", 0) == 0,
            "BPE-Generierung benutzt passenden Decoder und erhaelt Prompt");

    // Gleiche Vokabulargroesse, andere Bedeutung einer ID: unbedingt ablehnen.
    std::ifstream file(tokenizerFile);
    std::vector<std::string> lines;
    for (std::string line; std::getline(file, line);) lines.push_back(line);
    lines.back() = "0 1";
    auto mismatchFile = (folder / "mismatch4096.txt").string();
    { std::ofstream out(mismatchFile); for (const auto& line : lines) out << line << '\n'; }
    Tokenizer mismatch; mismatch.load(mismatchFile);
    LanguageModel wrong(4096, 64, 128, 16, Device::gpu, 2);
    wrong.bindTokenizer(mismatch);
    auto before = wrong.parameters().front()->value.id();
    rejected = false;
    try { wrong.load(checkpoint); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected && wrong.parameters().front()->value.id() == before,
            "Falscher 4096er-Tokenizer wird vor Zustandsaenderung abgelehnt");
    std::cout << "PASS: Byte-Level BPE 4096, Streaming/Cache, BPB, GPU-Lernen "
              << first << " -> " << last << ", Tokenizerbindung und Checkpoints\n";
}

// Unabhaengige Referenz: MLXs RoPE und automatische Ableitung statt Hand-Backward.
void testModernPrimitives(const std::filesystem::path& folder) {
    DeviceScope scope(Device::cpu);
    Attention attention(16, "independent", Device::cpu, 4);
    auto x = normal({2, 5, 16}, 0.4f, Device::cpu);
    auto dy = normal(x.shape(), 0.2f, Device::cpu);
    auto p = attention.parameters();
    auto reference = [](const std::vector<Tensor>& a) -> std::vector<Tensor> {
        auto heads = [](const Tensor& x) {
            return mx::transpose(mx::reshape(x, {2, 5, 4, 4}), {0, 2, 1, 3});
        };
        auto q = mx::fast::rope(heads(mx::matmul(a[0], a[1])), 4, false, 10000.0f, 1.0f, 0);
        auto k = mx::fast::rope(heads(mx::matmul(a[0], a[2])), 4, false, 10000.0f, 1.0f, 0);
        auto v = heads(mx::matmul(a[0], a[3]));
        auto scores = mx::matmul(q, lastTranspose(k)) / Tensor(2.0f);
        auto masked = mx::where(mx::tri(5, mx::bool_), scores,
                                Tensor(-std::numeric_limits<float>::infinity()));
        auto context = mx::matmul(mx::softmax(masked, -1, true), v);
        auto combined = mx::reshape(mx::transpose(context, {0, 2, 1, 3}), {2, 5, 16});
        return {mx::matmul(combined, a[4])};
    };
    auto [expected, grads] = mx::vjp(reference, {x, p[0]->value, p[1]->value,
                                               p[2]->value, p[3]->value}, {dy});
    requireClose(attention.forward(x), expected[0], 2e-4, 2e-5);
    requireClose(attention.backward(dy), grads[0], 2e-4, 2e-5);
    for (std::size_t j = 0; j < p.size(); ++j)
        requireClose(p[j]->gradient, grads[j + 1], 3e-4, 3e-5);

    RMSNorm norm(16, "rms", Device::cpu);
    auto gamma = norm.parameters()[0];
    auto rms = [](const std::vector<Tensor>& a) -> std::vector<Tensor> {
        return {mx::fast::rms_norm(a[0], a[1], 1e-5f)};
    };
    auto [rmsOutput, rmsGrad] = mx::vjp(rms, {x, gamma->value}, {dy});
    requireClose(norm.forward(x), rmsOutput[0]);
    requireClose(norm.backward(dy), rmsGrad[0]);
    requireClose(gamma->gradient, rmsGrad[1]);
    require(mx::min(norm.forward(mx::ones({1, 16}, mx::float32))).item<float>() > 0.99f,
            "RMSNorm zentriert konstante Eingaben nicht");

    FeedForward ff(16, 24, "swiglu", Device::cpu);
    auto f = ff.parameters();
    auto swiglu = [](const std::vector<Tensor>& a) -> std::vector<Tensor> {
        auto gate = mx::matmul(a[0], a[1]);
        return {mx::matmul((gate * mx::sigmoid(gate)) * mx::matmul(a[0], a[2]), a[3])};
    };
    auto [ffOutput, ffGrad] = mx::vjp(swiglu, {x, f[0]->value, f[1]->value, f[2]->value}, {dy});
    requireClose(ff.forward(x), ffOutput[0]);
    requireClose(ff.backward(dy), ffGrad[0]);
    for (std::size_t j = 0; j < f.size(); ++j) requireClose(f[j]->gradient, ffGrad[j + 1]);

    for (std::size_t heads : {0, 3, 16}) {
        bool rejected = false;
        try { Attention invalid(16, "invalid", Device::cpu, heads); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Ungueltige Kopfzahl/ungerade RoPE-Kopfbreite abgelehnt");
    }
    LanguageModel source(256, 16, 24, 8, Device::cpu, 2, 4);
    auto filename = (folder / "modern-metadata.safetensors").string();
    source.save(filename);
    auto [tensors, metadata] = mx::load_safetensors(filename, Device::cpu);
    require(metadata.at("heads") == "4" && metadata.at("position") == "rope_split_half"
            && metadata.at("normalization") == "rmsnorm" && metadata.at("feedForward") == "swiglu",
            "Architektur im Checkpoint eindeutig beschrieben");
    auto before = source.forward({1, 2, 3});
    for (const auto& key : {"heads", "ropeBase", "normalization", "feedForward", "position", "format"}) {
        auto wrong = metadata;
        wrong[key] = std::string(key) == "heads" ? "2" : "old";
        mx::save_safetensors(filename, tensors, wrong);
        bool rejected = false;
        try { source.load(filename); } catch (const std::exception&) { rejected = true; }
        require(rejected, std::string("Falsche Architektur atomar abgelehnt: ") + key);
        requireClose(before, source.forward({1, 2, 3}), 0, 0);
    }
    std::cout << "PASS: Vier Koepfe/RoPE, RMSNorm und SwiGLU gegen unabhaengige MLX-VJP-Referenz; Checkpoint-Schutz\n";
}

int main(int argc, char** argv) {
    std::filesystem::path temporaryFolder;
    try {
        require(mx::is_available(Device::gpu), "Metal-GPU verfuegbar");
        DeviceScope scope(Device::gpu);
        mx::random::seed(42);

        auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
        temporaryFolder = std::filesystem::temp_directory_path()
                        / ("phenex-gpu-checks-" + std::to_string(timestamp));
        std::filesystem::create_directories(temporaryFolder);

        testAtomicOptimizerValidation();
        testLearningRateSchedule(temporaryFolder);
        testByteDataset(temporaryFolder);
        testFeedForward();
        testBlockConfiguration();
        LanguageModel model(256, 8, 16, 8, Device::gpu, 2, 4);
        LanguageModel reference(256, 8, 16, 8, Device::cpu, 2, 4);
        auto checkpoint = (temporaryFolder / "initial.safetensors").string();
        model.save(checkpoint);
        reference.load(checkpoint);

        const TokenBatch inputs{{72, 101, 108, 108}, {101, 108, 108, 111}};
        const TokenBatch targets{{101, 108, 108, 111}, {108, 108, 111, 32}};
        testModelAndGradients(model, reference, inputs, targets);
        testNumericalGradients(reference, inputs, targets);
        testCausalMask(model);
        testAdamW();
        testLearningAndCheckpoints(model, inputs, targets, temporaryFolder);
        testLegacyFormatAndGeneration(model, inputs, temporaryFolder);
        testBlockCheckpointMetadata(model, inputs, temporaryFolder);
        if (argc > 1) {
            testOriginalCPUFixture(argv[1]);
        }
        if (argc > 2) {
            testPreviousGPUCheckpoint(argv[2]);
        }

        mx::random::seed(42);
        testCompiledTraining(temporaryFolder);
        mx::random::seed(731);
        testFastAttentionPath();
        testMixedPrecision(temporaryFolder);
        testModernPrimitives(temporaryFolder);
        mx::random::seed(1107);
        testBPE(temporaryFolder);
        std::filesystem::remove_all(temporaryFolder);
        std::cout << "ALLE GPU-TESTS BESTANDEN" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        // Aufraeumfehler duerfen die eigentliche Fehlermeldung nicht verdecken.
        std::error_code ignored;
        if (!temporaryFolder.empty()) {
            std::filesystem::remove_all(temporaryFolder, ignored);
        }
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
