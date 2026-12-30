#include "LanguageModel.h"
#include "Tokenizer.h"
#include "Dataset.h"
#include "TrainingControl.h"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace phenex::gpu;
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void near(const Tensor& a, const Tensor& b, double tolerance = 2e-5) {
    check(a.shape() == b.shape(), "Form passt nicht");
    check(mx::allclose(a, b, 2e-3, tolerance).item<bool>(), "Numerischer Vergleich fehlgeschlagen");
}
void policyTest() {
    TrainingSettings s; s.onlyAC = false;
    ThermalPolicy p;
    MachineCondition normal{ThermalLevel::Normal, true};
    check(p.activity(s, normal, 0) == 10, "Automatik startet bei 10%");
    check(p.activity(s, normal, 5) == 20, "Automatik ramp up");
    s.mode = "full";
    check(p.activity(s, normal, 6) == 100, "Live full");
    s.mode = "background"; s.activity = 10;
    check(p.activity(s, normal, 7) == 10, "Live Hintergrund");
    s.mode = "full";
    check(p.activity(s, {ThermalLevel::Fair, true}, 8) == 25, "Warmedrossel Vollmodus");
    check(p.activity(s, {ThermalLevel::Serious, true}, 9) == 10, "Ernst: 10%");
    check(p.activity(s, {ThermalLevel::Critical, true}, 10) == 0, "Kritisch: Stop in jedem Modus");
    check(p.activity(s, normal, 11) == 0, "Kein sofortiger Wiederanlauf");
    check(p.activity(s, normal, 40) == 0, "30 Sekunden kuehlen");
    check(p.activity(s, {ThermalLevel::Serious, true}, 41) == 0, "Neue Waerme setzt Abkuehlung zurueck");
    check(p.activity(s, normal, 42) == 0, "Neustart Abkuehlfrist");
    check(p.activity(s, normal, 72) == 100, "Automatische Wiederaufnahme");
    s.paused = true;
    check(p.activity(s, normal, 73) == 0, "Manuelle Pause");
    s.paused = false; s.onlyAC = true;
    check(p.activity(s, {ThermalLevel::Normal, false}, 74) == 0, "Akku Pause");
    check(p.activity(s, {ThermalLevel::Unknown, true}, 75) == 0, "Unbekannter Sensor pausiert");
    std::cout << "PASS thermal policy, live modes, cooling hysteresis, battery, missing sensor\n";
}
void accumulationTest(const std::filesystem::path& folder, ComputePrecision precision) {
    LanguageModel whole(256, 8, 24, 8, Device::gpu, 2, 2);
    whole.setComputeOptions(precision, true);
    AdamW optimizer(0.0001, .9, .999, 1e-8, .01, 1);
    auto checkpoint = (folder / "initial.safetensors").string();
    whole.save(checkpoint, &optimizer);
    LanguageModel small(256, 8, 24, 8, Device::gpu, 2, 2);
    small.setComputeOptions(precision, true);
    AdamW smallOptimizer;
    small.load(checkpoint, &smallOptimizer);
    TokenBatch x{{1,2,3,4}, {2,3,4,5}, {3,4,5,6}, {4,5,6,7}, {5,6,7,8}};
    TokenBatch y{{2,3,4,5}, {3,4,5,6}, {4,5,6,7}, {5,6,7,8}, {6,7,8,9}};
    int calls = 0;
    auto loss = small.trainAccumulated(x, y, smallOptimizer, [&](std::size_t remaining) {
        ++calls;
        return std::min(remaining, calls == 1 ? std::size_t(2) : std::size_t(3));
    }, [](double) {});
    float expected = whole.trainBatch(x, y, optimizer);
    check(loss.has_value() && calls == 2, "Dynamische Mikrobatches");
    check(std::abs(*loss - expected) < (precision == ComputePrecision::Float32 ? 1e-4 : .02), "Gemittelter Loss");
    check(smallOptimizer.stepCount() == 1, "Genau ein AdamW-Update");
    auto a = whole.parameters(), b = small.parameters();
    for (std::size_t i = 0; i < a.size(); ++i) {
        near(a[i]->value, b[i]->value, precision == ComputePrecision::Float32 ? 2e-5 : 3e-4);
        near(a[i]->m, b[i]->m, precision == ComputePrecision::Float32 ? 2e-5 : .002);
        near(a[i]->v, b[i]->v, 2e-5);
    }
    auto before = b.front()->value;
    calls = 0;
    auto aborted = small.trainAccumulated(x, y, smallOptimizer, [&](std::size_t) {
        return ++calls == 1 ? std::size_t(1) : std::size_t(0);
    }, [](double) {});
    check(!aborted && smallOptimizer.stepCount() == 1, "Stop vor Update");
    near(before, small.parameters().front()->value, 0);
    // Einen teilweise bearbeiteten Gesamtbatch erneut beginnen.
    auto resumed = small.trainAccumulated(x, y, smallOptimizer, [](std::size_t n) { return n; }, [](double) {});
    check(resumed.has_value() && smallOptimizer.stepCount() == 2, "Nach Stop wieder nutzbar");
    std::cout << "PASS accumulation vs full batch, mixed micro sizes, one AdamW update, abort/reuse: " << precisionName(precision) << '\n';
}
int main(int argc, char** argv) {
    try {
        std::filesystem::path folder = argc > 1 ? argv[1] : "/tmp/phenex-background-fixture";
        std::filesystem::create_directories(folder);
        policyTest();
        DeviceScope scope(Device::gpu);
        mx::random::seed(123);
        accumulationTest(folder, ComputePrecision::Float32);
        accumulationTest(folder, ComputePrecision::BFloat16);
        Tokenizer tokenizer;
        tokenizer.save((folder / "tokenizer.txt").string());
        LanguageModel fixture(256, 8, 24, 8, Device::gpu, 2, 2);
        fixture.bindTokenizer(tokenizer);
        AdamW optimizer(0.0001);
        fixture.save((folder / "model.safetensors").string(), &optimizer);
        for (auto filename : {"training.txt", "validation.txt"}) {
            std::ofstream file(folder / filename);
            for (int i = 0; i < 50; ++i) file << "Das ist ein kleiner Test fuer Phenex.\n";
        }
        Dataset dataset((folder / "training.txt").string(), 8);
        auto state = dataset.randomState();
        auto expected = dataset.randomBatch(3);
        dataset.restoreRandomState(state);
        check(expected.inputs == dataset.randomBatch(3).inputs, "Dataset Zufallszustand wiederherstellen");
        std::cout << "PASS dataset random state; GPU fixture at " << folder << std::endl;
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
}
