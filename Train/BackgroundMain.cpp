#include "LanguageModel.h"
#include "Tokenizer.h"
#include "Dataset.h"
#include "Trainer.h"
#include "TrainingControl.h"
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <sys/file.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

using namespace phenex::gpu;
namespace fs = std::filesystem;
namespace {
struct RunLock {
    int descriptor;
    explicit RunLock(const fs::path& file) : descriptor(open(file.c_str(), O_CREAT | O_RDWR, 0600)) {
        if (descriptor < 0 || flock(descriptor, LOCK_EX | LOCK_NB) != 0) {
            if (descriptor >= 0) close(descriptor);
            throw std::runtime_error("Es laeuft bereits ein Hintergrundtraining.");
        }
    }
    ~RunLock() { flock(descriptor, LOCK_UN); close(descriptor); }
};
std::string signature(const fs::path& path) {
    return fs::canonical(path).string() + ":" + std::to_string(fs::file_size(path)) + ":"
         + std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(fs::last_write_time(path).time_since_epoch()).count());
}
}
int main(int argc, char** argv) {
    std::unique_ptr<TrainingControl> control;
    try {
        std::map<std::string, std::string> arguments;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 >= argc || !arguments.emplace(argv[i], argv[i + 1]).second)
                throw std::invalid_argument("Argument braucht genau einen Wert.");
        }
        auto path = [&](const char* key) { return fs::absolute(arguments.at(key)); };
        auto folder = path("--output");
        fs::create_directories(folder);
        // Gemeinsamer Lock fuer App und Terminal; nie zwei Schreiber auf demselben Stand.
        RunLock lock(path("--control").string() + ".lock");
        RunLock outputLock(folder / "training.lock");
        control = std::make_unique<TrainingControl>(path("--control"), path("--status"));
        TrainingControl::installSignalHandlers();
        (void)setpriority(PRIO_PROCESS, 0, 10);
        auto modelFile = path("--model"), tokenizerFile = path("--tokenizer");
        auto trainFile = path("--training"), validationFile = path("--validation");
        auto latest = folder / "latest.safetensors", best = folder / "best.safetensors";
        if (fs::equivalent(modelFile.parent_path(), folder) &&
            (modelFile.filename() == "latest.safetensors" || modelFile.filename() == "best.safetensors"))
            throw std::runtime_error("Quellmodell und Hintergrund-Ausgabe muessen getrennt sein.");
        Metadata original, saved;
        { auto loaded = mx::load_safetensors(modelFile.string(), Device::cpu); original = loaded.second; }
        bool resume = fs::exists(latest);
        auto loadFile = resume ? latest : modelFile;
        { auto loaded = mx::load_safetensors(loadFile.string(), Device::cpu); saved = loaded.second; }
        for (const char* key : {"format", "vocab", "width", "hidden", "maxLength", "blocks", "heads"})
            if (original.at(key) != saved.at(key)) throw std::runtime_error("Hintergrundstand passt nicht zum Quellmodell.");
        if (saved.at("format") != "PHENEX_GPU_3") throw std::runtime_error("Aktuelles GPU-Modellformat erforderlich.");
        if (!mx::is_available(Device::gpu)) throw std::runtime_error("Keine MLX-GPU verfuegbar.");
        Tokenizer tokenizer; tokenizer.load(tokenizerFile.string());
        mx::random::seed(42);
        LanguageModel model(parseCount(saved, "vocab"), parseCount(saved, "width"),
            parseCount(saved, "hidden"), parseCount(saved, "maxLength"), Device::gpu,
            parseCount(saved, "blocks"), parseCount(saved, "heads"));
        model.bindTokenizer(tokenizer);
        model.setComputeOptions(ComputePrecision::BFloat16, true);
        model.setCompiledTraining(true);
        AdamW optimizer;
        model.load(loadFile.string(), &optimizer); // Lernrate/m/v/Schritt bleiben erhalten.
        control->progress("loading", resume && saved.contains("background/epoch") ? parseCount(saved, "background/epoch") : 1,
            resume && saved.contains("background/examples") ? parseCount(saved, "background/examples") : 0,
            0, optimizer.stepCount());
        // Erst nach Laden des Modells: Stop/Pause/Waermeschutz vor Datenaufbereitung.
        if (!control->beforeWork(1)) { control->finish("stopped"); return 0; }
        // Vorhandenen Token-Cache wiederverwenden, statt ihn pro Trainingslauf zu duplizieren.
        auto trainCache = trainFile.parent_path() / "Tokenized" / (trainFile.stem().string() + "_bpe" + std::to_string(tokenizer.size()) + ".bin");
        auto validationCache = validationFile.parent_path() / "Tokenized" / (validationFile.stem().string() + "_bpe" + std::to_string(tokenizer.size()) + ".bin");
        Dataset training(trainFile.string(), tokenizer, model.contextSize(), trainCache.string());
        Dataset validation(validationFile.string(), tokenizer, model.contextSize(), validationCache.string());
        auto dataId = signature(trainFile) + "\n" + signature(validationFile) + "\n"
                    + tokenizer.fingerprint() + "\n" + fs::canonical(modelFile).string();
        Trainer trainer(model, training, validation, optimizer, 64);
        std::unique_ptr<Dataset> extraTraining, extraValidation;
        bool mixed = arguments.contains("--extra-training") || arguments.contains("--extra-validation") || arguments.contains("--extra-percent");
        if (mixed) {
            auto extraFile = path("--extra-training"), extraValidationFile = path("--extra-validation");
            std::vector<fs::path> sources{trainFile, validationFile, extraFile, extraValidationFile};
            for (std::size_t i = 0; i < sources.size(); ++i)
                for (std::size_t j = i + 1; j < sources.size(); ++j)
                    if (fs::equivalent(sources[i], sources[j]))
                        throw std::invalid_argument("Vier getrennte Trainings- und Validierungsdateien erforderlich.");
            auto percentText = arguments.contains("--extra-percent") ? arguments.at("--extra-percent") : "30";
            std::size_t end = 0;
            auto percent = std::stoull(percentText, &end);
            if (end != percentText.size() || percent < 1 || percent > 99)
                throw std::invalid_argument("Programmieranteil muss 1..99 sein.");
            auto cache = [&](const fs::path& file) {
                return (file.parent_path() / "Tokenized" / (file.stem().string() + "_bpe" + std::to_string(tokenizer.size()) + ".bin")).string();
            };
            extraTraining = std::make_unique<Dataset>(extraFile.string(), tokenizer, model.contextSize(), cache(extraFile), 73);
            extraValidation = std::make_unique<Dataset>(extraValidationFile.string(), tokenizer, model.contextSize(), cache(extraValidationFile), 91);
            trainer.mixWith(*extraTraining, *extraValidation, percent);
            dataId += "\n" + signature(extraFile) + "\n" + signature(extraValidationFile) + "\n" + std::to_string(percent);
            std::cout << "Datenmix: " << 100 - percent << "% Sprache, " << percent << "% Programmieren. "
                      << "Epoche = " << training.size() + extraTraining->size() << " zufaellig gezogene Kontextfenster." << std::endl;
        }
        std::size_t epochs = 0;
        if (arguments.contains("--epochs")) {
            std::size_t end;
            auto value = std::stoull(arguments.at("--epochs"), &end);
            if (end != arguments.at("--epochs").size() || arguments.at("--epochs").starts_with('-'))
                throw std::invalid_argument("Ungueltige Epochenzahl.");
            epochs = value;
        }
        std::cout << "Hintergrundtraining: " << model.parameterCount() << " Parameter; effektiver Batch 64.\n"
                  << "Fortsetzung: " << loadFile << " | AdamW-Schritt " << optimizer.stepCount()
                  << " | Lernrate " << optimizer.getLearningRate() << std::endl;
        trainer.fitBackground(*control, latest.string(), best.string(), dataId, resume ? saved : Metadata{}, epochs);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fehler: " << e.what() << std::endl;
        if (control) { try { control->finish("error", e.what()); } catch (...) {} }
        return 1;
    }
}
