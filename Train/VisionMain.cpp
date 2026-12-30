#include "VisionEncoder.h"
#include "MultimodalModel.h"
#include "MultimodalDataset.h"
#include "VisionTrainer.h"
#include "Tokenizer.h"

#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <sys/file.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <unistd.h>

#ifndef PHENEX_PROJECT_DIR
#define PHENEX_PROJECT_DIR "."
#endif

using namespace phenex::gpu;
namespace fs = std::filesystem;
namespace {
struct Lock {
    int descriptor;
    explicit Lock(const fs::path& path) : descriptor(open(path.c_str(),O_CREAT|O_RDWR,0600)) {
        if (descriptor < 0 || flock(descriptor,LOCK_EX|LOCK_NB)) {
            if (descriptor >= 0) close(descriptor);
            throw std::runtime_error("Ein Training laeuft bereits fuer diese Steuerung oder diesen Ausgabeordner.");
        }
    }
    ~Lock() { flock(descriptor,LOCK_UN); close(descriptor); }
};
}
int main(int argc, char** argv) {
    constexpr bool shouldTrain = true;
    constexpr bool continueTraining = true;
    constexpr bool trainLanguage = false;
    constexpr std::size_t batchSize = 4;
    constexpr std::size_t epochs = 1;
    constexpr double learningRate = 0.0001;
    std::unique_ptr<TrainingControl> control;
    try {
        const fs::path root = PHENEX_PROJECT_DIR;
        std::map<std::string,std::string> arguments;
        for (int i=1;i<argc;i+=2) {
            if (i+1>=argc || !arguments.emplace(argv[i],argv[i+1]).second)
                throw std::invalid_argument("Jedes Argument braucht genau einen Wert.");
        }
        auto path = [&](const char* key,const fs::path& fallback) {
            return fs::absolute(arguments.contains(key)?fs::path(arguments.at(key)):fallback);
        };
        auto source = path("--model",root/"Weights/phenex_Vaocab8192_optimized.safetensors");
        auto encoderFile = path("--encoder",root/"Weights/Vision/clip-vit-base-patch32/vision.safetensors");
        auto tokenizerFile = path("--tokenizer",root/"Tokenizers/phenex_bpe8192.txt");
        auto output = path("--output",root/"Weights/Multimodal/phenex-images");
        bool training = arguments.contains("--image") ? false : shouldTrain;
        fs::create_directories(output);
        auto configuration = path("--control",root/"Runtime/vision.control");
        auto status = path("--status",root/"Runtime/vision.status.json");
        fs::create_directories(configuration.parent_path());
        fs::create_directories(status.parent_path());
        std::unique_ptr<Lock> runLock, outputLock;
        if (training) {
            runLock=std::make_unique<Lock>(configuration.string()+".lock");
            outputLock=std::make_unique<Lock>(output/"training.lock");
            if (!fs::exists(configuration)) {
                std::ofstream file(configuration);
                file << "version=1\nmode=auto\nactivity=100\npaused=0\nstop=0\nonly_ac=1\nchat_busy=0\n";
            }
            control=std::make_unique<TrainingControl>(configuration,status);
            TrainingControl::installSignalHandlers();
            (void)setpriority(PRIO_PROCESS,0,10);
            if (!control->beforeWork(1)) { control->finish("stopped"); return 0; }
        }
        auto trainFile=path("--training",root/"Data/Images/training.jsonl");
        auto validationFile=path("--validation",root/"Data/Images/validation.jsonl");
        if (training && (!fs::is_regular_file(trainFile) || !fs::is_regular_file(validationFile)))
            throw std::runtime_error("Bild-Text-Daten fehlen. Training und Validierung brauchen JSONL-Dateien mit image und caption oder answer.");
        if (!fs::is_regular_file(encoderFile)) throw std::runtime_error("Bild-Encoder fehlt. Zuerst python3 Train/setup_vision.py ausfuehren.");
        DeviceScope scope(Device::gpu);
        if (!mx::is_available(Device::gpu)) throw std::runtime_error("MLX-GPU fehlt.");
        auto languageSource=source;
        bool initializeFromMultimodal=source.extension()==".json";
        if (initializeFromMultimodal) {
            nlohmann::json state; std::ifstream input(source); input>>state;
            fs::path file=state.at("language").get<std::string>();
            if (file!=file.filename()) throw std::runtime_error("Ungueltiger Sprachmodellpfad.");
            languageSource=source.parent_path()/file;
        }
        Metadata metadata;
        { auto loaded=mx::load_safetensors(languageSource.string(),Device::cpu); metadata=loaded.second; }
        Tokenizer tokenizer; tokenizer.load(tokenizerFile.string());
        LanguageModel language(parseCount(metadata,"vocab"),parseCount(metadata,"width"),
            parseCount(metadata,"hidden"),parseCount(metadata,"maxLength"),Device::gpu,
            parseCount(metadata,"blocks"),parseCount(metadata,"heads"));
        language.bindTokenizer(tokenizer);
        language.setComputeOptions(ComputePrecision::BFloat16,true);
        language.load(languageSource.string());
        VisionEncoder encoder(encoderFile,Device::gpu,ComputePrecision::BFloat16,true);
        bool tuneLanguage=arguments.contains("--train-language") ? arguments.at("--train-language")=="1" : trainLanguage;
        if (arguments.contains("--train-language") && arguments.at("--train-language")!="0" && arguments.at("--train-language")!="1")
            throw std::invalid_argument("train-language braucht 0 oder 1.");
        if (!training) {
            nlohmann::json state; std::ifstream input(output/"latest/model.json"); input>>state;
            tuneLanguage=state.at("trainLanguage").get<bool>();
        }
        MultimodalModel model(language,encoder.featureSize(),512,tuneLanguage);
        AdamW optimizer(learningRate);
        if (fs::exists(output/"latest/model.json")) {
            if (training && !continueTraining) throw std::runtime_error("Bild-Checkpoint existiert bereits.");
            model.load(output/"latest",&optimizer,encoder.modelFingerprint());
            std::cout << "Bildmodell und AdamW geladen.\n";
        } else if (!training) throw std::runtime_error("Trainierter Bild-Projector fehlt.");
        else if (initializeFromMultimodal) {
            model.load(source.parent_path(),nullptr,encoder.modelFingerprint());
            std::cout << "Bildmodell als Startpunkt geladen; neuer AdamW-Zustand.\n";
        }
        if (!training) {
            auto pixels=encoder.imageProcessor().process(path("--image",{}));
            auto features=encoder.forward(pixels);
            std::cout << model.generateFeatures(features,tokenizer,
                arguments.contains("--question")?arguments.at("--question"):"Beschreibe das Bild.",100,0.4f) << std::endl;
            return 0;
        }
        auto available=language.contextSize()-encoder.tokenCount();
        if (available<2) throw std::runtime_error("Modellkontext ist fuer Bild und Text zu klein.");
        MultimodalDataset data(trainFile,tokenizer,available), validation(validationFile,tokenizer,available);
        VisionFeatureCache cache(encoder,path("--feature-cache",root/"Data/Images/FeatureCache"));
        auto number = [&](const char* key,std::size_t fallback) {
            if (!arguments.contains(key)) return fallback;
            auto text=arguments.at(key); std::size_t end=0; auto value=std::stoull(text,&end);
            if (end!=text.size() || text.starts_with('-')) throw std::invalid_argument("Ungueltige Zahl.");
            return static_cast<std::size_t>(value);
        };
        auto count=number("--batch-size",batchSize), epochCount=number("--epochs",epochs);
        auto fingerprint=sha256File(trainFile.string())+"|"+sha256File(validationFile.string())+"|"+tokenizer.fingerprint();
        VisionTrainer trainer(model,data,validation,cache,optimizer,*control,encoder.modelFingerprint(),count);
        std::cout << "Bildtraining: " << data.size() << " Beispiele | Validierung: " << validation.size()
            << " | Zu lange Beispiele ausgelassen: " << data.skippedExamples()+validation.skippedExamples()
            << " | Bildtokens: " << encoder.tokenCount() << " | LM mittrainieren: " << tuneLanguage << std::endl;
        trainer.fit(epochCount,output,fingerprint);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fehler: " << e.what() << std::endl;
        if (control) { try { control->finish("error",e.what()); } catch (...) {} }
        return 1;
    }
}
