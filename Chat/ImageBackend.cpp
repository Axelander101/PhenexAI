#include "../Train/LanguageModel.h"
#include "../Train/Tokenizer.h"
#include "../Train/VisionEncoder.h"
#include "../Train/MultimodalModel.h"
#include "../Train/VisionFeatureCache.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>

using namespace phenex::gpu;

namespace {
struct SnapshotGuard {
    int descriptor;
    explicit SnapshotGuard(const std::string& folder)
        : descriptor(open((std::filesystem::path(folder)/"checkpoint.lock").c_str(),O_CREAT|O_RDWR,0600)) {
        if (descriptor<0 || flock(descriptor,LOCK_SH)) {
            if (descriptor>=0) close(descriptor);
            throw std::runtime_error("Bildmodell konnte nicht gesperrt werden.");
        }
    }
    ~SnapshotGuard() { flock(descriptor,LOCK_UN); close(descriptor); }
};
std::mutex outputMutex;
void emit(const std::string& json) {
    std::lock_guard lock(outputMutex);
    std::cout << json << '\n' << std::flush;
}
std::string hex(const std::string& bytes) {
    const char* digits = "0123456789abcdef";
    std::string result;
    result.reserve(bytes.size() * 2);
    for (unsigned char c : bytes) {
        result += digits[c >> 4]; result += digits[c & 15];
    }
    return result;
}
std::string unhex(const std::string& text) {
    if (text.empty() || text.size() % 2 || text.size() > 131072)
        throw std::invalid_argument("Ungueltige oder zu lange Nachricht.");
    auto nibble = [](char c) -> unsigned {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        throw std::invalid_argument("Ungueltige Nachrichtencodierung.");
    };
    std::string bytes;
    for (std::size_t i = 0; i < text.size(); i += 2)
        bytes += static_cast<char>((nibble(text[i]) << 4) | nibble(text[i + 1]));
    return bytes;
}
bool validId(const std::string& id) {
    return !id.empty() && id.size() <= 64 && std::all_of(id.begin(), id.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
            || (c >= '0' && c <= '9') || c == '-' || c == '_';
    });
}
void error(const std::string& id, const std::string& message, bool fatal = false) {
    emit("{\"type\":\"error\",\"id\":\"" + id + "\",\"message_hex\":\""
         + hex(message) + "\",\"fatal\":" + (fatal ? "true" : "false") + "}");
}
struct Request {
    std::string id, prompt, image;
    std::size_t tokens;
    float temperature;
};
class Service {
    std::mutex mutex;
    std::condition_variable changed;
    std::optional<Request> pending;
    std::string currentId;
    bool quitting = false, busy = false, loaded = false, loadFinished = false;
    std::atomic<bool> cancelled{false};
    std::thread worker;

    void run(const std::string& folder, const std::string& tokenizerFile, const std::string& encoderFile) {
        try {
            DeviceScope scope(Device::gpu);
            if (!mx::is_available(Device::gpu))
                throw std::runtime_error("Keine MLX-GPU verfuegbar.");
            nlohmann::json state;
            Metadata metadata;
            {
            SnapshotGuard guard(folder);
            { std::ifstream input(std::filesystem::path(folder)/"model.json");
              if (!input) throw std::runtime_error("Trainierter Bild-Projector fehlt."); input >> state; }
            std::filesystem::path languageFile = state.at("language").get<std::string>();
            if (languageFile != languageFile.filename()) throw std::runtime_error("Ungueltiger Modellpfad.");
            { auto saved = mx::load_safetensors((std::filesystem::path(folder)/languageFile).string(),Device::cpu); metadata=saved.second; }
            }
            Tokenizer tokenizer; tokenizer.load(tokenizerFile);
            LanguageModel language(parseCount(metadata,"vocab"),parseCount(metadata,"width"),
                parseCount(metadata,"hidden"),parseCount(metadata,"maxLength"),Device::gpu,
                parseCount(metadata,"blocks"),parseCount(metadata,"heads"));
            language.bindTokenizer(tokenizer);
            language.setComputeOptions(ComputePrecision::BFloat16,true);
            VisionEncoder encoder(encoderFile,Device::gpu,ComputePrecision::BFloat16,true);
            MultimodalModel model(language,encoder.featureSize(),state.at("projectorHidden").get<std::size_t>(),state.at("trainLanguage").get<bool>());
            model.load(folder,nullptr,encoder.modelFingerprint());
            VisionFeatureCache cache(encoder,{},16,0);
            emit("{\"type\":\"ready\",\"parameters\":"+std::to_string(language.parameterCount())
                +",\"context\":"+std::to_string(language.contextSize())+",\"image_tokens\":"+std::to_string(encoder.tokenCount())+"}");
            {
                std::lock_guard lock(mutex);
                loaded = loadFinished = true;
            }
            changed.notify_all();
            while (true) {
                Request request;
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock, [&] { return quitting || pending.has_value(); });
                    if (quitting && !pending) break;
                    request = std::move(*pending); pending.reset();
                }
                try {
                    std::size_t count = 0;
                    auto start = std::chrono::steady_clock::now();
                    if (!cancelled.load()) {
                        auto features=cache.get(request.image);
                        if (!cancelled.load()) model.generateFeatures(features,tokenizer,request.prompt,request.tokens,request.temperature,
                            [&] { return cancelled.load(); },
                            [&](const std::string& bytes) {
                                ++count;
                                emit("{\"type\":\"token\",\"id\":\""+request.id+"\",\"bytes_hex\":\""+hex(bytes)+"\"}");
                            });
                    }
                    bool stopped = cancelled.load();
                    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - start).count();
                    {
                        std::lock_guard lock(mutex); busy = false; currentId.clear();
                    }
                    emit("{\"type\":\"done\",\"id\":\"" + request.id + "\",\"cancelled\":"
                         + (stopped ? "true" : "false") + ",\"tokens\":" + std::to_string(count)
                         + ",\"milliseconds\":" + std::to_string(ms) + "}");
                } catch (const std::exception& e) {
                    { std::lock_guard lock(mutex); busy = false; currentId.clear(); }
                    error(request.id, e.what());
                }
            }
        } catch (const std::exception& e) {
            error("", e.what(), true);
            { std::lock_guard lock(mutex); loadFinished = true; }
            changed.notify_all();
        }
    }
public:
    Service(const std::string& model, const std::string& tokenizer, const std::string& encoder)
        : worker([this,model,tokenizer,encoder] { run(model,tokenizer,encoder); }) {}
    bool waitUntilLoaded() {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return loadFinished; });
        return loaded;
    }
    void generate(Request request) {
        std::lock_guard lock(mutex);
        if (busy) throw std::runtime_error("Eine Antwort wird bereits erzeugt.");
        cancelled = false; busy = true; currentId = request.id;
        pending = std::move(request); changed.notify_all();
    }
    void cancel(const std::string& id) {
        std::lock_guard lock(mutex);
        if (busy && currentId == id) cancelled = true;
    }
    ~Service() {
        {
            std::lock_guard lock(mutex); quitting = true; cancelled = true;
        }
        changed.notify_all();
        worker.join();
    }
};
}



int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("Modell- und Tokenizerpfad fehlen.");
        Service service(argv[1],argv[2],argv[3]);
        if (!service.waitUntilLoaded()) return 1;
        std::string line;
        while (std::getline(std::cin, line)) {
            std::string id;
            try {
                if (line.size() > 200000) throw std::runtime_error("Nachricht ist zu lang.");
                std::istringstream input(line);
                std::string command, extra;
                input >> command;
                if (command == "QUIT") break;
                input >> id;
                if (!validId(id)) throw std::runtime_error("Ungueltige Nachrichten-ID.");
                if (command == "CANCEL") { service.cancel(id); continue; }
                if (command != "GEN") throw std::runtime_error("Unbekannter Befehl.");
                std::size_t tokens = 0; float temperature = 0; std::string payload, image;
                if (!(input >> tokens >> temperature >> image >> payload) || input >> extra
                    || tokens < 1 || tokens > 2048 || !std::isfinite(temperature)
                    || temperature < 0 || temperature > 2)
                    throw std::runtime_error("Ungueltige Generierungseinstellungen.");
                service.generate({id,unhex(payload),unhex(image),tokens,temperature});
            } catch (const std::exception& e) {
                error(validId(id) ? id : "", e.what());
            }
        }
    } catch (const std::exception& e) { error("", e.what(), true); return 1; }
    return 0;
}
