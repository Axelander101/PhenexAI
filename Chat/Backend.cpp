#include "../Train/LanguageModel.h"
#include "../Train/Tokenizer.h"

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
    std::string id, prompt;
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

    void run(const std::string& modelFile, const std::string& tokenizerFile) {
        try {
            DeviceScope scope(Device::gpu);
            if (!mx::is_available(Device::gpu))
                throw std::runtime_error("Keine MLX-GPU verfuegbar.");
            Metadata metadata;
            {
                auto saved = mx::load_safetensors(modelFile, Device::cpu);
                metadata = saved.second;
            }
            if (metadata.at("format") != "PHENEX_GPU_3")
                throw std::runtime_error("Dieser Modellstand passt nicht zur aktuellen GPU-Architektur.");
            Tokenizer tokenizer;
            tokenizer.load(tokenizerFile);
            LanguageModel model(parseCount(metadata, "vocab"), parseCount(metadata, "width"),
                                parseCount(metadata, "hidden"), parseCount(metadata, "maxLength"),
                                Device::gpu, parseCount(metadata, "blocks"), parseCount(metadata, "heads"));
            model.bindTokenizer(tokenizer);
            model.setComputeOptions(ComputePrecision::BFloat16, true);
            model.load(modelFile);
            emit("{\"type\":\"ready\",\"parameters\":" + std::to_string(model.parameterCount())
                + ",\"context\":" + std::to_string(model.contextSize())
                + ",\"model_hex\":\"" + hex(std::filesystem::path(modelFile).filename().string()) + "\"}");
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
                    auto ids = tokenizer.encode(request.prompt);
                    if (ids.empty()) throw std::runtime_error("Nachricht ist leer.");
                    std::size_t count = 0;
                    auto start = std::chrono::steady_clock::now();
                    for (; count < request.tokens && !cancelled.load(); ++count) {
                        auto length = std::min(ids.size(), std::size_t(model.contextSize()));
                        TokenSequence context(ids.end() - length, ids.end());
                        auto logits = model.forward(context);
                        auto scores = mx::take(logits, static_cast<int>(length) - 1, 0);
                        if (!finite(scores)) throw std::runtime_error("Modell liefert nichtendliche Werte.");
                        if (cancelled.load()) break;
                        Tensor selected(0);
                        if (request.temperature == 0) selected = mx::argmax(scores);
                        else selected = mx::random::categorical(scores / Tensor(request.temperature),
                                                                -1, std::nullopt, Device::gpu);
                        auto id = selected.item<std::uint32_t>();
                        ids.push_back(id);
                        emit("{\"type\":\"token\",\"id\":\"" + request.id + "\",\"bytes_hex\":\""
                             + hex(tokenizer.decode({id})) + "\"}");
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
    Service(const std::string& model, const std::string& tokenizer)
        : worker([this, model, tokenizer] { run(model, tokenizer); }) {}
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
} // namespace

// Input: GEN <id> <maxTokens> <temperature> <UTF8 hex> | CANCEL <id> | QUIT
// Output: JSON lines. Token payloads are bytes, so incomplete UTF-8 is lossless.
int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Modell- und Tokenizerpfad fehlen.");
        Service service(argv[1], argv[2]);
        if (!service.waitUntilLoaded()) return 1;
        std::string line;
        while (std::getline(std::cin, line)) {
            std::string id;
            try {
                if (line.size() > 132000) throw std::runtime_error("Nachricht ist zu lang.");
                std::istringstream input(line);
                std::string command, extra;
                input >> command;
                if (command == "QUIT") break;
                input >> id;
                if (!validId(id)) throw std::runtime_error("Ungueltige Nachrichten-ID.");
                if (command == "CANCEL") { service.cancel(id); continue; }
                if (command != "GEN") throw std::runtime_error("Unbekannter Befehl.");
                std::size_t tokens = 0; float temperature = 0; std::string payload;
                if (!(input >> tokens >> temperature >> payload) || input >> extra
                    || tokens < 1 || tokens > 2048 || !std::isfinite(temperature)
                    || temperature < 0 || temperature > 2)
                    throw std::runtime_error("Ungueltige Generierungseinstellungen.");
                service.generate({id, unhex(payload), tokens, temperature});
            } catch (const std::exception& e) {
                error(validId(id) ? id : "", e.what());
            }
        }
    } catch (const std::exception& e) { error("", e.what(), true); return 1; }
    return 0;
}
