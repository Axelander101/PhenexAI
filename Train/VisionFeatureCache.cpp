#include "VisionFeatureCache.h"
#include "Tokenizer.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace phenex::gpu {
VisionFeatureCache::VisionFeatureCache(VisionEncoder& encoder, std::filesystem::path folder,
    std::size_t memoryImages, std::size_t diskBytes)
    : encoder(encoder), processor(encoder.imageProcessor()), folder(std::move(folder)),
      memoryLimit(memoryImages), diskLimit(diskBytes) {
    if (!this->folder.empty() && diskLimit) std::filesystem::create_directories(this->folder);
}
Tensor VisionFeatureCache::get(const std::filesystem::path& image, TrainingControl* control) {
    namespace fs = std::filesystem;
    auto description = encoder.modelFingerprint() + "|bicubic-v1|" + fs::canonical(image).string()
        + "|" + std::to_string(fs::file_size(image)) + "|"
        + std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(fs::last_write_time(image).time_since_epoch()).count());
    auto key = sha256Bytes(description.data(),description.size());
    auto found = memory.find(key);
    if (found != memory.end()) {
        recent.splice(recent.begin(),recent,found->second.position);
        return found->second.value;
    }
    auto path = folder / (key+".safetensors");
    Tensor features(0.0f);
    bool loaded = false;
    if (!folder.empty() && diskLimit && fs::is_regular_file(path)) {
        try {
            auto [tensors,metadata] = mx::load_safetensors(path.string(),Device::cpu);
            auto saved = tensors.at("features");
            if (metadata.at("key") == key && saved.shape() == mx::Shape{1,encoder.tokenCount(),encoder.featureSize()}
                && saved.dtype() == mx::float16 && finite(saved)) {
                features = mx::astype(saved,mx::float32);
                mx::eval(features); loaded = true;
                std::error_code ignored; fs::last_write_time(path,fs::file_time_type::clock::now(),ignored);
            }
        } catch (const std::exception&) {}
    }
    if (!loaded) {
        if (control && control->beforeWork(1) == 0) throw VisionTrainingStopped();
        auto start = std::chrono::steady_clock::now();
        auto pixels = processor.process(image);
        auto encoded = encoder.forward(pixels);
        auto stored = mx::astype(encoded,mx::float16);
        features = mx::astype(stored,mx::float32);
        mx::eval(features);
        if (!finite(features)) throw std::runtime_error("Bildfeatures enthalten NaN/Inf.");
        if (control) control->completedWork(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
        if (!folder.empty() && diskLimit) {
            auto temporary = path; temporary += ".tmp.safetensors";
            mx::save_safetensors(temporary.string(),{{"features",stored}},{{"key",key},{"encoder",encoder.modelFingerprint()}});
            fs::rename(temporary,path);
            if (++writes % 64 == 0) prune();
        }
    }
    if (memoryLimit) {
        recent.push_front(key);
        memory.emplace(key,Entry{features,recent.begin()});
        while (memory.size() > memoryLimit) { memory.erase(recent.back()); recent.pop_back(); }
    }
    return features;
}
void VisionFeatureCache::prune() {
    namespace fs = std::filesystem;
    struct Cached { fs::path path; fs::file_time_type time; std::uintmax_t size; };
    std::vector<Cached> files;
    std::uintmax_t total = 0;
    for (const auto& entry : fs::directory_iterator(folder)) {
        auto name = entry.path().stem().string();
        if (!entry.is_regular_file() || entry.path().extension() != ".safetensors" || name.size() != 64
            || name.find_first_not_of("0123456789abcdef") != std::string::npos) continue;
        auto size = entry.file_size(); total += size;
        files.push_back({entry.path(),entry.last_write_time(),size});
    }
    std::sort(files.begin(),files.end(),[](const auto& a, const auto& b) { return a.time < b.time; });
    for (const auto& file : files) {
        if (total <= diskLimit) break;
        std::error_code error;
        if (fs::remove(file.path,error)) total -= file.size;
    }
}
}
