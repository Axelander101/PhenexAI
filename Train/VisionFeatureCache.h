#pragma once

#include <filesystem>
#include <list>
#include <exception>
#include <unordered_map>

#include "VisionEncoder.h"
#include "TrainingControl.h"

namespace phenex::gpu {
struct VisionTrainingStopped : std::exception {
    const char* what() const noexcept override { return "Bildtraining gestoppt."; }
};

class VisionFeatureCache {
    VisionEncoder& encoder;
    ImageProcessor processor;
    std::filesystem::path folder;
    std::size_t memoryLimit, diskLimit;
    std::list<std::string> recent;
    struct Entry { Tensor value; std::list<std::string>::iterator position; };
    std::unordered_map<std::string,Entry> memory;
    std::size_t writes = 0;
    void prune();
public:
    VisionFeatureCache(VisionEncoder& encoder, std::filesystem::path folder,
                       std::size_t memoryImages = 128,
                       std::size_t diskBytes = 1024ULL*1024*1024);
    Tensor get(const std::filesystem::path& image, TrainingControl* control = nullptr);
};
}
