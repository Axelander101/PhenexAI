#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <random>

namespace phenex::gpu {

class Tokenizer;

struct Batch {
    std::vector<std::vector<std::size_t>> inputs;
    std::vector<std::vector<std::size_t>> targets;
};

class Dataset {
private:
    std::vector<std::uint8_t> tokenIds;
    std::vector<std::uint16_t> subwordIds;
    std::vector<std::size_t> tokenByteLengths;
    bool bpeMode = false;
    std::uint64_t rawByteCount = 0;
    std::size_t contextLength;
    std::mt19937 generator;

    void addWindow(Batch& batch, std::size_t start) const;

public:
    Dataset(const std::string& filename, std::size_t sequenceLength,
            std::uint32_t seed = 42);

    Dataset(const std::string& textFile, const Tokenizer& tokenizer,
            std::size_t sequenceLength, const std::string& cacheFile,
            std::uint32_t seed = 42);

    std::size_t size() const;
    std::size_t tokenCount() const;
    std::uint64_t sourceByteCount() const;
    std::uint64_t bytesInTargets(const Batch& batch) const;

    std::size_t sequenceLength() const;

    std::string randomState() const;
    void restoreRandomState(const std::string& state);

    Batch randomBatch(std::size_t count);

    Batch validationBatch(std::size_t first, std::size_t count) const;
};

} // namespace phenex::gpu
