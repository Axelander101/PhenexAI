#include <sstream>
#include "Dataset.h"
#include "Tokenizer.h"

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace phenex::gpu {

void Dataset::addWindow(Batch& batch, std::size_t start) const {
    auto add = [&](const auto& ids) {
        batch.inputs.emplace_back(ids.begin() + start, ids.begin() + start + contextLength);
        batch.targets.emplace_back(ids.begin() + start + 1, ids.begin() + start + contextLength + 1);
    };
    if (bpeMode) add(subwordIds);
    else add(tokenIds);
}

Dataset::Dataset(const std::string& filename, std::size_t sequenceLength,
                 std::uint32_t seed)
    : contextLength(sequenceLength), generator(seed) {
    if (contextLength == 0) {
        throw std::invalid_argument("Kontextlaenge muss positiv sein.");
    }

    // Ein Byte pro Token statt acht Bytes pro size_t. Direkt in den
    // Zielspeicher lesen, ohne eine zweite Kopie der gesamten Textdatei.
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Textdatei fehlt: " + filename);
    }
    auto end = file.tellg();
    if (end < 0) {
        throw std::runtime_error("Dateigroesse konnte nicht gelesen werden: " + filename);
    }
    auto bytes = static_cast<std::uintmax_t>(static_cast<std::streamoff>(end));
    if (bytes <= contextLength) {
        throw std::runtime_error("Text braucht mindestens Kontextlaenge+1 Bytes.");
    }
    if (bytes > tokenIds.max_size()
        || bytes > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("Textdatei ist zu gross: " + filename);
    }
    rawByteCount = bytes;
    tokenIds.resize(static_cast<std::size_t>(bytes));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(tokenIds.data()),
                   static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("Lesefehler: " + filename);
    }
}


namespace {

std::string cacheHeader(const std::string& tokenizerId, const std::string& sourceId,
                        const std::string& payloadId, std::size_t vocabularySize,
                        std::uint64_t bytes, std::uint64_t tokens) {
    std::ostringstream text;
    text << "PHENEX_TOKEN_CACHE_1\n" << tokenizerId << '\n' << sourceId << '\n'
         << payloadId << '\n' << std::setfill('0') << std::setw(8) << vocabularySize << '\n'
         << std::setw(20) << bytes << '\n' << std::setw(20) << tokens << '\n';
    return text.str();
}

std::uint64_t readNumber(std::istream& file, std::size_t width) {
    std::string text;
    if (!std::getline(file, text) || text.size() != width) throw std::runtime_error("Cache-Zahl ungueltig.");
    for (unsigned char c : text) if (c < '0' || c > '9') throw std::runtime_error("Cache-Zahl ungueltig.");
    return std::stoull(text);
}

bool readCache(const std::string& filename, const Tokenizer& tokenizer,
               const std::string& sourceId, std::uint64_t sourceBytes,
               std::vector<std::uint16_t>& result) {
    try {
        std::ifstream file(filename, std::ios::binary);
        if (!file) return false;
        std::string magic, tokenizerId, sourceHash, payloadId;
        if (!std::getline(file, magic) || !std::getline(file, tokenizerId)
            || !std::getline(file, sourceHash) || !std::getline(file, payloadId)
            || magic != "PHENEX_TOKEN_CACHE_1" || tokenizerId != tokenizer.fingerprint()
            || sourceHash != sourceId || payloadId.size() != 64) return false;
        auto vocabulary = readNumber(file, 8);
        auto bytes = readNumber(file, 20);
        auto count = readNumber(file, 20);
        auto start = file.tellg();
        if (start < 0 || vocabulary != tokenizer.size() || bytes != sourceBytes
            || count > sourceBytes || count > result.max_size()
            || count > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) / 2
            || std::filesystem::file_size(filename) != static_cast<std::uint64_t>(start) + count * 2) return false;
        std::vector<std::uint16_t> loaded(static_cast<std::size_t>(count));
        if (!file.read(reinterpret_cast<char*>(loaded.data()), static_cast<std::streamsize>(count * 2))) return false;
        if (sha256Bytes(loaded.data(), loaded.size() * 2) != payloadId) return false;
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        for (auto& id : loaded) id = static_cast<std::uint16_t>((id >> 8) | (id << 8));
#endif
        for (auto id : loaded) if (id >= tokenizer.size()) return false;
        result = std::move(loaded);
        return true;
    } catch (const std::runtime_error&) { return false; }
      catch (const std::invalid_argument&) { return false; }
      catch (const std::out_of_range&) { return false; }
}

void createCache(const std::string& source, const std::string& filename,
                 const Tokenizer& tokenizer, const std::string& sourceId,
                 std::uint64_t sourceBytes) {
    std::filesystem::path destination(filename);
    if (destination.has_parent_path()) std::filesystem::create_directories(destination.parent_path());
    auto temporary = destination;
    temporary += ".tmp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    auto tokenizerId = tokenizer.fingerprint();
    auto header = cacheHeader(tokenizerId, sourceId, std::string(64, '0'), tokenizer.size(), sourceBytes, 0);
    try {
        std::ofstream file(temporary, std::ios::binary);
        file.write(header.data(), header.size());
        std::uint64_t count = 0, progress = 0, decodedBytes = 0;
        std::vector<std::size_t> lengths;
        for (std::size_t i = 0; i < tokenizer.size(); ++i) lengths.push_back(tokenizer.byteLength(i));
        std::cout << "Erzeuge BPE-Token-Cache: " << filename << std::endl;
        tokenizer.encodeFile(source, [&](const std::vector<Tokenizer::Id>& ids) {
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            auto littleEndian = ids;
            for (auto& id : littleEndian) id = static_cast<std::uint16_t>((id >> 8) | (id << 8));
            file.write(reinterpret_cast<const char*>(littleEndian.data()), littleEndian.size() * 2);
#else
            file.write(reinterpret_cast<const char*>(ids.data()), ids.size() * 2);
#endif
            if (!file) throw std::runtime_error("BPE-Token-Cache konnte nicht geschrieben werden.");
            count += ids.size();
            for (auto id : ids) decodedBytes += lengths.at(id);
            if (count / 10000000 != progress) {
                progress = count / 10000000;
                std::cout << "BPE-Tokens: " << count << std::endl;
            }
        });
        file.close();
        if (!file || decodedBytes != sourceBytes || sha256File(source) != sourceId) throw std::runtime_error("Quelldatei wurde geaendert oder Schreiben fehlgeschlagen.");
        auto payloadId = sha256File(temporary.string(), header.size());
        auto finalHeader = cacheHeader(tokenizerId, sourceId, payloadId, tokenizer.size(), sourceBytes, count);
        if (finalHeader.size() != header.size()) throw std::logic_error("Cache-Headergroesse hat sich geaendert.");
        std::fstream output(temporary, std::ios::binary | std::ios::in | std::ios::out);
        output.write(finalHeader.data(), finalHeader.size());
        output.close();
        if (!output) throw std::runtime_error("BPE-Cache-Header konnte nicht geschrieben werden.");
        std::filesystem::rename(temporary, destination);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

} // namespace

Dataset::Dataset(const std::string& textFile, const Tokenizer& tokenizer,
                 std::size_t sequenceLength, const std::string& cacheFile,
                 std::uint32_t seed)
    : bpeMode(true), contextLength(sequenceLength), generator(seed) {
    if (contextLength == 0 || cacheFile.empty()) throw std::invalid_argument("Ungueltiger BPE-Datensatz.");
    if (std::filesystem::absolute(textFile).lexically_normal()
        == std::filesystem::absolute(cacheFile).lexically_normal()
        || (std::filesystem::exists(cacheFile) && std::filesystem::equivalent(textFile, cacheFile))) {
        throw std::invalid_argument("Textdatei und Token-Cache muessen verschieden sein.");
    }
    rawByteCount = std::filesystem::file_size(textFile);
    auto sourceId = sha256File(textFile);
    if (!readCache(cacheFile, tokenizer, sourceId, rawByteCount, subwordIds)) {
        createCache(textFile, cacheFile, tokenizer, sourceId, rawByteCount);
        if (!readCache(cacheFile, tokenizer, sourceId, rawByteCount, subwordIds)) {
            throw std::runtime_error("BPE-Token-Cache ist ungueltig.");
        }
    }
    if (subwordIds.size() <= contextLength) throw std::runtime_error("Text braucht mindestens Kontextlaenge+1 BPE-Tokens.");
    for (std::size_t i = 0; i < tokenizer.size(); ++i) tokenByteLengths.push_back(tokenizer.byteLength(i));
}

std::size_t Dataset::tokenCount() const { return bpeMode ? subwordIds.size() : tokenIds.size(); }
std::uint64_t Dataset::sourceByteCount() const { return rawByteCount; }

std::uint64_t Dataset::bytesInTargets(const Batch& batch) const {
    std::uint64_t bytes = 0;
    for (const auto& target : batch.targets) {
        if (!bpeMode) bytes += target.size();
        else for (std::size_t id : target) bytes += tokenByteLengths.at(id);
    }
    return bytes;
}

std::size_t Dataset::size() const {
    return (tokenCount() - 1) / contextLength;
}

std::size_t Dataset::sequenceLength() const {
    return contextLength;
}

Batch Dataset::randomBatch(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("Batch darf nicht leer sein.");
    }

    std::size_t lastStart = tokenCount() - contextLength - 1;
    std::uniform_int_distribution<std::size_t> chooseStart(0, lastStart);
    Batch batch;
    for (std::size_t i = 0; i < count; ++i) {
        addWindow(batch, chooseStart(generator));
    }
    return batch;
}

Batch Dataset::validationBatch(std::size_t first, std::size_t count) const {
    if (first >= size() || count == 0) {
        throw std::invalid_argument("Ungueltiger Validierungsbereich.");
    }

    count = std::min(count, size() - first);
    Batch batch;
    for (std::size_t i = 0; i < count; ++i) {
        std::size_t start = (first + i) * contextLength;
        addWindow(batch, start);
    }
    return batch;
}

} // namespace phenex::gpu

namespace phenex::gpu {
std::string Dataset::randomState() const {
    std::ostringstream stream;
    stream << generator;
    return stream.str();
}
void Dataset::restoreRandomState(const std::string& state) {
    std::istringstream stream(state);
    std::mt19937 restored;
    if (!(stream >> restored)) throw std::invalid_argument("Ungueltiger Dataset-Zufallszustand.");
    generator = restored;
}
}
