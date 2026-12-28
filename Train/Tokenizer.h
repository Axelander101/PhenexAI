#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <istream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace phenex::gpu {

// Die Dateikennungen werden mit der Systembibliothek CommonCrypto berechnet.
std::string sha256Bytes(const void* data, std::size_t size);
std::string sha256File(const std::string& filename, std::uint64_t offset = 0);

class Tokenizer {
public:
    using Id = std::uint16_t;
    using Progress = std::function<void(std::size_t, std::size_t)>;

    Tokenizer();

    std::size_t size() const;
    std::size_t byteLength(std::size_t id) const;
    std::string fingerprint() const;

    std::vector<std::size_t> encode(const std::string& text) const;
    std::string decode(const std::vector<std::size_t>& ids) const;

    // Lernmaterial ausschliesslich aus Training, niemals aus Validierung.
    void train(const std::string& text, std::size_t vocabularySize,
               Progress progress = {});
    void trainFile(const std::string& filename, std::size_t vocabularySize = 4096,
                   std::size_t sampleBytes = 32 * 1024 * 1024, Progress progress = {});

    void save(const std::string& filename) const;
    void load(const std::string& filename);

    // Speichersparend: keine size_t-Liste fuer die gesamte Textdatei anlegen.
    void encodeFile(const std::string& filename,
                    const std::function<void(const std::vector<Id>&)>& consume) const;

private:
    static constexpr std::size_t maximumPieceBytes = 64;
    using Frequencies = std::unordered_map<std::string, std::uint64_t>;
    std::vector<std::string> vocabulary;
    std::vector<std::pair<Id, Id>> merges;
    std::unordered_map<std::uint64_t, std::size_t> ranks;

    static std::uint64_t pairKey(Id left, Id right);
    static void visitPieces(std::istream& input,
                            const std::function<void(const std::string&)>& consume);
    std::vector<Id> encodePiece(const std::string& piece) const;
    void learn(Frequencies frequencies, std::size_t vocabularySize, const Progress& progress);
    void addMerge(Id left, Id right);
    std::string serialize() const;
};

} // namespace phenex::gpu
