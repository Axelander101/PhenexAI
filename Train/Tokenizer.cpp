#include "Tokenizer.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace phenex::gpu {
namespace {

std::string digestText(const unsigned char* digest) {
    std::ostringstream text;
    for (std::size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        text << std::hex << std::setw(2) << std::setfill('0') << unsigned(digest[i]);
    }
    return text.str();
}

// Byte-basiert und locale-unabhaengig. Auch ungueltige UTF-8-Bytes bleiben erhalten.
int byteKind(unsigned char byte) {
    if (byte == ' ') return 0;
    if (byte >= 128 || (byte >= 'a' && byte <= 'z')
        || (byte >= 'A' && byte <= 'Z') || byte == '_') return 1;
    if (byte >= '0' && byte <= '9') return 2;
    if (byte >= 9 && byte <= 13) return 3;
    return 4;
}

} // namespace

std::string sha256Bytes(const void* data, std::size_t size) {
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    const auto* bytes = static_cast<const unsigned char*>(data);
    while (size != 0) {
        auto count = std::min<std::size_t>(size, 1024 * 1024);
        CC_SHA256_Update(&context, bytes, static_cast<CC_LONG>(count));
        bytes += count;
        size -= count;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context);
    return digestText(digest);
}

std::string sha256File(const std::string& filename, std::uint64_t offset) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) throw std::runtime_error("Datei fehlt: " + filename);
    file.seekg(static_cast<std::streamoff>(offset));
    if (!file) throw std::runtime_error("Ungueltiger Dateibereich: " + filename);
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    std::array<char, 65536> buffer;
    while (file.read(buffer.data(), buffer.size()) || file.gcount() != 0) {
        CC_SHA256_Update(&context, buffer.data(), static_cast<CC_LONG>(file.gcount()));
    }
    if (!file.eof()) throw std::runtime_error("Lesefehler: " + filename);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context);
    return digestText(digest);
}

Tokenizer::Tokenizer() {
    for (int byte = 0; byte < 256; ++byte) vocabulary.emplace_back(1, static_cast<char>(byte));
}

std::size_t Tokenizer::size() const { return vocabulary.size(); }
std::size_t Tokenizer::byteLength(std::size_t id) const { return vocabulary.at(id).size(); }
std::uint64_t Tokenizer::pairKey(Id left, Id right) {
    return (std::uint64_t(left) << 32) | std::uint64_t(right);
}

void Tokenizer::visitPieces(std::istream& input,
                           const std::function<void(const std::string&)>& consume) {
    std::string piece;
    int kind = -1;
    std::array<char, 65536> buffer;
    while (input.read(buffer.data(), buffer.size()) || input.gcount() != 0) {
        for (std::streamsize i = 0; i < input.gcount(); ++i) {
            unsigned char byte = static_cast<unsigned char>(buffer[i]);
            int nextKind = byteKind(byte);
            if (piece.size() == maximumPieceBytes) {
                consume(piece);
                piece.clear();
                kind = -1;
            }
            // Genau das letzte Leerzeichen an ein folgendes Wort/Zahl/Satzzeichen haengen.
            if (kind == 0 && nextKind != 0 && nextKind != 3) {
                if (piece.size() > 1) consume(piece.substr(0, piece.size() - 1));
                piece.assign(1, ' ');
                kind = nextKind;
            } else if (!piece.empty() && nextKind != kind) {
                consume(piece);
                piece.clear();
            }
            piece.push_back(static_cast<char>(byte));
            kind = nextKind;
        }
    }
    if (!input.eof()) throw std::runtime_error("Fehler beim Lesen der Tokenizer-Eingabe.");
    if (!piece.empty()) consume(piece);
}

std::vector<Tokenizer::Id> Tokenizer::encodePiece(const std::string& piece) const {
    std::vector<Id> ids;
    ids.reserve(piece.size());
    for (unsigned char byte : piece) ids.push_back(byte);
    // Bei maximal 64 Bytes pro Teilstueck bleibt diese direkte BPE-Schleife klein.
    while (ids.size() > 1) {
        std::size_t bestRank = merges.size(), bestPosition = ids.size();
        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            auto found = ranks.find(pairKey(ids[i], ids[i + 1]));
            if (found != ranks.end() && found->second < bestRank) {
                bestRank = found->second;
                bestPosition = i;
            }
        }
        if (bestPosition == ids.size()) break;
        ids[bestPosition] = static_cast<Id>(256 + bestRank);
        ids.erase(ids.begin() + bestPosition + 1);
    }
    return ids;
}

std::vector<std::size_t> Tokenizer::encode(const std::string& text) const {
    std::istringstream input(text);
    std::vector<std::size_t> result;
    visitPieces(input, [&](const std::string& piece) {
        auto ids = encodePiece(piece);
        result.insert(result.end(), ids.begin(), ids.end());
    });
    return result;
}

std::string Tokenizer::decode(const std::vector<std::size_t>& ids) const {
    std::string result;
    for (std::size_t id : ids) result += vocabulary.at(id);
    return result;
}

void Tokenizer::encodeFile(const std::string& filename,
                          const std::function<void(const std::vector<Id>&)>& consume) const {
    std::ifstream input(filename, std::ios::binary);
    if (!input) throw std::runtime_error("Textdatei fehlt: " + filename);
    std::unordered_map<std::string, std::vector<Id>> cache;
    std::vector<Id> buffer;
    buffer.reserve(65536 + maximumPieceBytes);
    visitPieces(input, [&](const std::string& piece) {
        auto found = cache.find(piece);
        if (found != cache.end()) {
            buffer.insert(buffer.end(), found->second.begin(), found->second.end());
        } else {
            auto ids = encodePiece(piece);
            buffer.insert(buffer.end(), ids.begin(), ids.end());
            if (cache.size() < 100000) cache.emplace(piece, std::move(ids));
        }
        if (buffer.size() >= 65536) {
            consume(buffer);
            buffer.clear();
        }
    });
    if (!buffer.empty()) consume(buffer);
}

void Tokenizer::addMerge(Id left, Id right) {
    if (vocabulary.size() >= 65536 || left >= vocabulary.size() || right >= vocabulary.size()
        || ranks.contains(pairKey(left, right))) {
        throw std::runtime_error("Ungueltige BPE-Mergeregel.");
    }
    std::string token = vocabulary[left] + vocabulary[right];
    if (token.size() > maximumPieceBytes) throw std::runtime_error("BPE-Token ist zu lang.");
    ranks.emplace(pairKey(left, right), merges.size());
    merges.emplace_back(left, right);
    vocabulary.push_back(std::move(token));
}

void Tokenizer::learn(Frequencies frequencies, std::size_t vocabularySize,
                      const Progress& progress) {
    if (vocabularySize < 256 || vocabularySize > 65536) {
        throw std::invalid_argument("BPE-Vokabulargroesse muss zwischen 256 und 65536 liegen.");
    }
    struct Word { std::vector<Id> ids; std::uint64_t frequency; };
    std::vector<std::pair<std::string, std::uint64_t>> sorted(frequencies.begin(), frequencies.end());
    frequencies.clear();
    frequencies.rehash(0);
    std::sort(sorted.begin(), sorted.end());
    std::vector<Word> words;
    for (const auto& [text, frequency] : sorted) {
        Word word{{}, frequency};
        for (unsigned char byte : text) word.ids.push_back(byte);
        words.push_back(std::move(word));
    }
    sorted.clear();
    sorted.shrink_to_fit();

    using Counts = std::unordered_map<std::uint64_t, std::int64_t>;
    Counts counts;
    std::unordered_map<std::uint64_t, std::unordered_set<std::size_t>> locations;
    auto pairsIn = [&](const std::vector<Id>& ids) {
        Counts pairs;
        for (std::size_t i = 0; i + 1 < ids.size(); ++i) ++pairs[pairKey(ids[i], ids[i + 1])];
        return pairs;
    };
    for (std::size_t i = 0; i < words.size(); ++i) {
        for (auto [pair, count] : pairsIn(words[i].ids)) {
            counts[pair] += count * static_cast<std::int64_t>(words[i].frequency);
            locations[pair].insert(i);
        }
    }
    struct Candidate {
        std::int64_t count;
        std::uint64_t pair;
        bool operator<(const Candidate& other) const {
            return count != other.count ? count < other.count : pair > other.pair;
        }
    };
    std::priority_queue<Candidate> queue;
    std::unordered_set<std::uint64_t> blocked;
    std::unordered_set<std::string> existing(vocabulary.begin(), vocabulary.end());
    auto rebuildQueue = [&]() {
        queue = {};
        for (auto [pair, count] : counts) {
            if (count >= 2 && !blocked.contains(pair)) queue.push({count, pair});
        }
    };
    rebuildQueue();
    while (vocabulary.size() < vocabularySize) {
        while (!queue.empty()) {
            const auto& top = queue.top();
            if (!blocked.contains(top.pair) && counts.contains(top.pair)
                && counts.at(top.pair) == top.count && top.count >= 2) break;
            queue.pop();
        }
        if (queue.empty()) throw std::runtime_error("Zu wenig verschiedene Trainingsdaten fuer das BPE-Vokabular.");
        auto chosen = queue.top();
        queue.pop();
        Id left = static_cast<Id>(chosen.pair >> 32), right = static_cast<Id>(chosen.pair);
        std::string token = vocabulary[left] + vocabulary[right];
        // Identische Bytefolgen bekommen keine zweiten, unnoetigen Token-IDs.
        if (existing.contains(token)) { blocked.insert(chosen.pair); continue; }
        Id newId = static_cast<Id>(vocabulary.size());
        addMerge(left, right);
        existing.insert(std::move(token));
        std::vector<std::size_t> affected(locations[chosen.pair].begin(), locations[chosen.pair].end());
        Counts deltas;
        for (std::size_t wordId : affected) {
            auto& word = words[wordId];
            auto before = pairsIn(word.ids);
            std::vector<Id> merged;
            for (std::size_t i = 0; i < word.ids.size(); ++i) {
                if (i + 1 < word.ids.size() && word.ids[i] == left && word.ids[i + 1] == right) {
                    merged.push_back(newId);
                    ++i;
                } else merged.push_back(word.ids[i]);
            }
            word.ids = std::move(merged);
            auto after = pairsIn(word.ids);
            for (auto [pair, count] : before) {
                deltas[pair] -= count * static_cast<std::int64_t>(word.frequency);
                if (!after.contains(pair)) locations[pair].erase(wordId);
            }
            for (auto [pair, count] : after) {
                deltas[pair] += count * static_cast<std::int64_t>(word.frequency);
                if (!before.contains(pair)) locations[pair].insert(wordId);
            }
        }
        for (auto [pair, delta] : deltas) {
            auto& count = counts[pair];
            count += delta;
            if (count < 0) throw std::logic_error("BPE-Paarzaehler wurde negativ.");
            if (count == 0) { locations.erase(pair); counts.erase(pair); }
            else if (count >= 2 && !blocked.contains(pair)) queue.push({count, pair});
        }
        if (vocabulary.size() % 256 == 0) rebuildQueue();
        if (progress && (vocabulary.size() % 256 == 0 || vocabulary.size() == vocabularySize)) {
            progress(vocabulary.size(), vocabularySize);
        }
    }
}

void Tokenizer::train(const std::string& text, std::size_t vocabularySize, Progress progress) {
    Frequencies frequencies;
    std::istringstream input(text);
    visitPieces(input, [&](const std::string& piece) { ++frequencies[piece]; });
    Tokenizer candidate;
    candidate.learn(std::move(frequencies), vocabularySize, progress);
    *this = std::move(candidate);
}

void Tokenizer::trainFile(const std::string& filename, std::size_t vocabularySize,
                          std::size_t sampleBytes, Progress progress) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0 || sampleBytes == 0) throw std::runtime_error("Ungueltige BPE-Trainingsdatei.");
    auto fileBytes = static_cast<std::uint64_t>(file.tellg());
    std::size_t budget = static_cast<std::size_t>(std::min<std::uint64_t>(fileBytes, sampleBytes));
    std::size_t chunks = fileBytes <= sampleBytes ? 1
        : std::min<std::size_t>(64, std::max<std::size_t>(1, budget / 65536));
    std::size_t chunkBytes = budget / chunks;
    Frequencies frequencies;
    for (std::size_t i = 0; i < chunks; ++i) {
        std::size_t count = i + 1 == chunks ? budget - chunkBytes * i : chunkBytes;
        std::uint64_t offset = chunks == 1 ? 0 : (fileBytes - count) * i / (chunks - 1);
        file.clear();
        file.seekg(static_cast<std::streamoff>(offset));
        std::string text(count, '\0');
        if (!file.read(text.data(), count)) throw std::runtime_error("BPE-Stichprobe konnte nicht gelesen werden.");
        std::istringstream input(text);
        visitPieces(input, [&](const std::string& piece) { ++frequencies[piece]; });
    }
    Tokenizer candidate;
    candidate.learn(std::move(frequencies), vocabularySize, progress);
    *this = std::move(candidate);
}

std::string Tokenizer::serialize() const {
    std::ostringstream text;
    text << "PHENEX_BYTE_BPE_1\nASCII_SPACE_PREFIX_64_V1\n" << merges.size() << '\n';
    for (auto [left, right] : merges) text << left << ' ' << right << '\n';
    return text.str();
}

std::string Tokenizer::fingerprint() const {
    auto text = serialize();
    return sha256Bytes(text.data(), text.size());
}

void Tokenizer::save(const std::string& filename) const {
    std::filesystem::path destination(filename);
    if (destination.has_parent_path()) std::filesystem::create_directories(destination.parent_path());
    auto temporary = destination;
    temporary += ".tmp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    try {
        std::ofstream file(temporary, std::ios::binary);
        file << serialize();
        file.close();
        if (!file) throw std::runtime_error("BPE-Tokenizer konnte nicht gespeichert werden.");
        std::filesystem::rename(temporary, destination);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

void Tokenizer::load(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    std::string format, pretokenizer;
    std::size_t count = 0;
    if (!(file >> format >> pretokenizer >> count) || format != "PHENEX_BYTE_BPE_1"
        || pretokenizer != "ASCII_SPACE_PREFIX_64_V1" || count > 65536 - 256) {
        throw std::runtime_error("Ungueltiger BPE-Tokenizer: " + filename);
    }
    Tokenizer candidate;
    std::unordered_set<std::string> existing(candidate.vocabulary.begin(), candidate.vocabulary.end());
    for (std::size_t i = 0; i < count; ++i) {
        std::size_t left, right;
        if (!(file >> left >> right) || left >= candidate.size() || right >= candidate.size()) {
            throw std::runtime_error("Ungueltige Token-ID in BPE-Regeln.");
        }
        auto token = candidate.vocabulary[left] + candidate.vocabulary[right];
        if (!existing.insert(token).second) throw std::runtime_error("Doppelte Bytefolge im BPE-Vokabular.");
        candidate.addMerge(static_cast<Id>(left), static_cast<Id>(right));
    }
    std::string extra;
    if (file >> extra) throw std::runtime_error("Unerwarteter Inhalt nach BPE-Regeln.");
    *this = std::move(candidate);
}

} // namespace phenex::gpu
