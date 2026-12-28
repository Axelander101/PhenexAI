#include "Generation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include "LanguageModel.h"
#include "Tokenizer.h"

namespace phenex::gpu {

std::vector<std::size_t> encode(const std::string& text) {
    std::vector<std::size_t> tokenIds;
    for (unsigned char byte : text) {
        tokenIds.push_back(byte);
    }
    return tokenIds;
}

std::string decode(const std::vector<std::size_t>& tokenIds) {
    std::string text;
    for (std::size_t id : tokenIds) {
        if (id >= 256) {
            throw std::invalid_argument("Keine Byte-ID.");
        }
        text.push_back(static_cast<char>(id));
    }
    return text;
}

namespace {

std::string generateTokens(LanguageModel& model, const Tokenizer& tokenizer,
                           const std::string& prompt, std::size_t maxNewTokens,
                           float temperature) {
    DeviceScope scope(model.getDevice());
    if (prompt.empty() || !std::isfinite(temperature) || temperature < 0.0f
        || tokenizer.size() != static_cast<std::size_t>(model.vocabularySize())) {
        throw std::invalid_argument("Ungueltige Generierungseinstellungen.");
    }
    auto tokenIds = tokenizer.encode(prompt);
    for (std::size_t step = 0; step < maxNewTokens; ++step) {
        std::size_t contextLength = std::min(tokenIds.size(), static_cast<std::size_t>(model.contextSize()));
        std::vector<std::size_t> context(tokenIds.end() - contextLength, tokenIds.end());
        auto logits = model.forward(context);
        auto scores = mx::take(logits, static_cast<int>(contextLength) - 1, 0);
        if (!finite(scores)) throw std::runtime_error("Generierung liefert NaN/Inf.");
        Tensor selected(0);
        if (temperature == 0.0f) selected = mx::argmax(scores);
        else selected = mx::random::categorical(scores / Tensor(temperature), -1,
                                               std::nullopt, model.getDevice());
        tokenIds.push_back(selected.item<std::uint32_t>());
    }
    return tokenizer.decode(tokenIds);
}

} // namespace

std::string generate(LanguageModel& model, const std::string& prompt,
                     std::size_t maxNewTokens, float temperature) {
    if (model.vocabularySize() != 256) {
        throw std::invalid_argument("BPE-Generierung braucht den passenden Tokenizer.");
    }
    Tokenizer bytes;
    return generateTokens(model, bytes, prompt, maxNewTokens, temperature);
}

std::string generate(LanguageModel& model, const Tokenizer& tokenizer,
                     const std::string& prompt, std::size_t maxNewTokens, float temperature) {
    if (model.tokenizerFingerprint() != tokenizer.fingerprint()) {
        throw std::invalid_argument("Generierungs-Tokenizer passt nicht zum Modell.");
    }
    return generateTokens(model, tokenizer, prompt, maxNewTokens, temperature);
}

} // namespace phenex::gpu
