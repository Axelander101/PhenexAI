#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace phenex::gpu {

class LanguageModel;
class Tokenizer;

std::vector<std::size_t> encode(const std::string& text);

std::string decode(const std::vector<std::size_t>& tokenIds);

std::string generate(LanguageModel& model, const std::string& prompt,
                            std::size_t maxNewTokens, float temperature = 0.7f);

std::string generate(LanguageModel& model, const Tokenizer& tokenizer,
                     const std::string& prompt, std::size_t maxNewTokens,
                     float temperature = 0.7f);

} // namespace phenex::gpu
