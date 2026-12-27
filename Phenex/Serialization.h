#pragma once

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace Serialization {

inline void write(std::ostream& file, float value) {
    file << std::setprecision(std::numeric_limits<float>::max_digits10)
         << value << '\n';

    if (!file) {
        throw std::runtime_error("Fehler beim Schreiben.");
    }
}

inline void read(std::istream& file, float& value) {
    if (!(file >> value) || !std::isfinite(value)) {
        throw std::runtime_error("Ungueltiger Parameterwert.");
    }
}


template<typename T>
void write(std::ostream& file, const std::vector<T>& values) {
    file << values.size() << '\n';

    for (const auto& value : values) {
        write(file, value);
    }

    if (!file) {
        throw std::runtime_error("Fehler beim Schreiben.");
    }
}


template<typename T>
void read(std::istream& file, std::vector<T>& values) {
    std::size_t count = 0;

    if (!(file >> count) || count != values.size()) {
        throw std::runtime_error("Gespeicherte Groessen passen nicht.");
    }

    for (auto& value : values) {
        read(file, value);
    }
}

}
