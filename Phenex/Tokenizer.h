#pragma once

#include <unordered_map>
#include <vector>
#include <fstream>
#include <string>
#include <stdexcept>


class Tokenizer{
private:
    std::unordered_map<char, std::size_t> charToId;
    std::vector<char> idToChar;
    
    
public:
    std::string decode(const std::vector<std::size_t>& ids) const {
        std::string text;
        text.reserve(ids.size());

        for (std::size_t id : ids) {
            if (id >= size()) {
                throw std::invalid_argument("Ungueltige Token-ID.");
            }

            text.push_back(static_cast<char>(id));
        }

        return text;
    }
    
    std::vector<std::size_t> encode(const std::string& text) const {
        std::vector<std::size_t> ids;
        ids.reserve(text.size());

        for (unsigned char byte : text) {
            ids.push_back(static_cast<std::size_t>(byte));
        }

        return ids;
    }
    
    
    std::size_t size() const {
        return 256;
    }
    
    void save(const std::string& path) const {
        std::ofstream file(path);

        if (!file) {
            throw std::runtime_error("Vokabular konnte nicht gespeichert werden.");
        }

        // Als Zahlen speichern, damit auch Leerzeichen und Zeilenumbrueche gehen.
        for (unsigned char character : idToChar) {
            file << static_cast<unsigned int>(character) << '\n';
        }

        if (!file) {
            throw std::runtime_error("Fehler beim Speichern des Vokabulars.");
        }
    }

    void load(const std::string& path) {
        std::ifstream file(path);

        if (!file) {
            throw std::runtime_error("Vokabular-Datei konnte nicht geoeffnet werden.");
        }

        std::string characters;
        int value;

        while (file >> value) {
            if (value < 0 || value > 255) {
                throw std::runtime_error("Ungueltiger Zeichenwert.");
            }

            characters.push_back(static_cast<char>(value));
        }

        if (!file.eof() || characters.empty()) {
            throw std::runtime_error("Ungueltige Vokabular-Datei.");
        }

        charToId.clear();
        idToChar.clear();
    }
};

