#pragma once

#include <unordered_map>
#include <vector>
#include <fstream>
#include <string>
#include <stdexcept>


class Vocabulary{
private:
    std::unordered_map<char, std::size_t> charToId;
    std::vector<char> idToChar;
    
    
public:
    
    void build(std::string text){
        
        for (auto charakter: text){
            if (charToId.find(charakter) == charToId.end()){
                std::size_t id = idToChar.size();
                charToId[charakter] = id;
                idToChar.push_back(charakter);
            }
        }
    }
    
    
    std::string decode(const std::vector<std::size_t>& ids){
        std::string text;
        
        for (std::size_t id: ids){
            text.push_back(idToChar.at(id));
        }
        
        return text;
    }
    
    std::vector<std::size_t> encode(const std::string& text){
        std::vector<std::size_t> ids;
        
        for (auto charakter : text){
            auto found = charToId.find(charakter);
            
            if (found == charToId.end()){
                throw std::invalid_argument("Zeichen ist nicht im Vocabulary enthalten.");
            }
            
            ids.push_back(found -> second);
        }
        
        return ids;
    }
    
    std::size_t size() const {
        return idToChar.size();
    }
};
