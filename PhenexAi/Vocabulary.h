#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

class Vocabulary{
private:
    std::unordered_map<char, std::size_t> charToId;
    std::vector<char> idToChar;

    
public:
    void build(const std::string& text){
        charToId.clear();
        idToChar.clear();
        
        for (char charakter : text){
            if (charToId.find(charakter) == charToId.end()){
                std::size_t id = idToChar.size();
                charToId[charakter] = id;
                idToChar.push_back(charakter);
            }
        }
    }
    
    std::vector<std::size_t> encode(const std::string& text){
        std::vector<std::size_t> ids;
        
        for (char charakter : text){
            auto found = charToId.find(charakter);
            
            if(found == charToId.end()){
                throw std::invalid_argument("Zeichen ist nicht im Vocabulary enthalten.");
            }
            
            ids.push_back(found->second);
        }
        
        return ids;
    }
    
    std::string decode(const std::vector<std::size_t>& ids) const{
        std::string text;
        
        for (std::size_t id : ids){
            text.push_back(idToChar.at(id));
        }
        
        return text;
    }
    
    std::size_t size() const {
        return idToChar.size();
    }
    
    std::vector<float> oneHot(std::size_t tokenId){
        std::vector<float> output(idToChar.size(), 0.0f);
        
        output.at(tokenId) = 1.0f;
        
        return output;
    }
    
    std::vector<float> encodeContext(const std::vector<std::size_t>& tokenIds){
        std::vector<float> result;
    
        for (std::size_t i = 0; i < tokenIds.size(); ++i){
            std::vector<float> encoded = oneHot(tokenIds[i]);
            result.insert(result.end(), encoded.begin(), encoded.end());
        }
        
        return result;
    }
};

