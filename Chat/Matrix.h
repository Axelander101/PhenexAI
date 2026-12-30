#pragma once

#include <vector>
#include <stdexcept>

using matrix = std::vector<std::vector<float>>;


inline matrix add(const matrix& a, const matrix& b) {
    if (a.empty() || b.empty()) {
        throw std::invalid_argument("Die Matrizen dürfen nicht leer sein");
    }

    if (a.size() != b.size()) {
        throw std::invalid_argument("Unterschiedliche Zeilenanzahl");
    }

    const std::size_t columns = a[0].size();

    if (columns == 0) {
        throw std::invalid_argument("Die Zeilen dürfen nicht leer sein");
    }

    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != columns || b[i].size() != columns) {
            throw std::invalid_argument(
                "Die Matrizen müssen rechteckig und gleich gross sein"
            );
        }
    }

    matrix result = a;

    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < columns; ++j) {
            result[i][j] += b[i][j];
        }
    }

    return result;
}




inline matrix multiply(const matrix& a, const matrix& b){

    
    
    if (a.empty() || b.empty()) {
        throw std::invalid_argument("Die Matrizen dürfen nicht leer sein");
    }

    const std::size_t aColumns = a[0].size();
    const std::size_t bColumns = b[0].size();

    if (aColumns == 0 || bColumns == 0) {
        throw std::invalid_argument("Die Matrizen dürfen keine leeren Zeilen haben");
    }

    for (const auto& row : a) {
        if (row.size() != aColumns) {
            throw std::invalid_argument("Matrix a ist nicht rechteckig");
        }
    }

    for (const auto& row : b) {
        if (row.size() != bColumns) {
            throw std::invalid_argument("Matrix b ist nicht rechteckig");
        }
    }

    if (aColumns != b.size()) {
        throw std::invalid_argument("Die Matrixdimensionen passen nicht");
    }
    
    
    matrix result(a.size(), std::vector<float>(bColumns, 0.0f));

    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < b[0].size(); ++j) {
            for (std::size_t k = 0; k < a[0].size(); ++k){
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    
    return result;
}




inline matrix transpose(const matrix& input){
    
    if (input.empty()){
        throw std::invalid_argument("Der input ist leer");
    }
    
    
    const std::size_t columns = input[0].size();

    if (columns == 0) {
        throw std::invalid_argument("Die Zeilen dürfen nicht leer sein");
    }

    for (const auto& row : input) {
        if (row.size() != columns) {
            throw std::invalid_argument("Matrix ist nicht rechteckig");
        }
    }

    matrix result(input[0].size(), std::vector<float>(input.size(), 0.0f));
    
    for (std::size_t i = 0; i < input.size(); ++i) {
        for (std::size_t j = 0; j < input[0].size(); ++j) {
            result[j][i] = input[i][j];
        }
    }
    
    return result;
}
