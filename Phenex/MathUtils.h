#pragma once


inline float loss(float input, float ziel){
    float difference = input - ziel;
    
    return difference*difference;
}
