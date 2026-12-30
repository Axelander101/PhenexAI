#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "Core.h"

namespace phenex::gpu {


enum class ImageResampling { Bilinear, Bicubic };

struct RGBImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<std::uint8_t> pixels;
};

class ImageProcessor {
private:
    std::size_t targetWidth;
    std::size_t targetHeight;
    std::array<float, 3> mean;
    std::array<float, 3> standardDeviation;
    std::array<std::uint8_t, 3> background;
    Device device;
    ImageResampling resampling;

public:

    ImageProcessor(std::size_t width, std::size_t height,
                   std::array<float, 3> mean,
                   std::array<float, 3> standardDeviation,
                   Device device = Device::gpu,
                   std::array<std::uint8_t, 3> background = {255, 255, 255},
                   ImageResampling resampling = ImageResampling::Bilinear);


    RGBImage load(const std::filesystem::path& filename) const;


    RGBImage resizeAndCrop(const RGBImage& image) const;


    Tensor toTensor(const RGBImage& image) const;


    Tensor normalize(const Tensor& pixels) const;


    Tensor process(const std::filesystem::path& filename) const;
};

}
