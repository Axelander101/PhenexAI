#include "ImageProcessor.h"

#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace phenex::gpu {
namespace {

template <class T>
class AppleObject {
    T value;
public:
    explicit AppleObject(T value) : value(value) {}
    ~AppleObject() { if (value) CFRelease(value); }
    AppleObject(const AppleObject&) = delete;
    AppleObject& operator=(const AppleObject&) = delete;
    T get() const { return value; }
};

std::size_t pixelCount(std::size_t width, std::size_t height) {
    constexpr std::size_t maximumPixels = 64 * 1024 * 1024;
    if (width == 0 || height == 0 || width > maximumPixels / height) {
        throw std::invalid_argument("Bildgroesse muss positiv und hoechstens 64 Megapixel sein.");
    }
    return width * height;
}

void checkImage(const RGBImage& image) {
    if (image.pixels.size() != pixelCount(image.width, image.height) * 3) {
        throw std::invalid_argument("RGB-Bild braucht genau Breite * Hoehe * 3 Werte.");
    }
}

struct FilterTap {
    std::size_t first;
    std::vector<double> weights;
};

double cubic(double distance) {
    distance = std::abs(distance);
    if (distance < 1) return ((1.5 * distance - 2.5) * distance) * distance + 1;
    if (distance < 2) return ((-0.5 * distance + 2.5) * distance - 4) * distance + 2;
    return 0;
}
std::vector<FilterTap> filterPlan(std::size_t source, std::size_t target) {
    double scale = static_cast<double>(source) / target;
    double filterScale = std::max(1.0, scale);
    std::vector<FilterTap> result;
    result.reserve(target);
    for (std::size_t i = 0; i < target; ++i) {
        double center = (i + 0.5) * scale;
        auto first = static_cast<std::size_t>(std::max(0.0, std::ceil(center - 2 * filterScale - 0.5)));
        auto last = static_cast<std::size_t>(std::min(static_cast<double>(source - 1), std::floor(center + 2 * filterScale - 0.5)));
        FilterTap tap{first, {}};
        double sum = 0;
        for (auto sample = first; sample <= last; ++sample) {
            double weight = cubic((sample + 0.5 - center) / filterScale);
            tap.weights.push_back(weight); sum += weight;
        }
        for (auto& weight : tap.weights) weight /= sum;
        result.push_back(std::move(tap));
    }
    return result;
}
RGBImage bicubicResize(const RGBImage& image, std::size_t width, std::size_t height) {
    RGBImage horizontal{width,image.height,std::vector<std::uint8_t>(pixelCount(width,image.height)*3)};
    RGBImage result{width,height,std::vector<std::uint8_t>(pixelCount(width,height)*3)};
    auto xPlan = filterPlan(image.width,width);
    auto yPlan = filterPlan(image.height,height);
    for (std::size_t y = 0; y < image.height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const auto& tap = xPlan[x];
            for (std::size_t c = 0; c < 3; ++c) {
                double sum = 0;
                for (std::size_t i = 0; i < tap.weights.size(); ++i)
                    sum += tap.weights[i] * image.pixels[(y*image.width + tap.first+i)*3+c];
                horizontal.pixels[(y*width+x)*3+c] = static_cast<std::uint8_t>(std::clamp(std::lround(sum),0L,255L));
            }
        }
    }
    for (std::size_t y = 0; y < height; ++y) {
        const auto& tap = yPlan[y];
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
                double sum = 0;
                for (std::size_t i = 0; i < tap.weights.size(); ++i)
                    sum += tap.weights[i] * horizontal.pixels[((tap.first+i)*width+x)*3+c];
                result.pixels[(y*width+x)*3+c] = static_cast<std::uint8_t>(std::clamp(std::lround(sum),0L,255L));
            }
        }
    }
    return result;
}

std::size_t imageDimension(CFDictionaryRef properties, CFStringRef key) {
    auto number = CFDictionaryGetValue(properties, key);
    std::int64_t value = 0;
    if (!number || CFGetTypeID(number) != CFNumberGetTypeID()
        || !CFNumberGetValue(static_cast<CFNumberRef>(number), kCFNumberSInt64Type, &value)
        || value <= 0) {
        throw std::runtime_error("Bildabmessungen konnten nicht gelesen werden.");
    }
    return static_cast<std::size_t>(value);
}
}

ImageProcessor::ImageProcessor(std::size_t width, std::size_t height,
    std::array<float, 3> mean, std::array<float, 3> standardDeviation,
    Device device, std::array<std::uint8_t, 3> background, ImageResampling resampling)
    : targetWidth(width), targetHeight(height), mean(mean),
      standardDeviation(standardDeviation), background(background), device(device), resampling(resampling) {
    pixelCount(width, height);
    for (std::size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(mean[c]) || !std::isfinite(standardDeviation[c])
            || standardDeviation[c] <= 0) {
            throw std::invalid_argument("Normalisierung braucht endliche Mittelwerte und positive Standardabweichungen.");
        }
    }
}

RGBImage ImageProcessor::load(const std::filesystem::path& filename) const {
    const auto path = filename.string();
    if (path.empty() || !std::filesystem::is_regular_file(filename)) {
        throw std::runtime_error("Bilddatei wurde nicht gefunden: " + path);
    }
    AppleObject url(CFURLCreateFromFileSystemRepresentation(nullptr,
        reinterpret_cast<const UInt8*>(path.data()), static_cast<CFIndex>(path.size()), false));
    if (!url.get()) throw std::runtime_error("Ungueltiger Bildpfad.");
    AppleObject source(CGImageSourceCreateWithURL(url.get(), nullptr));
    if (!source.get() || CGImageSourceGetCount(source.get()) == 0) {
        throw std::runtime_error("Bilddatei ist unlesbar oder das Format wird nicht unterstuetzt: " + path);
    }
    AppleObject properties(CGImageSourceCopyPropertiesAtIndex(source.get(), 0, nullptr));
    if (!properties.get()) throw std::runtime_error("Bildinformationen fehlen.");
    auto width = imageDimension(properties.get(), kCGImagePropertyPixelWidth);
    auto height = imageDimension(properties.get(), kCGImagePropertyPixelHeight);
    pixelCount(width, height);


    int maximumSide = static_cast<int>(std::max(width, height));
    AppleObject side(CFNumberCreate(nullptr, kCFNumberIntType, &maximumSide));
    const void* keys[] = {kCGImageSourceCreateThumbnailFromImageAlways,
                         kCGImageSourceCreateThumbnailWithTransform,
                         kCGImageSourceThumbnailMaxPixelSize};
    const void* values[] = {kCFBooleanTrue, kCFBooleanTrue, side.get()};
    AppleObject options(CFDictionaryCreate(nullptr, keys, values, 3,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks));
    AppleObject image(CGImageSourceCreateThumbnailAtIndex(source.get(), 0, options.get()));
    if (!image.get()) throw std::runtime_error("Bild konnte nicht dekodiert werden: " + path);
    width = CGImageGetWidth(image.get());
    height = CGImageGetHeight(image.get());
    auto count = pixelCount(width, height);


    std::vector<std::uint8_t> rgba(count * 4);
    AppleObject colorSpace(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    if (!colorSpace.get()) throw std::runtime_error("sRGB-Farbraum nicht verfuegbar.");
    AppleObject context(CGBitmapContextCreate(rgba.data(), width, height, 8, width * 4,
        colorSpace.get(), static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast)
                          | static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big)));
    if (!context.get()) throw std::runtime_error("Bildspeicher konnte nicht angelegt werden.");
    CGContextSetRGBFillColor(context.get(), background[0] / 255.0,
                            background[1] / 255.0, background[2] / 255.0, 1.0);
    CGRect rectangle = CGRectMake(0, 0, width, height);
    CGContextFillRect(context.get(), rectangle);
    CGContextDrawImage(context.get(), rectangle, image.get());

    RGBImage result{width, height, std::vector<std::uint8_t>(count * 3)};
    for (std::size_t p = 0; p < count; ++p) {
        for (std::size_t c = 0; c < 3; ++c) result.pixels[p * 3 + c] = rgba[p * 4 + c];
    }
    return result;
}

RGBImage ImageProcessor::resizeAndCrop(const RGBImage& image) const {
    checkImage(image);
    if (resampling == ImageResampling::Bicubic) {
        double scale = std::max(static_cast<double>(targetWidth) / image.width,
                                static_cast<double>(targetHeight) / image.height);
        double scaledWidth = image.width * scale, scaledHeight = image.height * scale;
        if (scaledWidth > 64 * 1024 * 1024 || scaledHeight > 64 * 1024 * 1024)
            throw std::invalid_argument("Bildseitenverhaeltnis ist fuer Resize zu extrem.");
        auto width = std::max(targetWidth, static_cast<std::size_t>(scaledWidth));
        auto height = std::max(targetHeight, static_cast<std::size_t>(scaledHeight));
        auto resized = bicubicResize(image, width, height);
        auto left = (width - targetWidth) / 2, top = (height - targetHeight) / 2;
        RGBImage cropped{targetWidth,targetHeight,std::vector<std::uint8_t>(targetWidth*targetHeight*3)};
        for (std::size_t y = 0; y < targetHeight; ++y)
            std::copy_n(resized.pixels.begin() + ((top+y)*width+left)*3, targetWidth*3,
                        cropped.pixels.begin()+y*targetWidth*3);
        return cropped;
    }
    RGBImage output{targetWidth, targetHeight,
                    std::vector<std::uint8_t>(targetWidth * targetHeight * 3)};

    double scale = std::max(static_cast<double>(targetWidth) / image.width,
                            static_cast<double>(targetHeight) / image.height);
    for (std::size_t y = 0; y < targetHeight; ++y) {
        double sourceY = (y + 0.5 - targetHeight / 2.0) / scale + image.height / 2.0 - 0.5;
        sourceY = std::clamp(sourceY, 0.0, static_cast<double>(image.height - 1));
        auto y0 = static_cast<std::size_t>(sourceY);
        auto y1 = std::min(y0 + 1, image.height - 1);
        double dy = sourceY - y0;
        for (std::size_t x = 0; x < targetWidth; ++x) {
            double sourceX = (x + 0.5 - targetWidth / 2.0) / scale + image.width / 2.0 - 0.5;
            sourceX = std::clamp(sourceX, 0.0, static_cast<double>(image.width - 1));
            auto x0 = static_cast<std::size_t>(sourceX);
            auto x1 = std::min(x0 + 1, image.width - 1);
            double dx = sourceX - x0;
            for (std::size_t c = 0; c < 3; ++c) {
                auto pixel = [&](std::size_t py, std::size_t px) {
                    return image.pixels[(py * image.width + px) * 3 + c];
                };
                double top = pixel(y0, x0) * (1 - dx) + pixel(y0, x1) * dx;
                double bottom = pixel(y1, x0) * (1 - dx) + pixel(y1, x1) * dx;
                output.pixels[(y * targetWidth + x) * 3 + c] =
                    static_cast<std::uint8_t>(std::lround(top * (1 - dy) + bottom * dy));
            }
        }
    }
    return output;
}

Tensor ImageProcessor::toTensor(const RGBImage& image) const {
    checkImage(image);
    if (image.width != targetWidth || image.height != targetHeight) {
        throw std::invalid_argument("Vor toTensor muss das Bild die Zielgroesse haben.");
    }
    DeviceScope scope(device);
    Tensor bytes(image.pixels.data(), {1, dimension(targetHeight), dimension(targetWidth), 3}, mx::uint8);
    return mx::astype(bytes, mx::float32, device) / Tensor(255.0f);
}

Tensor ImageProcessor::normalize(const Tensor& pixels) const {
    if (pixels.shape() != mx::Shape{1, dimension(targetHeight), dimension(targetWidth), 3}
        || pixels.dtype() != mx::float32) {
        throw std::invalid_argument("normalize erwartet float32 mit Form [1, Hoehe, Breite, 3].");
    }
    DeviceScope scope(device);
    Tensor average(mean.data(), {3}, mx::float32);
    Tensor deviation(standardDeviation.data(), {3}, mx::float32);
    return (pixels - average) / deviation;
}

Tensor ImageProcessor::process(const std::filesystem::path& filename) const {
    return normalize(toTensor(resizeAndCrop(load(filename))));
}

}
