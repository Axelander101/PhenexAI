#include "ImageProcessor.h"

#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace phenex::gpu;
namespace fs = std::filesystem;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template<class Function> void rejects(Function function) {
    bool rejected = false;
    try { function(); } catch (const std::exception&) { rejected = true; }
    require(rejected, "Ungueltige Eingabe wurde nicht abgelehnt.");
}
void closeTo(float value, float expected, float tolerance = 1e-5f) {
    require(std::abs(value - expected) <= tolerance, "Pixel/Normalisierung passt nicht.");
}
void writeImage(const fs::path& filename, std::size_t width, std::size_t height,
    const std::vector<std::uint8_t>& bytes, int channels = 3, int orientation = 1) {
    auto colorSpace = channels == 1 ? CGColorSpaceCreateDeviceGray() : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    auto data = CFDataCreate(nullptr, bytes.data(), bytes.size());
    auto provider = CGDataProviderCreateWithCFData(data);
    auto image = CGImageCreate(width, height, 8, channels * 8, width * channels, colorSpace,
        channels == 4 ? kCGImageAlphaLast : kCGImageAlphaNone, provider, nullptr, false, kCGRenderingIntentDefault);
    auto path = filename.string();
    auto url = CFURLCreateFromFileSystemRepresentation(nullptr, reinterpret_cast<const UInt8*>(path.data()), path.size(), false);
    auto destination = CGImageDestinationCreateWithURL(url, filename.extension() == ".jpg" ? CFSTR("public.jpeg") : CFSTR("public.png"), 1, nullptr);
    auto number = CFNumberCreate(nullptr, kCFNumberIntType, &orientation);
    const void* key = kCGImagePropertyOrientation;
    const void* value = number;
    auto properties = CFDictionaryCreate(nullptr, &key, &value, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    require(destination && image, "Testbild konnte nicht angelegt werden.");
    CGImageDestinationAddImage(destination, image, properties);
    bool success = CGImageDestinationFinalize(destination);
    CFRelease(properties); CFRelease(number); CFRelease(destination); CFRelease(url);
    CGImageRelease(image); CGDataProviderRelease(provider); CFRelease(data); CGColorSpaceRelease(colorSpace);
    require(success, "Testbild konnte nicht geschrieben werden.");
}
int main() {
    auto folder = fs::temp_directory_path() / ("phenex-images-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try {
        fs::create_directories(folder);
        ImageProcessor cpu(2, 2, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, Device::cpu);

        RGBImage pixels{2, 2, {255,0,0, 0,255,0, 0,0,255, 255,255,255}};
        auto file = folder / "Bild mit Umlaut ä.png";
        writeImage(file, 2, 2, pixels.pixels);
        auto loaded = cpu.load(file);
        require(loaded.width == 2 && loaded.height == 2 && loaded.pixels == pixels.pixels,
                "PNG-Laden, sRGB, Unicode-Pfad oder Ausrichtung falsch.");
        require(cpu.resizeAndCrop(loaded).pixels == pixels.pixels, "Identisches Resize muss Pixel erhalten.");
        std::cout << "PASS PNG, RGB-Kanaele, Bildausrichtung und Unicode-Pfad\n";

        ImageProcessor one(1, 1, {0,0,0}, {1,1,1}, Device::cpu);
        RGBImage stripe{3, 1, {255,0,0, 0,255,0, 0,0,255}};
        require(one.resizeAndCrop(stripe).pixels == std::vector<std::uint8_t>{0,255,0}, "Mittiger Zuschnitt fehlt.");
        RGBImage column{1, 3, stripe.pixels};
        require(one.resizeAndCrop(column).pixels == std::vector<std::uint8_t>{0,255,0}, "Vertikaler Zuschnitt fehlt.");
        RGBImage solid{1,1,{12,34,56}};
        auto up = cpu.resizeAndCrop(solid);
        for (std::size_t i = 0; i < up.pixels.size(); ++i) require(up.pixels[i] == solid.pixels[i % 3], "Upscaling falsch.");
        RGBImage edge{2,1,{0,0,0,255,255,255}};
        ImageProcessor wide(4, 2, {0,0,0}, {1,1,1}, Device::cpu);
        auto smooth = wide.resizeAndCrop(edge);
        require(smooth.pixels[3] == 64 && smooth.pixels[6] == 191, "Bilineare Interpolation falsch.");
        std::cout << "PASS mittiger Zuschnitt, Seitenverhaeltnis, Upscaling, bilineare Interpolation\n";

        auto rgba = folder / "alpha.png";
        writeImage(rgba, 1, 1, {255,0,0,0}, 4);
        require(one.load(rgba).pixels == std::vector<std::uint8_t>{255,255,255}, "Transparenz braucht weissen Hintergrund.");
        ImageProcessor black(1,1,{0,0,0},{1,1,1},Device::cpu,{0,0,0});
        require(black.load(rgba).pixels == std::vector<std::uint8_t>{0,0,0}, "Konfigurierbarer Hintergrund fehlt.");
        writeImage(folder / "gray.png", 1, 1, {0}, 1);
        require(one.load(folder / "gray.png").pixels == std::vector<std::uint8_t>{0,0,0}, "Graustufen nach RGB.");
        writeImage(folder / "rotated.jpg", 3, 2, std::vector<std::uint8_t>(18, 200), 3, 6);
        auto rotated = one.load(folder / "rotated.jpg");
        require(rotated.width == 2 && rotated.height == 3, "JPEG/EXIF-Drehung fehlt.");
        std::cout << "PASS Alpha, Hintergrundfarbe, Graustufen, JPEG und EXIF-Drehung\n";

        auto tensor = cpu.process(file);
        require(tensor.shape() == mx::Shape{1,2,2,3} && tensor.dtype() == mx::float32, "NHWC/float32-Ausgabe.");
        mx::eval(tensor);
        for (std::size_t i = 0; i < pixels.pixels.size(); ++i)
            closeTo(tensor.data<float>()[i], (pixels.pixels[i] / 255.0f - 0.5f) / 0.5f);
        ImageProcessor custom(1,1,{0.1f,0.2f,0.3f},{0.5f,0.25f,0.1f},Device::cpu);
        auto normalized = custom.normalize(custom.toTensor(solid));
        mx::eval(normalized);
        closeTo(normalized.data<float>()[0], (12/255.0f-0.1f)/0.5f);
        closeTo(normalized.data<float>()[1], (34/255.0f-0.2f)/0.25f);
        closeTo(normalized.data<float>()[2], (56/255.0f-0.3f)/0.1f);
        std::cout << "PASS Tensorform und unabhaengig berechnete Normalisierung je Kanal\n";

        require(mx::is_available(Device::gpu), "GPU fehlt.");
        auto previous = mx::default_device();
        ImageProcessor gpu(2,2,{0.5f,0.5f,0.5f},{0.5f,0.5f,0.5f},Device::gpu);
        auto actual = gpu.process(file);
        std::vector<std::uint8_t> overwrite(1024 * 1024, 123);
        require(mx::allclose(actual, tensor, 1e-5, 1e-6, false, Device::cpu).item<bool>(), "CPU/GPU-Abweichung.");
        require(mx::default_device() == previous, "Standardgeraet wurde veraendert.");
        std::cout << "PASS GPU/CPU-Gleichheit, lazy Tensor-Lebensdauer und DeviceScope\n";

        rejects([&] { ImageProcessor bad(0, 2, {0,0,0}, {1,1,1}); });
        rejects([&] { ImageProcessor bad(2, 2, {0,0,0}, {1,0,1}); });
        rejects([&] { ImageProcessor bad(2, 2, {std::numeric_limits<float>::quiet_NaN(),0,0}, {1,1,1}); });
        rejects([&] { ImageProcessor bad(2, 2, {0,0,0}, {1,std::numeric_limits<float>::infinity(),1}); });
        rejects([&] { cpu.load(folder / "missing.png"); });
        std::ofstream(folder / "broken.png") << "Kein Bild";
        rejects([&] { cpu.load(folder / "broken.png"); });
        rejects([&] { cpu.resizeAndCrop(RGBImage{2,2,{1,2,3}}); });
        rejects([&] { cpu.resizeAndCrop(RGBImage{std::numeric_limits<std::size_t>::max(),2,{}}); });
        rejects([&] { cpu.toTensor(solid); });
        rejects([&] { cpu.normalize(Tensor(0.0f)); });
        std::cout << "PASS ungueltige Groessen, Parameter, Dateien, Pixelpuffer und Tensorformen\n";
        fs::remove_all(folder);
        std::cout << "ALLE IMAGEPROCESSOR-TESTS BESTANDEN" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::error_code ignored; fs::remove_all(folder, ignored);
        std::cerr << e.what() << std::endl; return 1;
    }
}
