#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace phenex::gpu {

enum class ThermalLevel { Normal, Fair, Serious, Critical, Unknown };
struct MachineCondition { ThermalLevel thermal; bool onAC; };
MachineCondition machineCondition();
const char* thermalName(ThermalLevel level);

struct TrainingSettings {
    std::string mode = "auto";
    int activity = 100;
    bool paused = false;
    bool stop = false;
    bool onlyAC = true;
    bool chatBusy = false;
};

// Zeit ist ein Parameter: Abkuehlung laesst sich ohne heissen Laptop testen.
class ThermalPolicy {
    bool cooling = false;
    double coolSince = -1;
    double lastAdjustment = -1;
    int automaticActivity = 10;
public:
    int activity(const TrainingSettings& settings, MachineCondition machine, double now);
    bool isCooling() const { return cooling; }
};

// Ein Controller pro Prozess. Konfigurationsdatei wird atomar von Python ersetzt.
class TrainingControl {
    using Clock = std::chrono::steady_clock;
    std::filesystem::path configuration, status;
    TrainingSettings settings;
    ThermalPolicy policy;
    Clock::time_point started = Clock::now(), nextPoll{}, nextStatus{}, nextWork{};
    Clock::time_point workEnded{};
    double lastWorkSeconds = 0;
    bool configurationOK = false;
    bool signalStop = false;
    int effectiveActivity = 0;
    MachineCondition machine{ThermalLevel::Unknown, false};
    std::string phase = "loading", state = "loading", error;
    std::uint64_t epoch = 0, examples = 0, total = 0, steps = 0;
    double loss = -1;
    void poll();
public:
    TrainingControl(std::filesystem::path configuration, std::filesystem::path status);
    // Liefert eine aktuell passende Mikro-Batchgroesse, oder 0 bei Stop.
    std::size_t beforeWork(std::size_t remaining);
    void completedWork(double seconds);
    void progress(const std::string& phase, std::uint64_t epoch,
                  std::uint64_t examples, std::uint64_t total,
                  std::uint64_t steps, double loss = -1);
    void finish(const std::string& state, const std::string& error = "");
    static void installSignalHandlers();
};
}
