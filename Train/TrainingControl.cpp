#include "TrainingControl.h"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace phenex::gpu {
namespace {
volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }
std::string jsonString(const std::string& text) {
    std::string out = "\"";
    const char* digits = "0123456789abcdef";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c < 32) { out += "\\u00"; out += digits[c >> 4]; out += digits[c & 15]; }
        else out += c;
    }
    return out + '"';
}
}
const char* thermalName(ThermalLevel level) {
    switch (level) {
        case ThermalLevel::Normal: return "normal";
        case ThermalLevel::Fair: return "fair";
        case ThermalLevel::Serious: return "serious";
        case ThermalLevel::Critical: return "critical";
        default: return "unknown";
    }
}
int ThermalPolicy::activity(const TrainingSettings& settings, MachineCondition machine, double now) {
    if (machine.thermal == ThermalLevel::Critical || machine.thermal == ThermalLevel::Unknown) {
        cooling = true;
        coolSince = -1;
    }
    if (cooling) {
        if (machine.thermal == ThermalLevel::Normal || machine.thermal == ThermalLevel::Fair) {
            if (coolSince < 0) coolSince = now;
            if (now - coolSince >= 30) {
                cooling = false;
                automaticActivity = 10;
                lastAdjustment = now;
            }
        } else coolSince = -1;
        if (cooling) return 0;
    }
    if (settings.paused || settings.stop || settings.chatBusy || (settings.onlyAC && !machine.onAC)) return 0;
    if (lastAdjustment < 0) lastAdjustment = now;
    if (machine.thermal == ThermalLevel::Serious) {
        automaticActivity = 10;
        lastAdjustment = now;
        return 10;
    }
    if (machine.thermal == ThermalLevel::Fair) {
        automaticActivity = std::min(automaticActivity, 25);
        lastAdjustment = now;
    } else if (now - lastAdjustment >= 5) {
        automaticActivity = std::min(100, automaticActivity + 10);
        lastAdjustment = now;
    }
    int activity = settings.mode == "full" ? 100 : settings.activity;
    if (settings.mode == "auto") activity = std::min(activity, automaticActivity);
    if (machine.thermal == ThermalLevel::Fair) activity = std::min(activity, 25);
    return std::clamp(activity, 10, 100);
}
TrainingControl::TrainingControl(std::filesystem::path configuration, std::filesystem::path status)
    : configuration(std::move(configuration)), status(std::move(status)) {}
void TrainingControl::installSignalHandlers() {
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);
}
void TrainingControl::poll() {
    auto now = Clock::now();
    signalStop = interrupted != 0;
    if (now < nextPoll) return;
    nextPoll = now + std::chrono::milliseconds(250);
    try {
        std::ifstream input(configuration);
        if (!input) throw std::runtime_error("Steuerdatei fehlt; Training pausiert.");
        std::map<std::string, std::string> values;
        std::string line;
        while (std::getline(input, line)) {
            auto separator = line.find('=');
            if (separator == std::string::npos || !values.emplace(line.substr(0, separator), line.substr(separator + 1)).second)
                throw std::runtime_error("Ungueltige Steuerdatei; Training pausiert.");
        }
        auto boolean = [&](const char* key) {
            auto value = values.at(key);
            if (value != "0" && value != "1") throw std::runtime_error("Ungueltiger Schalter.");
            return value == "1";
        };
        TrainingSettings checked;
        checked.mode = values.at("mode");
        if (values.at("version") != "1" || (checked.mode != "full" && checked.mode != "background" && checked.mode != "auto"))
            throw std::runtime_error("Ungueltiger Trainingsmodus.");
        std::size_t parsed = 0;
        checked.activity = std::stoi(values.at("activity"), &parsed);
        if (parsed != values.at("activity").size() || checked.activity < 10 || checked.activity > 100)
            throw std::runtime_error("Aktivitaet muss zwischen 10 und 100 liegen.");
        checked.paused = boolean("paused");
        checked.stop = boolean("stop");
        checked.onlyAC = boolean("only_ac");
        checked.chatBusy = boolean("chat_busy");
        settings = checked;
        configurationOK = true;
        error.clear();
    } catch (const std::exception& e) { configurationOK = false; error = e.what(); }
    machine = machineCondition();
    effectiveActivity = policy.activity(settings, machine, std::chrono::duration<double>(now - started).count());
    double delay = lastWorkSeconds * (100.0 / std::max(10, effectiveActivity) - 1.0);
    nextWork = workEnded + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(delay));
}
std::size_t TrainingControl::beforeWork(std::size_t remaining) {
    while (true) {
        poll();
        if (signalStop || settings.stop) { state = "stopping"; progress(phase, epoch, examples, total, steps, loss); return 0; }
        if (!configurationOK) state = "control_error";
        else if (settings.paused) state = "paused";
        else if (policy.isCooling()) state = "cooling";
        else if (settings.chatBusy) state = "chat";
        else if (settings.onlyAC && !machine.onAC) state = "battery";
        else state = Clock::now() < nextWork ? "waiting" : "running";
        progress(phase, epoch, examples, total, steps, loss);
        if (configurationOK && effectiveActivity > 0 && !settings.paused && !(settings.onlyAC && !machine.onAC) && Clock::now() >= nextWork)
            return std::min(remaining, settings.mode == "full" && effectiveActivity == 100 ? std::size_t(64) : std::size_t(8));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}
void TrainingControl::completedWork(double seconds) {
    // Nach jedem synchronisierten GPU-Paket ein Zeitbudget freigeben.
    // poll() laesst einen Wechsel auf Vollmodus noch waehrend einer Pause wirken.
    workEnded = Clock::now();
    lastWorkSeconds = seconds;
    double delay = seconds * (100.0 / std::max(10, effectiveActivity) - 1.0);
    nextWork = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(delay));
    nextPoll = {};
}
void TrainingControl::progress(const std::string& newPhase, std::uint64_t newEpoch,
    std::uint64_t newExamples, std::uint64_t newTotal, std::uint64_t newSteps, double newLoss) {
    phase = newPhase; epoch = newEpoch; examples = newExamples; total = newTotal; steps = newSteps; loss = newLoss;
    auto now = Clock::now();
    if (now < nextStatus) return;
    nextStatus = now + std::chrono::seconds(1);
    auto temporary = status; temporary += ".tmp";
    std::ofstream out(temporary);
    if (!out) throw std::runtime_error("Trainingsstatus konnte nicht geschrieben werden.");
    auto timestamp = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    out.precision(17);
    out << "{\"pid\":" << getpid() << ",\"updated\":" << timestamp
        << ",\"state\":" << jsonString(state) << ",\"phase\":" << jsonString(phase)
        << ",\"mode\":" << jsonString(settings.mode) << ",\"activity\":" << effectiveActivity
        << ",\"thermal\":" << jsonString(thermalName(machine.thermal)) << ",\"on_ac\":" << (machine.onAC ? "true" : "false")
        << ",\"epoch\":" << epoch << ",\"examples\":" << examples << ",\"total\":" << total
        << ",\"steps\":" << steps << ",\"loss\":" << (std::isfinite(loss) ? std::to_string(loss) : "null")
        << ",\"error\":" << jsonString(error) << "}";
    out.close();
    if (!out) throw std::runtime_error("Trainingsstatus konnte nicht gespeichert werden.");
    std::filesystem::rename(temporary, status);
}
void TrainingControl::finish(const std::string& finalState, const std::string& message) {
    state = finalState; error = message; effectiveActivity = 0; nextStatus = {};
    progress(phase, epoch, examples, total, steps, loss);
}
}
