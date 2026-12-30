#include "TrainingControl.h"
#import <Foundation/Foundation.h>
#include <IOKit/ps/IOPowerSources.h>
#include <IOKit/ps/IOPSKeys.h>

namespace phenex::gpu {
MachineCondition machineCondition() {
    @autoreleasepool {
        ThermalLevel level = ThermalLevel::Unknown;
        switch ([[NSProcessInfo processInfo] thermalState]) {
            case NSProcessInfoThermalStateNominal: level = ThermalLevel::Normal; break;
            case NSProcessInfoThermalStateFair: level = ThermalLevel::Fair; break;
            case NSProcessInfoThermalStateSerious: level = ThermalLevel::Serious; break;
            case NSProcessInfoThermalStateCritical: level = ThermalLevel::Critical; break;
            default: break;
        }
        bool onAC = false;
        CFTypeRef info = IOPSCopyPowerSourcesInfo();
        if (info) {
            CFStringRef supply = IOPSGetProvidingPowerSourceType(info);
            if (supply) onAC = CFEqual(supply, CFSTR(kIOPSACPowerValue));
            CFRelease(info);
        }
        return {level, onAC};
    }
}
}
