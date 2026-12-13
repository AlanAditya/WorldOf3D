#pragma once
// Every pulse detector version, oldest first. New versions are added here; old ones stay.
#include "PulseV1.h"
#include "PulseV2.h"
#include "PulseV3.h"
#include "PulseV4.h"
#include "PulseV5.h"
#include "PulseV6.h"
#include <memory>

constexpr int kPulseFirstVersion = 1, kPulseLatestVersion = 6;

inline std::unique_ptr<PulseDetector> make_pulse_detector(int version) {
    switch (version) {
        case 1: return std::make_unique<PulseV1>();
        case 2: return std::make_unique<PulseV2>();
        case 3: return std::make_unique<PulseV3>();
        case 4: return std::make_unique<PulseV4>();
        case 5: return std::make_unique<PulseV5>();
        default: return std::make_unique<PulseV6>();
    }
}
