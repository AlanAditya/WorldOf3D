#pragma once
// V1 (frozen): the original colour amplifier, which had no pulse check. Every frame with a face
// region "passes", so a photo or a screen is amplified as readily as a live face. Kept as the
// baseline: perfect detection of live faces, no rejection of anything else.
#include "PulseCommon.h"

class PulseV1 : public PulseDetector {
public:
    int version() const override { return 1; }
    const char* summary() const override { return "No pulse check (original amplifier)"; }
    void reset() override {}
    const PulseVerdict& update(const PulseInput&) override {
        verdict.state = PulseVerdict::Pulse;
        verdict.reason = "Not checked";
        verdict.needed = 0.0;
        return verdict;
    }
private:
    PulseVerdict verdict;
};
