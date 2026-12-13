#pragma once
// V3 (frozen): V2 with the background reference moved to bands well beside the head (no forehead
// or ear skin), looser thresholds, and a face-box move no longer restarting the measurement.
// Reported failure: misses live faces of people standing in front of the camera. Suspected cause
// (unconfirmed on recordings): it still analyses the fixed 8x8 grid, so swaying moves eyes,
// brows and hair edges through the face blocks, and a small face gives few blocks.
#include "PulseV2.h"

class PulseV3 : public PulseBlockPOS {
public:
    PulseV3() : PulseBlockPOS({true, false, 3.0f, 2.0f, 1.0f, 0.7f, 0.35f, 0.5f}) { reset(); }
    int version() const override { return 3; }
    const char* summary() const override { return "Block grid POS, background beside the head"; }
};
