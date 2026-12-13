#pragma once
// Shared types for the versioned pulse detectors (PulseV1.h ... PulseVN.h).
//
// Versioning rule: a released version is frozen. To change behaviour, copy the newest version to
// PulseV<N+1>.h, change the copy, register it in PulseVersions.h and run tools/pulse_bench on the
// synthetic scenes and the recorded clips, so a regression against any older version shows up.
// Plain C++ only (no matrix, no Apple frameworks): the same code runs in the app and in the bench.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// Landmark regions measured every frame (V4+). Normalized rect coordinates are top-left origin.
enum PulseRoi { RoiForehead, RoiLeftCheek, RoiRightCheek, RoiBackgroundLeft, RoiBackgroundRight, kPulseRois };

struct PulseInput {
    double time = 0.0;                   // capture timestamp, seconds
    float low_hz = 0.7f, high_hz = 2.5f; // the amplifier's band (V2/V3 analyse inside it)
    size_t rows = 0, cols = 0;
    const float* blocks = nullptr;       // [rows, cols, 3] BGR raw 8x8 block means of the preview
    float face[4] = {0, 0, 0, 0};        // Vision face box x, y, w, h (normalized, 5 Hz); w = 0: none
    float roi[kPulseRois][4] = {};       // mean B, G, R and pixel count; count 0 = not measured
};

struct PulseVerdict {
    enum State { NoFace, Measuring, Pulse, NoPulse };
    State state = Measuring;
    const char* reason = "Measuring";
    float bpm = 0.0f;
    double measured = 0.0, needed = 5.0; // seconds of history behind this verdict / required
    char evidence[128] = "";             // version-specific numbers for the panel
};

class PulseDetector {
public:
    virtual ~PulseDetector() = default;
    virtual int version() const = 0;
    virtual const char* summary() const = 0;
    virtual void reset() = 0;
    // One camera frame. Frames must arrive in capture order; the detector resets itself on gaps.
    virtual const PulseVerdict& update(const PulseInput& input) = 0;
};

// One recorded frame for tools/pulse_bench: everything any version reads from PulseInput.
// File: "PCLP" magic, uint32 format, uint32 rows, uint32 cols, uint32 label (1 = live face,
// 0 = photo/screen), then frames of: double time, float low, float high, float face[4],
// float roi[kPulseRois][4], float blocks[rows * cols * 3].
struct PulseClip {
    static constexpr uint32_t magic = 0x504C4350, format = 1;   // "PCLP"
    uint32_t rows = 0, cols = 0, label = 0;
    std::vector<double> time;
    std::vector<float> low, high, face, roi, blocks;
    size_t frames() const { return time.size(); }

    PulseInput frame(size_t i) const {
        PulseInput in;
        in.time = time[i]; in.low_hz = low[i]; in.high_hz = high[i];
        in.rows = rows; in.cols = cols;
        in.blocks = blocks.data() + i * rows * cols * 3;
        std::copy_n(face.data() + i * 4, 4, in.face);
        std::copy_n(roi.data() + i * kPulseRois * 4, kPulseRois * 4, &in.roi[0][0]);
        return in;
    }

    static bool write_header(FILE* f, uint32_t rows, uint32_t cols, uint32_t label) {
        uint32_t header[5] = {magic, format, rows, cols, label};
        return fwrite(header, sizeof(header), 1, f) == 1;
    }
    static bool write_frame(FILE* f, const PulseInput& in) {
        bool ok = fwrite(&in.time, sizeof(double), 1, f) == 1;
        ok = ok && fwrite(&in.low_hz, sizeof(float), 1, f) == 1 && fwrite(&in.high_hz, sizeof(float), 1, f) == 1;
        ok = ok && fwrite(in.face, sizeof(float), 4, f) == 4;
        ok = ok && fwrite(&in.roi[0][0], sizeof(float), kPulseRois * 4, f) == kPulseRois * 4;
        size_t n = in.rows * in.cols * 3;
        return ok && fwrite(in.blocks, sizeof(float), n, f) == n;
    }
    bool read(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) return false;
        uint32_t header[5];
        bool ok = fread(header, sizeof(header), 1, f) == 1 && header[0] == magic && header[1] == format;
        if (ok) {
            rows = header[2]; cols = header[3]; label = header[4];
            size_t n = (size_t)rows * cols * 3;
            std::vector<float> b(n);
            double t; float lh[2], fc[4], r[kPulseRois * 4];
            while (fread(&t, sizeof(double), 1, f) == 1 && fread(lh, sizeof(float), 2, f) == 2
                   && fread(fc, sizeof(float), 4, f) == 4 && fread(r, sizeof(float), kPulseRois * 4, f) == kPulseRois * 4
                   && fread(b.data(), sizeof(float), n, f) == n) {
                time.push_back(t); low.push_back(lh[0]); high.push_back(lh[1]);
                face.insert(face.end(), fc, fc + 4);
                roi.insert(roi.end(), r, r + kPulseRois * 4);
                blocks.insert(blocks.end(), b.begin(), b.end());
            }
        }
        fclose(f);
        return ok && !time.empty();
    }
};
