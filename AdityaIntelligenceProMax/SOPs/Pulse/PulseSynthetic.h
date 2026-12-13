#pragma once
// A synthetic camera for benchmarking pulse detectors: a textured head (hair, brows, eyes, mouth,
// ears, neck, shoulders) in a lit room, rendered to packed BGRA like the webcam, with Vision-like
// face boxes (5 Hz, jittered) and landmarks (every frame, jittered).
//
// Scenes: a live person (optionally small/standing and swaying, optionally with auto exposure and
// white balance drifting), a printed photo (still or hand-held), and a photo on a flickering
// screen. The pulse uses the skin's blood-volume colour direction (de Haan & van Leest 2014).
#include "PulseV4.h"
#include <cstdint>
#include <random>

struct PulseScene {
    enum Kind { Live, Photo, HandheldPhoto, Screen };
    const char* name = "";
    Kind kind = Live;
    bool live() const { return kind == Live; }
    float face_width = 0.3f;     // Vision face box width / frame width
    float sway = 0.0f;           // head/photo sway amplitude, pixels
    float noise = 2.0f;          // per-pixel camera noise, 8-bit levels
    float pulse = 1.0f;          // pulse strength (1 = typical: green ~0.16% of skin level)
    bool camera_drift = false;   // auto exposure + white balance wander
    bool fringe = false;         // hair covers the forehead down to the brows (seen on a real clip)
    float turning = 0.0f;        // head turns under two-colour light (warm window left, cool lamp
                                 // right): the cheeks' colour changes in opposite phase, partly
                                 // in the pulse band, like the real clip's -0.3 cheek correlation
    float bpm = 72.0f;
    unsigned seed = 1;
};

class PulseSyntheticCamera {
public:
    const int width, height;
    PulseSyntheticCamera(const PulseScene& scene, int width = 640, int height = 480)
        : width(width), height(height), scene(scene), rng(scene.seed), gauss(0.0f, 1.0f) {
        table.resize(1 << 18);
        for (float& v : table) v = gauss(rng);
        phase_jitter = std::uniform_real_distribution<double>(0, 6.28)(rng);
    }

    // Renders time t (seconds) into `bgra` (width * height * 4 bytes).
    void render(double t, uint8_t* bgra) {
        Pose p = pose(t);
        double beat_phase = 2 * M_PI * (scene.bpm / 60.0) * t + 0.3 * std::sin(0.35 * t + phase_jitter);
        float beat = (float)(std::sin(beat_phase) + 0.3 * std::sin(2 * beat_phase + 0.5));
        const float pbv[3] = {0.0011f, 0.0016f, 0.0007f};   // B, G, R relative amplitude
        float exposure = 1.0f, wb[3] = {1, 1, 1};
        if (scene.camera_drift) {
            exposure = 1.0f + 0.04f * (float)std::sin(2 * M_PI * 0.23 * t) + 0.02f * (float)std::sin(2 * M_PI * 0.61 * t + 1);
            float tint = 0.012f * (float)std::sin(2 * M_PI * 0.17 * t + 2) + 0.006f * (float)std::sin(2 * M_PI * 0.83 * t);
            wb[0] = 1 + tint; wb[2] = 1 - tint;
        }
        float flicker = scene.kind == PulseScene::Screen ? (float)std::sin(2 * M_PI * 1.15 * t) : 0.0f;
        float yaw = scene.turning * (float)(0.7 * std::sin(2 * M_PI * 0.21 * t) + 0.3 * std::sin(2 * M_PI * 1.05 * t + 0.4));
        size_t offset = std::uniform_int_distribution<size_t>(0, table.size() - 1)(rng);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float c[3];
                bool skin = false, screen = false;
                shade(x, y, p, c, skin, screen);
                bool facing = scene.kind != PulseScene::Live && std::fabs(lx_of(x, p)) < 1.0f;
                float light = 0.85f + 0.3f * x / width;          // window on the right
                for (int k = 0; k < 3; ++k) {
                    float rel = 0.0f;
                    if (skin && scene.kind == PulseScene::Live) rel += scene.pulse * pbv[k] * beat;
                    if (screen) rel += 3.0f * pbv[k] * flicker;   // worst case: pulse-coloured flicker
                    // Turning toward the window warms the near cheek and cools the far one.
                    const float warm[3] = {-0.02f, 0.0f, 0.03f};
                    float side = (skin || facing) ? yaw * lx_of(x, p) * warm[k] : 0.0f;
                    float v = c[k] * light * exposure * wb[k] * (1 + rel + side)
                            + scene.noise * table[(offset + ((size_t)y * width + x) * 3 + k) & (table.size() - 1)];
                    bgra[((size_t)y * width + x) * 4 + k] = (uint8_t)std::clamp((int)std::lround(v), 0, 255);
                }
                bgra[((size_t)y * width + x) * 4 + 3] = 255;
            }
        }
    }

    // Vision-like face box (eyebrows to chin, inside the ears), normalized; updated at 5 Hz.
    void face_box(double t, float out[4]) {
        if (t - box_time >= 0.2 || box_time < 0) {
            Pose p = pose(t);
            std::normal_distribution<float> j(0.0f, 0.006f);
            box[0] = (p.cx - 0.9f * p.a) / width + j(rng);
            box[1] = (p.cy - 0.33f * p.b) / height + j(rng);
            box[2] = 1.8f * p.a / width * (1 + j(rng));
            box[3] = 1.28f * p.b / height * (1 + j(rng));
            box_time = t;
        }
        std::copy_n(box, 4, out);
    }

    // Vision-like landmarks, every frame, ~0.7 px jitter.
    PulseFaceLandmarks landmarks(double t) {
        Pose p = pose(t);
        std::normal_distribution<float> j(0.0f, 0.7f);
        PulseFaceLandmarks lm;
        lm.valid = true;
        face_box(t, lm.box);
        auto add = [&](std::vector<PulseFaceLandmarks::Point>& pts, float lx, float ly) {
            pts.push_back({(p.cx + lx * p.a + j(rng)) / width, (p.cy + ly * p.b + j(rng)) / height});
        };
        for (int s = -1; s <= 1; s += 2) {
            auto& brow = s < 0 ? lm.left_brow : lm.right_brow;
            auto& eye = s < 0 ? lm.left_eye : lm.right_eye;
            for (int k = 0; k < 5; ++k) add(brow, s * (0.15f + 0.45f * k / 4), -0.29f);
            for (int k = 0; k < 8; ++k) {
                double a = 2 * M_PI * k / 8;
                add(eye, s * 0.38f + 0.16f * (float)std::cos(a), -0.12f + 0.07f * (float)std::sin(a));
            }
        }
        for (int k = 0; k < 5; ++k) add(lm.nose, 0.0f, -0.1f + 0.08f * k);
        add(lm.nose, -0.18f, 0.22f);
        add(lm.nose, 0.18f, 0.22f);
        return lm;
    }

private:
    struct Pose { float cx, cy, a, b; };   // head centre and half width/height, pixels
    PulseScene scene;
    std::mt19937 rng;
    std::normal_distribution<float> gauss;
    std::vector<float> table;
    double phase_jitter = 0.0, box_time = -1.0;
    float box[4] = {0, 0, 0, 0};

    static float lx_of(int x, const Pose& p) { return (x - p.cx) / p.a; }

    Pose pose(double t) const {
        float a = scene.face_width * width / 1.8f;
        float sx = scene.sway * (float)(std::sin(2 * M_PI * 0.27 * t) + 0.3 * std::sin(2 * M_PI * 0.9 * t + 1));
        float sy = 0.4f * scene.sway * (float)std::sin(2 * M_PI * 0.19 * t + 2);
        return {width * 0.5f + sx, height * 0.42f + sy, a, a * 1.35f};
    }

    // Unlit colour of pixel (x, y); marks skin (pulsing) and screen (flickering) pixels.
    void shade(int x, int y, const Pose& p, float c[3], bool& skin, bool& screen) const {
        auto set = [&](float b, float g, float r) { c[0] = b; c[1] = g; c[2] = r; };
        float room = 18.0f * std::sin(x / 37.0f) * std::cos(y / 23.0f);
        set(95 + room, 105 + room, 112 + room);                       // textured wall
        bool photo = scene.kind != PulseScene::Live;
        if (photo) {
            // The print/screen: a rectangle around the face that moves with it.
            float hw = 2.6f * p.a, hh = 2.3f * p.b;
            if (std::fabs(x - p.cx) > hw || y < p.cy - hh || y > p.cy + hh) return;
            screen = scene.kind == PulseScene::Screen;
            set(200, 205, 210);
        }
        float lx = (x - p.cx) / p.a, ly = (y - p.cy) / p.b;
        if (ly > 0.9f && std::fabs(lx) < 0.45f && ly < 1.4f) { set(120, 140, 180); skin = true; return; }  // neck
        if (ly >= 1.4f && std::fabs(lx) < 2.2f) { set(140, 90, 60); return; }                              // shirt
        bool ear = std::fabs(ly + 0.05f) < 0.22f && std::fabs(std::fabs(lx) - 1.0f) < 0.12f;
        if (lx * lx + ly * ly > 1.0f && !ear) return;
        float hairline = scene.fringe ? -0.33f : -0.55f - 0.15f * lx * lx;
        if (ly < hairline || (std::fabs(lx) > 0.82f && ly < 0.1f && !ear)) { set(40, 50, 70); return; } // hair
        set(120 * (1 - 0.2f * lx * lx), 140 * (1 - 0.2f * lx * lx), 180 * (1 - 0.2f * lx * lx));
        skin = true;
        float ex = std::fabs(lx) - 0.38f, ey = ly + 0.12f;
        if ((ex / 0.16f) * (ex / 0.16f) + (ey / 0.07f) * (ey / 0.07f) < 1) { set(45, 45, 50); skin = false; }  // eyes
        if (std::fabs(ly + 0.29f) < 0.035f && std::fabs(lx) > 0.15f && std::fabs(lx) < 0.6f) { set(45, 55, 65); skin = false; } // brows
        if ((lx / 0.3f) * (lx / 0.3f) + ((ly - 0.45f) / 0.06f) * ((ly - 0.45f) / 0.06f) < 1) { set(80, 90, 160); skin = false; } // mouth
        if (std::fabs(lx) < 0.08f && ly > -0.05f && ly < 0.22f) for (int k = 0; k < 3; ++k) c[k] *= 0.93f;  // nose shading
    }
};
