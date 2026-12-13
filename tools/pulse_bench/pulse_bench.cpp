// Benchmarks every pulse detector version on synthetic scenes and on recorded clips.
//
//   clang++ -std=c++17 -O3 tools/pulse_bench/pulse_bench.cpp -o /tmp/pulse_bench    (from the repo root)
//   /tmp/pulse_bench                                  # synthetic scenes
//   /tmp/pulse_bench ~/Library/Application\ Support/WorldOf3D/PulseClips/*.pulseclip
//
// A cell is the share of time (after 8 s) a version said "Pulse". Live faces: higher is better.
// Photos and screens: lower is better. A digit after a live cell counts drops: times the version
// had the pulse and lost it (fewer is better). A new version must not lose on any of these.
#include "../../AdityaIntelligenceProMax/SOPs/Pulse/PulseSynthetic.h"
#include "../../AdityaIntelligenceProMax/SOPs/Pulse/PulseVersions.h"
#include <chrono>
#include <cstring>
#include <string>

struct Score { int pulse = 0, checked = 0, drops = 0; bool on = false; std::string last; };
static bool verbose = getenv("PULSE_BENCH_VERBOSE") != nullptr;

static void block_means(const uint8_t* bgra, int w, int h, std::vector<float>& out) {
    int rows = h / 8, cols = w / 8;
    out.assign((size_t)rows * cols * 3, 0.0f);
    for (int y = 0; y < rows * 8; ++y)
        for (int x = 0; x < cols * 8; ++x)
            for (int c = 0; c < 3; ++c) out[((size_t)(y / 8) * cols + x / 8) * 3 + c] += bgra[((size_t)y * w + x) * 4 + c] / 64.0f;
}

static void run(std::vector<std::unique_ptr<PulseDetector>>& detectors, std::vector<Score>& scores,
                const PulseInput& in, double since) {
    for (size_t v = 0; v < detectors.size(); ++v) {
        const PulseVerdict& verdict = detectors[v]->update(in);
        if (in.time >= since) {
            scores[v].checked++;
            bool on = verdict.state == PulseVerdict::Pulse;
            scores[v].pulse += on;
            scores[v].drops += scores[v].on && !on;   // lost the pulse it had
            scores[v].on = on;
            scores[v].last = std::string(verdict.reason) + " | " + verdict.evidence;
        }
    }
}

static std::vector<std::unique_ptr<PulseDetector>> all_versions() {
    std::vector<std::unique_ptr<PulseDetector>> d;
    for (int v = kPulseFirstVersion; v <= kPulseLatestVersion; ++v) d.push_back(make_pulse_detector(v));
    return d;
}

static void print_row(const char* name, bool live, const std::vector<Score>& scores) {
    printf("%-34s %-6s", name, live ? "live" : "spoof");
    for (auto& s : scores) printf("  %4.0f%%%s", s.checked ? 100.0 * s.pulse / s.checked : 0.0,
                                  live && s.drops ? (s.drops > 9 ? "+" : std::string(1, '0' + s.drops).c_str()) : " ");
    printf("\n");
    if (verbose)
        for (size_t v = 0; v < scores.size(); ++v) printf("      V%zu last: %s\n", v + kPulseFirstVersion, scores[v].last.c_str());
}

int main(int argc, char** argv) {
    printf("%-34s %-6s", "scene (share of time saying Pulse)", "kind");
    for (int v = kPulseFirstVersion; v <= kPulseLatestVersion; ++v) printf("  %5s%d", "V", v);
    printf("\n");
    std::vector<double> live_sum(kPulseLatestVersion, 0), spoof_sum(kPulseLatestVersion, 0), drop_sum(kPulseLatestVersion, 0);
    int live_n = 0, spoof_n = 0;
    auto add = [&](bool live, const std::vector<Score>& scores) {
        for (size_t v = 0; v < scores.size(); ++v) {
            (live ? live_sum : spoof_sum)[v] += scores[v].checked ? (double)scores[v].pulse / scores[v].checked : 0.0;
            if (live) drop_sum[v] += scores[v].drops;
        }
        (live ? live_n : spoof_n)++;
    };

    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            PulseClip clip;
            if (!clip.read(argv[i])) { printf("can't read %s\n", argv[i]); continue; }
            auto detectors = all_versions();
            std::vector<Score> scores(detectors.size());
            double since = clip.time.front() + 8.0;
            for (size_t f = 0; f < clip.frames(); ++f) run(detectors, scores, clip.frame(f), since);
            const char* name = strrchr(argv[i], '/') ? strrchr(argv[i], '/') + 1 : argv[i];
            print_row(name, clip.label == 1, scores);
            add(clip.label == 1, scores);
        }
    } else {
        std::vector<PulseScene> scenes;
        auto scene = [&](const char* name, PulseScene::Kind kind, float width, float sway, float noise,
                         float pulse, bool drift, bool fringe = false, float turning = 0.0f) {
            int seeds = getenv("PULSE_BENCH_SEEDS") ? atoi(getenv("PULSE_BENCH_SEEDS")) : 2;
            for (unsigned seed = 1; seed <= (unsigned)seeds; ++seed) {
                PulseScene s;
                s.name = name; s.kind = kind; s.face_width = width; s.sway = sway; s.noise = noise;
                s.pulse = pulse; s.camera_drift = drift; s.fringe = fringe; s.turning = turning; s.seed = seed * 101; s.bpm = 60.0f + 8.0f * ((seed * 5) % 7);
                scenes.push_back(s);
            }
        };
        scene("live, close, still", PulseScene::Live, 0.30f, 1.0f, 2.0f, 1.0f, false);
        scene("live, standing, swaying", PulseScene::Live, 0.13f, 6.0f, 3.0f, 1.0f, false);
        scene("live, standing, auto camera", PulseScene::Live, 0.13f, 6.0f, 3.0f, 1.0f, true);
        scene("live, standing, weak pulse", PulseScene::Live, 0.13f, 6.0f, 3.0f, 0.6f, true);
        scene("live, fringe over forehead", PulseScene::Live, 0.20f, 3.0f, 3.0f, 1.0f, false, true);
        scene("live, turning, two-colour light", PulseScene::Live, 0.20f, 3.0f, 3.0f, 1.0f, false, false, 1.0f);
        scene("live, fringe + turning", PulseScene::Live, 0.20f, 3.0f, 3.0f, 1.0f, true, true, 1.0f);
        // Faint pulse under head turns, fringe and camera drift: close to the first real clip, where
        // V5 found the pulse and then lost it.
        scene("live, faint pulse, turning", PulseScene::Live, 0.20f, 3.0f, 3.0f, 0.4f, true, true, 1.0f);
        scene("photo, still", PulseScene::Photo, 0.30f, 0.0f, 2.0f, 0.0f, false);
        scene("photo, turning, two-colour light", PulseScene::HandheldPhoto, 0.20f, 3.0f, 3.0f, 0.0f, false, false, 1.0f);
        scene("photo, hand-held", PulseScene::HandheldPhoto, 0.20f, 6.0f, 3.0f, 0.0f, true);
        scene("photo on flickering screen", PulseScene::Screen, 0.20f, 2.0f, 2.0f, 0.0f, false);
        for (auto& s : scenes) {
            auto start = std::chrono::steady_clock::now();
            PulseSyntheticCamera camera(s);
            std::vector<uint8_t> image((size_t)camera.width * camera.height * 4);
            std::vector<float> blocks;
            auto detectors = all_versions();
            std::vector<Score> scores(detectors.size());
            std::mt19937 jitter(s.seed);
            std::normal_distribution<double> dt(1.0 / 30.0, 0.002);
            for (double t = 0.0; t < 40.0; t += dt(jitter)) {
                camera.render(t, image.data());
                block_means(image.data(), camera.width, camera.height, blocks);
                PulseInput in;
                in.time = t;
                in.rows = camera.height / 8; in.cols = camera.width / 8;
                in.blocks = blocks.data();
                camera.face_box(t, in.face);
                float rects[kPulseRois][4];
                pulse_rois_v4(camera.landmarks(t), camera.width, camera.height, rects);
                pulse_roi_means(image.data(), camera.width, camera.height, (size_t)camera.width * 4, rects, in.roi);
                run(detectors, scores, in, 8.0);
            }
            std::string name = std::string(s.name) + " (" + std::to_string((int)s.bpm) + ")";
            print_row(name.c_str(), s.live(), scores);
            add(s.live(), scores);
            (void)start;
        }
    }
    printf("%-34s %-6s", "average: live faces detected", "");
    for (double v : live_sum) printf("  %5.0f%%", live_n ? 100 * v / live_n : 0.0);
    printf("\n%-34s %-6s", "average: photos/screens accepted", "");
    for (double v : spoof_sum) printf("  %5.0f%%", spoof_n ? 100 * v / spoof_n : 0.0);
    printf("\n%-34s %-6s", "total drops on live faces", "");
    for (double v : drop_sum) printf("  %6.0f", v);
    printf("\n");
}
