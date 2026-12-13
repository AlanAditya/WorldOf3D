#pragma once
// V2 (frozen): first pulse check, on the amplifier's 8x8 block grid.
//   * the amplifier's band-pass (difference of two exponential low-passes) per block;
//   * POS chroma (Wang et al. 2017) with one alpha over the whole 8 s window;
//   * coherent:  face-average variance x blocks / mean block variance (independent noise ~1);
//   * rhythmic:  power at the peak and its harmonic / rest of the amplifier's band;
//   * local:     regression slope of a ring just above/beside Vision's face box on the face.
// Known failure (fixed in V3): the ring covers forehead and ear skin, which carries the same
// pulse, so live faces were rejected as "same change around the face". Any face-box move also
// restarted the 5 s measurement.
//
// PulseBlockPOS is the shared core of V2 and V3. Frozen with them: don't edit it, copy it.
#include "PulseCommon.h"
#include <deque>

class PulseBlockPOS : public PulseDetector {
public:
    struct Settings {
        bool side_bands;                      // false: V2 ring; true: V3 bands well beside the head
        bool restart_on_face_move;
        float coherence_on, coherence_off, rhythm_on, rhythm_off, background_on, background_off;
    };
    static constexpr double window = 8.0, minimum = 5.0;
    static constexpr size_t min_blocks = 12;

    explicit PulseBlockPOS(Settings settings) : settings(settings) {}

    void reset() override {
        history.clear();
        live = false;
        started = false;
        verdict = PulseVerdict();
        verdict.needed = minimum;
    }

    const PulseVerdict& update(const PulseInput& in) override {
        bool face_present = in.face[2] > 0.0f && in.face[3] > 0.0f;
        bool moved = face_present && had_face
            && (std::fabs(in.face[0] + in.face[2] * 0.5f - last_face[0] - last_face[2] * 0.5f) > 0.04f
                || std::fabs(in.face[1] + in.face[3] * 0.5f - last_face[1] - last_face[3] * 0.5f) > 0.04f
                || std::fabs(in.face[2] - last_face[2]) > 0.06f);
        double elapsed = started ? in.time - last_time : 0.0;
        bool restart = !started || elapsed > 0.25 || in.rows != rows || in.cols != cols
                    || in.low_hz != last_low || in.high_hz != last_high
                    || face_present != had_face || (moved && settings.restart_on_face_move);
        // The amplifier compares consecutive Vision boxes; the box only changes at 5 Hz.
        if (face_present != had_face || moved || !started) std::copy_n(in.face, 4, last_face);
        had_face = face_present;
        if (restart) {
            reset();
            rows = in.rows; cols = in.cols;
            fast.assign(in.blocks, in.blocks + rows * cols * 3);
            slow = fast;
            band.assign(rows * cols * 3, 0.0f);
            started = true;
            last_check = in.time;
        } else {
            double dt = std::clamp(elapsed, 1.0 / 240.0, 0.25);
            float a_fast = 1.0f - std::exp((float)(-2.0 * M_PI * in.high_hz * dt));
            float a_slow = 1.0f - std::exp((float)(-2.0 * M_PI * in.low_hz * dt));
            for (size_t k = 0; k < fast.size(); ++k) {
                fast[k] += a_fast * (in.blocks[k] - fast[k]);
                slow[k] += a_slow * (in.blocks[k] - slow[k]);
                band[k] = fast[k] - slow[k];
            }
        }
        last_time = in.time; last_low = in.low_hz; last_high = in.high_hz;
        push(band.data(), slow.data(), in.time);
        if (in.time - last_check >= 0.5) {
            masks(in.face[0], in.face[1], in.face[2], in.face[3]);
            evaluate(in.low_hz, in.high_hz);
            last_check = in.time;
        }
        return verdict;
    }

protected:
    Settings settings;

private:
    struct Frame {
        double time;
        std::vector<float> chroma;  // [rows * cols, 2]: G-B and G+B-2R, normalized by block mean
    };
    size_t rows = 0, cols = 0;
    std::vector<float> fast, slow, band;
    std::deque<Frame> history;
    std::vector<uint8_t> face_cells, ring_cells;
    PulseVerdict verdict;
    bool live = false, started = false, had_face = false;
    double last_time = 0.0, last_check = 0.0;
    float last_low = 0.0f, last_high = 0.0f, last_face[4] = {0, 0, 0, 0};

    void push(const float* band, const float* mean, double time) {
        Frame frame{time, std::vector<float>(rows * cols * 2)};
        for (size_t i = 0; i < rows * cols; ++i) {
            float n[3];
            for (int c = 0; c < 3; ++c) n[c] = mean[i * 3 + c] > 1.0f ? band[i * 3 + c] / mean[i * 3 + c] : 0.0f;
            frame.chroma[i * 2] = n[1] - n[0];
            frame.chroma[i * 2 + 1] = n[1] + n[0] - 2.0f * n[2];
        }
        history.push_back(std::move(frame));
        while (history.size() > 2 && time - history.front().time > window) history.pop_front();
    }

    void masks(float x, float y, float w, float h) {
        face_cells.assign(rows * cols, 0);
        ring_cells.assign(rows * cols, 0);
        if (w <= 0.0f || h <= 0.0f) return;
        for (size_t row = 0; row < rows; ++row) {
            for (size_t col = 0; col < cols; ++col) {
                float u = (col + 0.5f) / cols, v = (row + 0.5f) / rows;
                float nx = (u - x - w * 0.5f) / (w * 0.46f), ny = (v - y - h * 0.5f) / (h * 0.48f);
                bool around;
                if (settings.side_bands) {
                    bool beside = (u >= x - 1.0f * w && u <= x - 0.4f * w) || (u >= x + 1.4f * w && u <= x + 2.0f * w);
                    around = beside && v >= y && v <= y + 0.8f * h;
                } else {
                    bool inner = u >= x - 0.1f * w && u <= x + 1.1f * w && v >= y - 0.1f * h;
                    bool outer = u >= x - 0.6f * w && u <= x + 1.6f * w && v >= y - 0.4f * h && v <= y + h;
                    around = outer && !inner;
                }
                face_cells[row * cols + col] = nx * nx + ny * ny <= 0.875f;
                ring_cells[row * cols + col] = around;
            }
        }
    }

    void evaluate(float low_hz, float high_hz) {
        std::vector<size_t> skin = cells(face_cells), ring = cells(ring_cells);
        size_t T = history.size();
        verdict = PulseVerdict();
        verdict.needed = minimum;
        verdict.measured = T > 1 ? history.back().time - history.front().time : 0.0;
        if (skin.size() < min_blocks) {
            live = false;
            verdict.state = PulseVerdict::NoFace;
            verdict.reason = "No face";
            return;
        }
        if (verdict.measured < minimum) { live = false; return; }

        std::vector<double> s1(T, 0.0), s2(T, 0.0);
        for (size_t t = 0; t < T; ++t) {
            const float* c = history[t].chroma.data();
            for (size_t i : skin) { s1[t] += c[i * 2]; s2[t] += c[i * 2 + 1]; }
        }
        double sd2 = std::sqrt(variance(s2));
        double alpha = sd2 > 0.0 ? std::sqrt(variance(s1)) / sd2 : 0.0;

        std::vector<double> mean_face(T, 0.0), block(T);
        double block_variance = 0.0;
        for (size_t i : skin) {
            for (size_t t = 0; t < T; ++t) {
                const float* c = history[t].chroma.data();
                block[t] = c[i * 2] + alpha * c[i * 2 + 1];
                mean_face[t] += block[t];
            }
            block_variance += variance(block);
        }
        for (double& v : mean_face) v /= skin.size();
        block_variance /= skin.size();
        double face_variance = variance(mean_face);
        float coherence = block_variance > 0.0 ? (float)(face_variance * skin.size() / block_variance) : 0.0f;

        float background = 0.0f;
        if (ring.size() >= min_blocks && face_variance > 0.0) {
            std::vector<double> mean_ring(T, 0.0);
            for (size_t t = 0; t < T; ++t) {
                const float* c = history[t].chroma.data();
                for (size_t i : ring) mean_ring[t] += c[i * 2] + alpha * c[i * 2 + 1];
                mean_ring[t] /= ring.size();
            }
            background = (float)std::fabs(covariance(mean_face, mean_ring) / face_variance);
        }

        double centre = average(mean_face);
        std::vector<double> frequency, power;
        for (double f = low_hz; f <= high_hz + 1e-9; f += 0.02) {
            double re = 0.0, im = 0.0;
            for (size_t t = 0; t < T; ++t) {
                double phase = 2.0 * M_PI * f * (history[t].time - history[0].time);
                re += (mean_face[t] - centre) * std::cos(phase);
                im -= (mean_face[t] - centre) * std::sin(phase);
            }
            frequency.push_back(f);
            power.push_back(re * re + im * im);
        }
        size_t peak = std::max_element(power.begin(), power.end()) - power.begin();
        double f0 = frequency.empty() ? 0.0 : frequency[peak], signal = 0.0, rest = 0.0;
        for (size_t k = 0; k < frequency.size(); ++k) {
            bool near = std::fabs(frequency[k] - f0) <= 0.15 || std::fabs(frequency[k] - 2.0 * f0) <= 0.15;
            (near ? signal : rest) += power[k];
        }
        float rhythm = rest > 0.0 ? (float)(signal / rest) : (signal > 0.0 ? 100.0f : 0.0f);
        verdict.bpm = (float)(f0 * 60.0);

        bool global = background >= (live ? settings.background_off : settings.background_on);
        bool scattered = coherence < (live ? settings.coherence_off : settings.coherence_on);
        bool irregular = rhythm < (live ? settings.rhythm_off : settings.rhythm_on);
        live = !global && !scattered && !irregular;
        verdict.state = live ? PulseVerdict::Pulse : PulseVerdict::NoPulse;
        verdict.reason = global ? "Same change around the face (flicker or camera)"
                       : scattered ? "Face blocks change independently (noise or photo)"
                       : irregular ? "No steady rhythm"
                       : "Pulse";
        snprintf(verdict.evidence, sizeof(verdict.evidence), "rhythm %.1f · coherence %.1f · background %.2f",
                 rhythm, coherence, background);
    }

    std::vector<size_t> cells(const std::vector<uint8_t>& mask) const {
        std::vector<size_t> out;
        for (size_t i = 0; i < mask.size(); ++i) if (mask[i]) out.push_back(i);
        return out;
    }
    static double average(const std::vector<double>& x) {
        double sum = 0.0;
        for (double v : x) sum += v;
        return x.empty() ? 0.0 : sum / x.size();
    }
    static double covariance(const std::vector<double>& x, const std::vector<double>& y) {
        double mx = average(x), my = average(y), sum = 0.0;
        for (size_t i = 0; i < x.size(); ++i) sum += (x[i] - mx) * (y[i] - my);
        return x.empty() ? 0.0 : sum / x.size();
    }
    static double variance(const std::vector<double>& x) { return covariance(x, x); }
};

class PulseV2 : public PulseBlockPOS {
public:
    PulseV2() : PulseBlockPOS({false, true, 4.0f, 3.0f, 1.5f, 1.0f, 0.35f, 0.5f}) { reset(); }
    int version() const override { return 2; }
    const char* summary() const override { return "Block grid POS, ring around the face box"; }
};
