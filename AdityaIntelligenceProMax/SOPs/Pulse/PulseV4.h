#pragma once
// V4: landmark ROIs + POS + PPGSecure-style liveness.
//   * ROIs (per frame, from Vision landmarks): forehead and both cheeks, the regions with the
//     strongest rPPG in ROI studies (Kwon et al. 2015; Po et al. ICASSP 2015). They follow the
//     face, so swaying doesn't drag eyes/brows/hair through them the way it does a fixed grid.
//   * Two background patches left and right of the head at cheek height (PPGSecure, Nowara et al.
//     FG 2017): illumination/flicker/white-balance changes show there too, a pulse doesn't.
//   * Pulse signal: POS (Wang, den Brinker, Stuijk, de Haan, TBME 2017) on the pixel-weighted
//     mean colour of the three face ROIs, 1.6 s windows, overlap-add, resampled to 30 Hz.
//   * Evidence, over the last 12 s (needs 6 s):
//       SNR (de Haan & Jeanne 2013) on a Welch spectrum: power within 0.15 Hz of the peak and
//         0.25 Hz of its harmonic vs the rest of 0.5-4 Hz, in dB;
//       agreement: mean pairwise correlation of the three ROI pulses (local rPPG correlation,
//         Liu et al. ECCV 2016): a pulse is shared by forehead and cheeks, sensor noise isn't;
//       background: regression slope of the background patches on the face pulse (~1: global).
//   * Decision: score = SNR/3 dB + agreement/0.15 (each ~ one noise-only spread) >= 1 and
//     background < 0.4. Pulse turns on after 2 passing checks in a row (1 s) and off after 3
//     failing ones, with looser thresholds once on.
// Known failure (first real clip, 0% detected; fixed in V5): the forehead ROI landed on a fringe
// and was half the face signal, and turning under side light moves the cheeks in opposite phase,
// so broadband agreement went negative on a live face.
// Frozen once released: copy to PulseV5.h to change it.
#include "PulseCommon.h"
#include <array>
#include <deque>

// Vision face landmarks in normalized, top-left-origin image coordinates.
struct PulseFaceLandmarks {
    using Point = std::array<float, 2>;
    bool valid = false;
    float box[4] = {0, 0, 0, 0};
    std::vector<Point> left_brow, right_brow, left_eye, right_eye, nose;
};

// Sub-pixel rects {x0, y0, x1, y1} in pixels for each PulseRoi; x1 <= x0 = not available.
// Not smoothed over time on purpose: smoothing lags a swaying head, and the ROIs then slide
// across the face (measured worse on tools/pulse_bench). Sub-pixel edges absorb the jitter.
inline void pulse_rois_v4(const PulseFaceLandmarks& lm, int width, int height, float rects[kPulseRois][4]) {
    for (int r = 0; r < kPulseRois; ++r) rects[r][0] = rects[r][1] = rects[r][2] = rects[r][3] = 0;
    if (!lm.valid || lm.left_brow.empty() || lm.right_brow.empty() || lm.left_eye.empty()
        || lm.right_eye.empty() || lm.nose.empty()) return;
    auto centre = [&](const std::vector<PulseFaceLandmarks::Point>& pts) {
        float x = 0, y = 0;
        for (auto& p : pts) { x += p[0] * width; y += p[1] * height; }
        return std::array<float, 2>{x / pts.size(), y / pts.size()};
    };
    auto lowest = [&](const std::vector<PulseFaceLandmarks::Point>& pts) {
        float y = 0;
        for (auto& p : pts) y = std::max(y, p[1] * height);
        return y;
    };
    auto el = centre(lm.left_eye), er = centre(lm.right_eye);
    auto bl = centre(lm.left_brow), br = centre(lm.right_brow);
    if (el[0] > er[0]) { std::swap(el, er); std::swap(bl, br); }
    float d = std::hypot(er[0] - el[0], er[1] - el[1]);      // inter-ocular distance, pixels
    if (d < 8.0f) return;
    float brow_top = height;
    for (auto& p : lm.left_brow) brow_top = std::min(brow_top, p[1] * height);
    for (auto& p : lm.right_brow) brow_top = std::min(brow_top, p[1] * height);
    float eye_bottom = std::max(lowest(lm.left_eye), lowest(lm.right_eye));
    float nose_bottom = lowest(lm.nose);
    float mid = (el[0] + er[0]) * 0.5f;
    auto set = [&](int r, float x0, float y0, float x1, float y1) {
        x0 = std::clamp(x0, 0.0f, (float)width); x1 = std::clamp(x1, 0.0f, (float)width);
        y0 = std::clamp(y0, 0.0f, (float)height); y1 = std::clamp(y1, 0.0f, (float)height);
        if ((x1 - x0) * (y1 - y0) < 24.0f) return;
        rects[r][0] = x0; rects[r][1] = y0; rects[r][2] = x1; rects[r][3] = y1;
    };
    set(RoiForehead, bl[0] - 0.1f * d, brow_top - 0.7f * d, br[0] + 0.1f * d, brow_top - 0.1f * d);
    float cheek_top = eye_bottom + 0.1f * d, cheek_bottom = std::max(nose_bottom + 0.05f * d, cheek_top + 0.3f * d);
    set(RoiLeftCheek, mid - 0.85f * d, cheek_top, mid - 0.25f * d, cheek_bottom);
    set(RoiRightCheek, mid + 0.25f * d, cheek_top, mid + 0.85f * d, cheek_bottom);
    // Beside the head: Vision's box sits inside the ears, so start well outside it.
    float bx0 = lm.box[0] * width, bx1 = (lm.box[0] + lm.box[2]) * width, bw = bx1 - bx0;
    set(RoiBackgroundLeft, bx0 - 0.75f * bw, brow_top, bx0 - 0.4f * bw, cheek_bottom);
    set(RoiBackgroundRight, bx1 + 0.4f * bw, brow_top, bx1 + 0.75f * bw, cheek_bottom);
}

// Area-weighted mean B, G, R and pixel area of each sub-pixel rect in a packed BGRA image.
inline void pulse_roi_means(const uint8_t* bgra, int width, int height, size_t row_bytes,
                            const float rects[kPulseRois][4], float out[kPulseRois][4]) {
    for (int r = 0; r < kPulseRois; ++r) {
        double sum[3] = {0, 0, 0}, area = 0;
        float x0 = rects[r][0], y0 = rects[r][1], x1 = rects[r][2], y1 = rects[r][3];
        if (x1 > x0 && y1 > y0) {
            int xa = std::max(0, (int)std::floor(x0)), xb = std::min(width, (int)std::ceil(x1));
            int ya = std::max(0, (int)std::floor(y0)), yb = std::min(height, (int)std::ceil(y1));
            for (int y = ya; y < yb; ++y) {
                double wy = std::min<double>(y + 1, y1) - std::max<double>(y, y0);
                const uint8_t* row = bgra + (size_t)y * row_bytes;
                for (int x = xa; x < xb; ++x) {
                    double w = wy * (std::min<double>(x + 1, x1) - std::max<double>(x, x0));
                    sum[0] += w * row[x * 4]; sum[1] += w * row[x * 4 + 1]; sum[2] += w * row[x * 4 + 2];
                    area += w;
                }
            }
        }
        for (int c = 0; c < 3; ++c) out[r][c] = area > 0 ? (float)(sum[c] / area) : 0.0f;
        out[r][3] = (float)area;
    }
}

class PulseV4 : public PulseDetector {
public:
    static constexpr double window = 12.0, minimum = 6.0, rate = 30.0, pos_seconds = 1.6, segment = 6.0;
    static constexpr double band_low = 0.7, band_high = 3.0;       // 42-180 BPM
    // score = SNR / 3 dB + agreement / 0.15: each term is ~1 spread of its value on noise alone,
    // so neither a lucky spectrum nor a lucky correlation passes by itself.
    static constexpr float snr_scale = 3.0f, agreement_scale = 0.15f, score_on = 1.0f, score_off = 0.3f;
    static constexpr float background_on = 0.4f, background_off = 0.55f;

    PulseV4() { reset(); }
    int version() const override { return 4; }
    const char* summary() const override { return "Landmark ROIs, POS, PPGSecure background"; }

    void reset() override {
        history.clear();
        live = false;
        passes = fails = 0;
        verdict = PulseVerdict();
        verdict.needed = minimum;
        started = false;
    }

    const PulseVerdict& update(const PulseInput& in) override {
        int faces = 0;
        for (int r = RoiForehead; r <= RoiRightCheek; ++r) faces += in.roi[r][3] > 0.0f;
        if (started && in.time - last_time > 0.5) reset();
        last_time = in.time;
        if (faces < 2) {
            // Brief landmark dropouts are skipped; a lost face restarts the measurement.
            if (!started || in.time - last_face_time > 0.5) {
                reset();
                verdict.state = PulseVerdict::NoFace;
                verdict.reason = "No face";
            }
            return verdict;
        }
        if (!started) { started = true; last_check = in.time; }
        last_face_time = in.time;
        Sample s;
        s.time = in.time;
        for (int r = 0; r < kPulseRois; ++r) {
            bool have = in.roi[r][3] > 0.0f;
            // A missing ROI repeats its last value so the series stays continuous.
            if (!have && !history.empty()) std::copy_n(history.back().roi[r], 4, s.roi[r]);
            else std::copy_n(in.roi[r], 4, s.roi[r]);
        }
        history.push_back(s);
        while (history.size() > 2 && in.time - history.front().time > window) history.pop_front();
        if (in.time - last_check >= 0.5) {
            evaluate();
            last_check = in.time;
        }
        return verdict;
    }

private:
    struct Sample {
        double time;
        float roi[kPulseRois][4];
    };
    using Rgb = std::array<double, 3>;
    std::deque<Sample> history;
    PulseVerdict verdict;
    bool live = false, started = false;
    int passes = 0, fails = 0;
    double last_time = 0.0, last_check = 0.0, last_face_time = 0.0;

    // ROI r resampled to `rate` Hz; false if it was never measured in the window.
    bool resample(int r, size_t n, std::vector<Rgb>& out) const {
        out.assign(n, Rgb{0, 0, 0});
        for (auto& s : history) if (s.roi[r][3] <= 0.0f) return false;
        double t0 = history.front().time;
        size_t j = 0;
        for (size_t k = 0; k < n; ++k) {
            double t = t0 + k / rate;
            while (j + 2 < history.size() && history[j + 1].time < t) ++j;
            const Sample& a = history[j];
            const Sample& b = history[std::min(j + 1, history.size() - 1)];
            double span = b.time - a.time, w = span > 0 ? std::clamp((t - a.time) / span, 0.0, 1.0) : 0.0;
            for (int c = 0; c < 3; ++c) out[k][c] = a.roi[r][c] * (1 - w) + b.roi[r][c] * w;
        }
        return true;
    }

    // POS with overlap-add. `alpha` is filled per window start when `fit` is true, else reused,
    // so other regions are projected exactly like the face.
    static std::vector<double> pos(const std::vector<Rgb>& rgb, size_t l, std::vector<double>& alpha, bool fit) {
        size_t n = rgb.size();
        std::vector<double> h(n, 0.0);
        if (fit) alpha.assign(n >= l ? n - l + 1 : 0, 0.0);
        std::vector<double> s1(l), s2(l);
        for (size_t start = 0; start + l <= n; ++start) {
            Rgb mean{0, 0, 0};
            for (size_t k = 0; k < l; ++k) for (int c = 0; c < 3; ++c) mean[c] += rgb[start + k][c] / l;
            if (mean[0] <= 0 || mean[1] <= 0 || mean[2] <= 0) continue;
            for (size_t k = 0; k < l; ++k) {
                double b = rgb[start + k][0] / mean[0], g = rgb[start + k][1] / mean[1], r = rgb[start + k][2] / mean[2];
                s1[k] = g - b;
                s2[k] = g + b - 2.0 * r;
            }
            if (fit) {
                double sd2 = std::sqrt(variance(s2));
                alpha[start] = sd2 > 0 ? std::sqrt(variance(s1)) / sd2 : 0.0;
            }
            double a = alpha[start], m = 0.0;
            for (size_t k = 0; k < l; ++k) m += (s1[k] + a * s2[k]) / l;
            for (size_t k = 0; k < l; ++k) h[start + k] += s1[k] + a * s2[k] - m;
        }
        return h;
    }

    // Zero-phase 2nd-order high-pass then low-pass (RBJ biquads, forward and backward).
    static std::vector<double> bandpass(std::vector<double> x) {
        auto biquad = [&](bool high, double f) {
            double w = 2.0 * M_PI * f / rate, c = std::cos(w), q = std::sin(w) / (2.0 * M_SQRT1_2);
            double b0 = high ? (1 + c) / 2 : (1 - c) / 2, b1 = high ? -(1 + c) : 1 - c, b2 = b0;
            double a0 = 1 + q, a1 = -2 * c, a2 = 1 - q;
            for (int pass = 0; pass < 2; ++pass) {
                double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
                if (!x.empty()) { x1 = x2 = x[0]; y1 = y2 = high ? 0.0 : x[0]; }
                for (double& v : x) {
                    double y = (b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
                    x2 = x1; x1 = v; y2 = y1; y1 = y;
                    v = y;
                }
                std::reverse(x.begin(), x.end());
            }
        };
        biquad(true, band_low);
        biquad(false, band_high);
        return x;
    }

    void evaluate() {
        double measured = history.size() > 1 ? history.back().time - history.front().time : 0.0;
        verdict = PulseVerdict();
        verdict.needed = minimum;
        verdict.measured = measured;
        if (measured < minimum) { live = false; passes = fails = 0; return; }

        size_t n = (size_t)(measured * rate) + 1, l = (size_t)std::lround(pos_seconds * rate);
        std::vector<Rgb> region[kPulseRois];
        bool have[kPulseRois];
        double weight[kPulseRois] = {0};
        for (int r = 0; r < kPulseRois; ++r) {
            have[r] = resample(r, n, region[r]);
            if (have[r]) for (auto& s : history) weight[r] += s.roi[r][3] / history.size();
        }
        std::vector<Rgb> face(n, Rgb{0, 0, 0});
        double total = 0.0;
        for (int r = RoiForehead; r <= RoiRightCheek; ++r) if (have[r]) total += weight[r];
        if (total <= 0.0) return;
        for (int r = RoiForehead; r <= RoiRightCheek; ++r) {
            if (!have[r]) continue;
            for (size_t k = 0; k < n; ++k) for (int c = 0; c < 3; ++c) face[k][c] += region[r][k][c] * weight[r] / total;
        }
        std::vector<double> alpha;
        std::vector<double> pulse = bandpass(pos(face, l, alpha, true));

        // SNR on a Welch spectrum (6 s Hann segments, 2 s apart), 1 BPM steps: averaging
        // segments steadies the noise floor, so noise rarely fakes a peak.
        std::vector<double> freq, power;
        size_t m = std::min(n, (size_t)(segment * rate)), hop = (size_t)(2.0 * rate);
        for (double f = 0.5; f <= 4.0 + 1e-9; f += 1.0 / 60.0) {
            double sum = 0;
            int segments = 0;
            for (size_t start = 0; start + m <= n; start += hop, ++segments) {
                double re = 0, im = 0;
                for (size_t k = 0; k < m; ++k) {
                    double hann = 0.5 - 0.5 * std::cos(2.0 * M_PI * k / (m - 1)), ph = 2.0 * M_PI * f * k / rate;
                    re += pulse[start + k] * hann * std::cos(ph);
                    im -= pulse[start + k] * hann * std::sin(ph);
                }
                sum += re * re + im * im;
            }
            freq.push_back(f);
            power.push_back(segments ? sum / segments : 0.0);
        }
        double f0 = band_low, best = -1;
        for (size_t k = 0; k < freq.size(); ++k)
            if (freq[k] >= band_low && freq[k] <= band_high && power[k] > best) { best = power[k]; f0 = freq[k]; }
        double signal = 0, noise = 0;
        for (size_t k = 0; k < freq.size(); ++k) {
            bool near = std::fabs(freq[k] - f0) <= 0.15 || std::fabs(freq[k] - 2 * f0) <= 0.25;
            (near ? signal : noise) += power[k];
        }
        float snr = noise > 0 && signal > 0 ? (float)(10.0 * std::log10(signal / noise)) : -30.0f;

        std::vector<std::vector<double>> local;
        for (int r = RoiForehead; r <= RoiRightCheek; ++r)
            if (have[r]) local.push_back(bandpass(pos(region[r], l, alpha, false)));
        float agreement = 0.0f;
        int pairs = 0;
        for (size_t i = 0; i < local.size(); ++i)
            for (size_t j = i + 1; j < local.size(); ++j) { agreement += (float)correlation(local[i], local[j]); ++pairs; }
        if (pairs) agreement /= pairs;

        float background = 0.0f;
        std::vector<double> around(n, 0.0);
        int sides = 0;
        for (int r = RoiBackgroundLeft; r <= RoiBackgroundRight; ++r) {
            if (!have[r]) continue;
            std::vector<double> b = bandpass(pos(region[r], l, alpha, false));
            for (size_t k = 0; k < n; ++k) around[k] += b[k];
            ++sides;
        }
        double pulse_variance = variance(pulse);
        if (sides && pulse_variance > 0) {
            for (double& v : around) v /= sides;
            background = (float)std::fabs(covariance(pulse, around) / pulse_variance);
        }

        float score = snr / snr_scale + agreement / agreement_scale;
        bool global = background >= (live ? background_off : background_on);
        bool weak = score < (live ? score_off : score_on);
        bool candidate = !global && !weak;
        if (candidate) { ++passes; fails = 0; } else { ++fails; passes = 0; }
        if (!live && passes >= 2) live = true;
        if (live && fails >= 3) live = false;

        verdict.bpm = (float)(f0 * 60.0);
        verdict.state = live ? PulseVerdict::Pulse : PulseVerdict::NoPulse;
        verdict.reason = candidate ? (live ? "Pulse" : "Confirming")
                       : global ? "Same change beside the head (flicker or camera)"
                       : agreement < agreement_scale ? "Forehead and cheeks disagree (noise or photo)"
                       : "Signal too weak";
        snprintf(verdict.evidence, sizeof(verdict.evidence), "score %.1f (SNR %.1f dB, agreement %.2f) · background %.2f",
                 score, snr, agreement, background);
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
    static double correlation(const std::vector<double>& x, const std::vector<double>& y) {
        double d = std::sqrt(variance(x) * variance(y));
        return d > 0 ? covariance(x, y) / d : 0.0;
    }
};
