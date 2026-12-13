#pragma once
// V5: V4's landmark ROIs (same geometry, so V4 clips stay comparable) with two fixes found on
// the first real clip (a live face V4 rejected):
//   * Skin gate: the forehead ROI was on a fringe (BGR 55,64,79 vs cheeks 82,107,155) and made up
//     half the face signal. A face ROI is used only if its mean colour over the window is skin
//     like the cheeks (luma 0.7-1.4x, chromaticity within 0.035).
//   * In-phase evidence: turning under side light moves the cheeks' colour in opposite phase
//     (real cheek correlation -0.3), so V4's broadband correlation measured head motion. V5 uses
//     Welch cross-spectra: agreement = in-phase coherence Re(Sij)/sqrt(Sii Sjj) between skin ROIs
//     around the heart rate, picked from the summed per-ROI powers (no cross terms), so noise
//     can't pick its own best agreement.
//     Each ROI gets its own POS projection (its own alpha per 1.6 s window).
// Unchanged from V4: POS on the combined skin ROIs, de Haan SNR, PPGSecure background slope,
// hysteresis (2 passing checks on, 3 failing off).
// Reported failure (mlxpipe applet, fixed in V6): finds a pulse, then loses it quickly. Each check
// re-picks the heart rate over 42-180 BPM, so motion or noise peaks pull it off the pulse (real
// clip: 50 -> 75 BPM in 12 s, score sinking to 0.5), and three weak checks switch it off.
// Frozen once released: copy to PulseV6.h to change it.
#include "PulseV4.h"   // ROI geometry and means (frozen with V4)
#include <array>
#include <deque>

class PulseV5 : public PulseDetector {
public:
    static constexpr double window = 12.0, minimum = 6.0, rate = 30.0, pos_seconds = 1.6, segment = 4.0, hop_seconds = 0.5;
    static constexpr double band_low = 0.7, band_high = 3.0;       // 42-180 BPM
    // score = SNR / 6 dB + agreement / 0.25 (in-phase coherence at the heart rate). Agreement is
    // weighted over SNR and short segments (4 s, every 0.5 s) steady it: on the first real clip
    // that split live (score p5 0.6, median 1.5) from synthetic photos (p95 <= 1.0) best.
    static constexpr float snr_scale = 6.0f, agreement_scale = 0.25f, score_on = 1.0f, score_off = 0.4f;
    static constexpr double skin_luma_low = 0.7, skin_luma_high = 1.4, skin_chroma = 0.035;
    static constexpr float background_on = 0.4f, background_off = 0.55f;

    PulseV5() { reset(); }
    int version() const override { return 5; }
    const char* summary() const override { return "Skin-gated ROIs, in-phase cross-spectrum"; }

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

    // Window-mean colour of a resampled ROI.
    static Rgb mean_colour(const std::vector<Rgb>& x) {
        Rgb m{0, 0, 0};
        for (auto& p : x) for (int c = 0; c < 3; ++c) m[c] += p[c] / x.size();
        return m;
    }
    static bool skin_like(const Rgb& a, const Rgb& ref) {
        auto luma = [](const Rgb& p) { return 0.114 * p[0] + 0.587 * p[1] + 0.299 * p[2]; };
        double ya = luma(a), yr = luma(ref), sa = a[0] + a[1] + a[2], sr = ref[0] + ref[1] + ref[2];
        if (yr <= 0 || sa <= 0 || sr <= 0) return false;
        double ratio = ya / yr;
        return ratio >= skin_luma_low && ratio <= skin_luma_high
            && std::fabs(a[2] / sa - ref[2] / sr) <= skin_chroma && std::fabs(a[1] / sa - ref[1] / sr) <= skin_chroma;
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
        // Skin gate against the cheeks' pixel-weighted colour.
        Rgb ref{0, 0, 0};
        double cheek_weight = 0;
        for (int r = RoiLeftCheek; r <= RoiRightCheek; ++r) {
            if (!have[r]) continue;
            Rgb m = mean_colour(region[r]);
            for (int c = 0; c < 3; ++c) ref[c] += m[c] * weight[r];
            cheek_weight += weight[r];
        }
        bool skin[kPulseRois] = {false};
        int skins = 0;
        for (int r = RoiForehead; r <= RoiRightCheek; ++r) {
            if (!have[r]) continue;
            if (r == RoiForehead) {
                if (cheek_weight <= 0) skin[r] = true;
                else {
                    Rgb cheeks{ref[0] / cheek_weight, ref[1] / cheek_weight, ref[2] / cheek_weight};
                    skin[r] = skin_like(mean_colour(region[r]), cheeks);
                }
            } else skin[r] = true;
            skins += skin[r];
        }
        if (!skins) return;

        std::vector<Rgb> face(n, Rgb{0, 0, 0});
        double total = 0.0;
        for (int r = RoiForehead; r <= RoiRightCheek; ++r) if (skin[r]) total += weight[r];
        for (int r = RoiForehead; r <= RoiRightCheek; ++r) {
            if (!skin[r]) continue;
            for (size_t k = 0; k < n; ++k) for (int c = 0; c < 3; ++c) face[k][c] += region[r][k][c] * weight[r] / total;
        }
        std::vector<double> alpha, own;
        std::vector<double> pulse = bandpass(pos(face, l, alpha, true));
        std::vector<std::vector<double>> local;
        for (int r = RoiForehead; r <= RoiRightCheek; ++r)
            if (skin[r]) local.push_back(bandpass(pos(region[r], l, own, true)));

        // Welch spectra and cross-spectra: 4 s Hann segments, 0.5 s apart, 1 BPM steps.
        size_t m = std::min(n, (size_t)(segment * rate)), hop = (size_t)(hop_seconds * rate);
        std::vector<double> freq, power, inphase, cross_norm, separate;
        for (double f = 0.5; f <= 4.0 + 1e-9; f += 1.0 / 60.0) {
            double p = 0, re_sum = 0;
            std::vector<double> auto_power(local.size(), 0.0);
            std::vector<double> cross(local.size() * local.size(), 0.0);
            int segments = 0;
            for (size_t start = 0; start + m <= n; start += hop, ++segments) {
                auto dft = [&](const std::vector<double>& x) {
                    double re = 0, im = 0;
                    for (size_t k = 0; k < m; ++k) {
                        double hann = 0.5 - 0.5 * std::cos(2.0 * M_PI * k / (m - 1)), ph = 2.0 * M_PI * f * k / rate;
                        re += x[start + k] * hann * std::cos(ph);
                        im -= x[start + k] * hann * std::sin(ph);
                    }
                    return std::array<double, 2>{re, im};
                };
                auto X = dft(pulse);
                p += X[0] * X[0] + X[1] * X[1];
                std::vector<std::array<double, 2>> L;
                for (auto& x : local) L.push_back(dft(x));
                for (size_t i = 0; i < L.size(); ++i) {
                    auto_power[i] += L[i][0] * L[i][0] + L[i][1] * L[i][1];
                    for (size_t j = i + 1; j < L.size(); ++j)
                        cross[i * L.size() + j] += L[i][0] * L[j][0] + L[i][1] * L[j][1];   // Re(Xi conj Xj)
                }
            }
            double num = 0, den = 0;
            for (size_t i = 0; i < local.size(); ++i)
                for (size_t j = i + 1; j < local.size(); ++j) {
                    num += cross[i * local.size() + j];
                    den += std::sqrt(auto_power[i] * auto_power[j]);
                }
            (void)re_sum;
            double own = 0;
            for (double a : auto_power) own += a;
            freq.push_back(f);
            power.push_back(segments ? p / segments : 0.0);
            separate.push_back(own);
            inphase.push_back(num);
            cross_norm.push_back(den);
        }
        auto coherence_near = [&](double f0) {
            double num = 0, den = 0;
            for (size_t k = 0; k < freq.size(); ++k)
                if (std::fabs(freq[k] - f0) <= 0.1) { num += inphase[k]; den += cross_norm[k]; }
            return den > 0 ? num / den : 0.0;
        };
        // Heart rate from the sum of each ROI's own power, which has no cross terms; agreement is
        // then measured there. Picking it by agreement, or by the combined signal's power (whose
        // cross terms are the agreement), finds chance agreement in noise: photos passed 31-37%
        // of the time on tools/pulse_bench that way.
        const std::vector<double>& pick = local.size() >= 2 ? separate : power;
        double f0 = band_low, best = -1;
        for (size_t k = 0; k < freq.size(); ++k)
            if (freq[k] >= band_low && freq[k] <= band_high && pick[k] > best) { best = pick[k]; f0 = freq[k]; }
        double signal = 0, noise = 0;
        for (size_t k = 0; k < freq.size(); ++k) {
            bool near = std::fabs(freq[k] - f0) <= 0.15 || std::fabs(freq[k] - 2 * f0) <= 0.25;
            (near ? signal : noise) += power[k];
        }
        float snr = noise > 0 && signal > 0 ? (float)(10.0 * std::log10(signal / noise)) : -30.0f;
        float agreement = local.size() >= 2 ? (float)coherence_near(f0) : 0.0f;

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
                       : agreement < agreement_scale ? "Face regions don't pulse together (noise or photo)"
                       : "Signal too weak";
        snprintf(verdict.evidence, sizeof(verdict.evidence),
                 "score %.1f (SNR %.1f dB, in-phase %.2f) · background %.2f · %s",
                 score, snr, agreement, background, skin[RoiForehead] ? "forehead used" : "forehead not skin");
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
