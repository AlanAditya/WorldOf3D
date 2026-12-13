#pragma once
// V6: V5 made to hold on to a pulse it has found. Reported live (mlxpipe applet): V5 "catches a
// heartbeat but loses it very quick". On the first real clip V5's heart rate wandered 50 -> 75 BPM
// in 12 s and its score sank to 0.5-0.6, near the 0.4 cut-off, so three weak checks (1.5 s)
// switched it off. Two changes, both from V5 measured on tools/pulse_bench:
//   * Heart-rate tracking: once a pulse is on, the heart rate is searched only within 0.2 Hz
//     (12 BPM) of the tracked rate, which follows each new estimate by 30%. A noise or motion
//     peak elsewhere in 42-180 BPM can no longer pull the measurement off the pulse. The rate is
//     still picked by summed per-ROI power, never by agreement (unbiased).
//   * Evidence build-up instead of 2-on/3-off: belief += clamp(score - 0.5, -2, 2) every check,
//     kept in [0, 4]; a global change (background) takes 2 off. Pulse turns on at 2 and off at
//     0. Photos (score about -2) drain it in one or two checks; a live face dipping to 0-0.5 for
//     a few seconds keeps it.
//   * Strict to start, easy to keep: before a pulse is on, evidence only builds from checks that
//     reach V5's start bar (score >= 1) while the free peak stays within 0.2 Hz of the previous
//     check's. A heart rate stays put; noise peaks jump. Without this, lucky noise stretches of
//     score 0.9 built up and photos passed (7% instead of 2%).
//   * Motion peaks skipped, with 0.35 Hz either side (a 4 s window's main lobe): the strongest
//     opposite-phase frequency (in-phase coherence < -0.3: cheeks moving against each other,
//     the signature of turning under side light), and the strongest peak of the face box's own
//     movement when it stands out 6x over the median (a swaying head or hand-held photo shifts
//     every region the same way, which looks in phase like a pulse). On a faint pulse behind a
//     63 BPM head turn, V6 otherwise sat on the turn, or its spill-over, instead.
// Everything else is V5 (same ROIs, skin gate, POS, Welch cross-spectra, score, background).
// Frozen once released: copy to PulseV7.h to change it.
#include "PulseV4.h"   // ROI geometry and means (frozen with V4)
#include <array>
#include <deque>

class PulseV6 : public PulseDetector {
public:
    static constexpr double window = 12.0, minimum = 6.0, rate = 30.0, pos_seconds = 1.6, segment = 4.0, hop_seconds = 0.5;
    static constexpr double band_low = 0.7, band_high = 3.0;       // 42-180 BPM
    // score = SNR / 6 dB + agreement / 0.25 (in-phase coherence at the heart rate). Agreement is
    // weighted over SNR and short segments (4 s, every 0.5 s) steady it: on the first real clip
    // that split live (score p5 0.6, median 1.5) from synthetic photos (p95 <= 1.0) best.
    static constexpr float snr_scale = 6.0f, agreement_scale = 0.25f, score_on = 1.0f, score_off = 0.4f;
    static constexpr double skin_luma_low = 0.7, skin_luma_high = 1.4, skin_chroma = 0.035;
    static constexpr float background_on = 0.4f, background_off = 0.55f;
    static constexpr double track_hz = 0.2, track_follow = 0.3, motion_phase = -0.3, motion_lobe = 0.35, motion_stand_out = 6.0;
    static constexpr float midpoint = 0.5f, step_limit = 2.0f, belief_max = 4.0f, belief_on = 2.0f, global_penalty = 2.0f;

    PulseV6() { reset(); }
    int version() const override { return 6; }
    const char* summary() const override { return "V5 + heart-rate tracking, evidence build-up"; }

    void reset() override {
        history.clear();
        live = false;
        belief = 0.0f;
        tracked = 0.0;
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
        s.box[0] = in.face[0] + in.face[2] * 0.5f;
        s.box[1] = in.face[1] + in.face[3] * 0.5f;
        s.box[2] = in.face[2];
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
        float box[3];          // face box centre x, y and width (normalized)
    };
    using Rgb = std::array<double, 3>;
    std::deque<Sample> history;
    PulseVerdict verdict;
    bool live = false, started = false;
    float belief = 0.0f;       // accumulated evidence, [0, belief_max]
    double tracked = 0.0;      // tracked heart rate, Hz; 0 = not tracking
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

    // Strongest in-band frequency of the face box's movement (centre x, y and size, in face
    // widths), or -1 when no peak stands out: Vision's 5 Hz box jitter is spread over the band.
    double box_motion_peak(size_t n, size_t m, size_t hop) const {
        std::vector<double> x(n), y(n), w(n);
        double t0 = history.front().time;
        size_t j = 0;
        for (size_t k = 0; k < n; ++k) {
            double t = t0 + k / rate;
            while (j + 2 < history.size() && history[j + 1].time < t) ++j;
            const Sample& a = history[j];
            const Sample& b = history[std::min(j + 1, history.size() - 1)];
            double span = b.time - a.time, u = span > 0 ? std::clamp((t - a.time) / span, 0.0, 1.0) : 0.0;
            double width = std::max(1e-3, a.box[2] * (1 - u) + b.box[2] * u);
            x[k] = (a.box[0] * (1 - u) + b.box[0] * u) / width;
            y[k] = (a.box[1] * (1 - u) + b.box[1] * u) / width;
            w[k] = std::log(width);
        }
        x = bandpass(x); y = bandpass(y); w = bandpass(w);
        std::vector<double> f, p;
        for (double q = band_low; q <= band_high + 1e-9; q += 1.0 / 60.0) {
            double sum = 0;
            for (size_t start = 0; start + m <= n; start += hop)
                for (const std::vector<double>* s : {&x, &y, &w}) {
                    double re = 0, im = 0;
                    for (size_t k = 0; k < m; ++k) {
                        double hann = 0.5 - 0.5 * std::cos(2.0 * M_PI * k / (m - 1)), ph = 2.0 * M_PI * q * k / rate;
                        re += (*s)[start + k] * hann * std::cos(ph);
                        im -= (*s)[start + k] * hann * std::sin(ph);
                    }
                    sum += re * re + im * im;
                }
            f.push_back(q);
            p.push_back(sum);
        }
        if (p.empty()) return -1.0;
        std::vector<double> sorted = p;
        std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
        double median = sorted[sorted.size() / 2];
        size_t top = std::max_element(p.begin(), p.end()) - p.begin();
        return median > 0 && p[top] >= motion_stand_out * median ? f[top] : -1.0;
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
        if (measured < minimum) { live = false; belief = 0.0f; tracked = 0.0; return; }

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
        // Free search over the whole band; once a pulse is on, measure near the tracked rate
        // instead, so another peak can't pull the measurement off it.
        const std::vector<double>& pick = local.size() >= 2 ? separate : power;
        // Motion is never a pulse. Two kinds are found and their frequencies, with the window's
        // main lobe around them, are never picked as the heart rate:
        //   turning under side light moves the regions in opposite phase (strongest frequency
        //   with in-phase coherence < -0.3);
        //   moving the head (or a hand-held photo) shifts every region the same way, which looks
        //   in phase like a pulse, but the face box moves with it (strongest peak of the box's
        //   movement spectrum, when it stands out from the rest).
        double turn = -1.0, turn_power = 0.0;
        if (local.size() >= 2)
            for (size_t k = 0; k < freq.size(); ++k)
                if (freq[k] >= band_low && freq[k] <= band_high && -inphase[k] > turn_power
                    && coherence_near(freq[k]) < motion_phase) { turn_power = -inphase[k]; turn = freq[k]; }
        double shift = box_motion_peak(n, m, hop);
        auto peak = [&](double lo, double hi) {
            double f = lo, best = -1;
            for (size_t k = 0; k < freq.size(); ++k) {
                if (freq[k] < lo || freq[k] > hi || pick[k] <= best) continue;
                if (turn > 0 && std::fabs(freq[k] - turn) <= motion_lobe) continue;
                if (shift > 0 && std::fabs(freq[k] - shift) <= motion_lobe) continue;
                best = pick[k]; f = freq[k];
            }
            return f;
        };
        double free_f0 = peak(band_low, band_high);
        double f0 = live && tracked > 0 ? peak(std::max(band_low, tracked - track_hz), std::min(band_high, tracked + track_hz))
                                        : free_f0;
        // A real heart rate stays put between checks; noise peaks jump around.
        bool steady = tracked > 0 && std::fabs(free_f0 - tracked) <= track_hz;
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
        float step = global ? -global_penalty : std::clamp(score - midpoint, -step_limit, step_limit);
        // Building needs a steady rate and V5's start bar (score >= 1); holding only needs 0.5.
        if (!live && (!steady || score < score_on)) step = std::min(step, 0.0f);
        belief += step;
        belief = std::clamp(belief, 0.0f, belief_max);
        if (!live && belief >= belief_on) live = true;
        if (live && belief <= 0.0f) live = false;
        // Not yet on: follow the free peak fully, so `steady` asks "same peak as last check".
        tracked = live ? tracked + track_follow * (f0 - tracked) : free_f0;
        bool candidate = !global && score >= midpoint;

        verdict.bpm = (float)((tracked > 0 ? tracked : f0) * 60.0);
        verdict.state = live ? PulseVerdict::Pulse : PulseVerdict::NoPulse;
        verdict.reason = live ? (candidate ? "Pulse" : "Pulse (holding through a weak stretch)")
                       : candidate ? "Confirming"
                       : global ? "Same change beside the head (flicker or camera)"
                       : agreement < agreement_scale ? "Face regions don't pulse together (noise or photo)"
                       : "Signal too weak";
        snprintf(verdict.evidence, sizeof(verdict.evidence),
                 "score %.1f (SNR %.1f dB, in-phase %.2f) · belief %.1f/%.0f · background %.2f · %s",
                 score, snr, agreement, belief, belief_max, background,
                 skin[RoiForehead] ? "forehead used" : "forehead not skin");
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
