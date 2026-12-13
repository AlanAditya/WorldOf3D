#pragma once
#include "../matrix/matrix.h"
#include "../matrix/primitives.cpp"  // Primitive::invalidate_pass, as in Viewer.cpp
#include <cstring>

// A streaming colour magnifier composed entirely of existing matrix operations. All leaves,
// filter history and graph passes belong to the applet's serial queue.
struct ColourAmplificationControls {
    matrix gain = matrix::leaf_scalar(40.0f);
    matrix low_hz = matrix::leaf_scalar(0.7f);
    matrix high_hz = matrix::leaf_scalar(2.5f);
    matrix colour_only = matrix::leaf_scalar(1.0f);
    matrix split = matrix::leaf_scalar(1.0f);
    matrix difference = matrix::leaf_scalar(0.0f);
    matrix limit = matrix::leaf_scalar(24.0f);
};

class ColourAmplification {
public:
    const size_m height, width, small_height, small_width;
    matrix output;                         // [H,W,4] UInt8 BGRA; original left / amplified right
    matrix band;                           // unamplified, spatially averaged temporal signal
    matrix region;                         // [h,w,1] Float, feathered face mask or all ones
    matrix sampled;
    bool warming_up() const { return age < 2.0; }
    // [small_height, small_width, 3] BGR 8x8 block means of the last processed frame (CPU).
    const float* blocks() const { return (const float*)sampled.buffer; }

    ColourAmplification(size_m source_height, size_m source_width,
                        const ColourAmplificationControls& parameters)
        : height(preview_size(source_height, source_height, source_width)),
          width(preview_size(source_width, source_height, source_width)),
          small_height(height / 8), small_width(width / 8), controls(parameters),
          input(matrix::leaf({source_height, source_width, 4}, dtype::UInt8)),
          previous_fast(matrix::leaf({small_height, small_width, 3})),
          previous_slow(matrix::leaf({small_height, small_width, 3})),
          dt(matrix::leaf_scalar(1.0f / 30.0f)), fade(matrix::leaf_scalar(0.0f)),
          gate(matrix::leaf_scalar(0.0f)) {
        region = matrix::leaf({small_height, small_width, 1});
        std::fill_n((float*)region.buffer, region.total_size, 1.0f);
        region.mark_changed();
              

        matrix preview = matrix::resample(input, {height, width, 4}, ResampleMode::Linear).astype(dtype::Float);
        matrix bgr = preview[R(), R(), R(0, 3)];
        // Average 8x8 blocks before temporal filtering, rather than sampling isolated pixels.
        sampled = bgr.reshape(small_height, (size_m)8, small_width, (size_m)8, (size_m)3).mean(3, false).mean(1, false);
        matrix a_fast = 1.0f - matrix::exp(controls.high_hz * dt * (-2.0f * (float)M_PI));
        matrix a_slow = 1.0f - matrix::exp(controls.low_hz * dt * (-2.0f * (float)M_PI));
        next_fast = previous_fast + a_fast * (sampled - previous_fast);
        next_slow = previous_slow + a_slow * (sampled - previous_slow);
        band = next_fast - next_slow;       // difference of two low-pass filters: broad band-pass
        matrix luminance = band[R(), R(), R(0, 1)] * 0.114f
                         + band[R(), R(), R(1, 2)] * 0.587f
                         + band[R(), R(), R(2, 3)] * 0.299f;
        matrix colour = band - controls.colour_only * luminance;
        // `gate` is 0 until the pulse detector (SOPs/Pulse) finds a real pulse: a photo or a screen
        // gets nothing amplified.
        matrix delta = colour * region * controls.gain * fade * gate;
        delta = matrix::min(matrix::max(delta, controls.limit * -1.0f), controls.limit);
        delta = matrix::resample(delta, {height, width, 3}, ResampleMode::Linear);
        matrix amplified = bgr + delta;
        matrix shown = amplified + controls.difference * (128.0f + delta * 4.0f - amplified);

        matrix right_half = matrix::withShape({1, width, 1}, dtype::Float);
        for (size_m x = 0; x < width; ++x) ((float*)right_half.buffer)[x] = x >= width / 2 ? 1.0f : 0.0f;
        right_half.begin_refcount();
        matrix comparison = 1.0f - controls.split + controls.split * right_half;
        shown = (bgr + comparison * (shown - bgr)).clamp(0.0f, 255.0f);
        output = matrix::concat({shown, matrix::ones({height, width, 1}) * 255.0f}, 2).astype(dtype::UInt8);
    }

    // `frame` must be a packed BGRA camera frame. Returns false for a repeated/out-of-order
    // capture timestamp: a timer tick must never count the same camera sample twice.
    // `pulse` is the detector's latest verdict: the gain ramps to it over half a second.
    bool process(const matrix& frame, double timestamp, bool reset = false, bool pulse = true) {
        if (!std::isfinite(timestamp) || (started && timestamp <= last_timestamp)) return false;
        if (frame.type != dtype::UInt8 || frame.dims != 3 || frame.shape()[2] != 4
            || frame.shape()[0] != input.shape()[0] || frame.shape()[1] != input.shape()[1])
            throw std::invalid_argument("ColourAmplification: camera shape changed; rebuild the graph");
        float low = *(float*)controls.low_hz.buffer, high = *(float*)controls.high_hz.buffer;
        double elapsed = started ? timestamp - last_timestamp : 1.0 / 30.0;
        reset = reset || !started || elapsed > 0.25 || low != last_low || high != last_high;
        memcpy(input.buffer, frame.buffer, frame.total_size);
        input.mark_changed();
        double step = std::clamp(elapsed, 1.0 / 240.0, 0.25);
        write_scalar(dt, (float)step);
        if (reset) {
            evaluate(sampled);
            copy_history(previous_fast, sampled);
            copy_history(previous_slow, sampled);
            age = 0.0;
        } else age += elapsed;
        write_scalar(fade, (float)std::min(age / 2.0, 1.0));
        // Ramp over half a second so a verdict change doesn't pop.
        double target = pulse ? 1.0 : 0.0;
        gate_value += std::clamp(target - gate_value, -step / 0.5, step / 0.5);
        write_scalar(gate, (float)gate_value);
        evaluate(output);                  // GPU completes before the CPU reads/copies history
        next_fast.eval_metal();
        next_slow.eval_metal();
        band.eval_metal();                 // refresh this handle from its tape cache
        copy_history(previous_fast, next_fast);
        copy_history(previous_slow, next_slow);
        sampled.eval_metal();              // refresh this handle too: blocks() reads it
        started = true;
        last_timestamp = timestamp;
        last_low = low;
        last_high = high;
        return true;
    }

    // Normalized, top-left-origin face bounds. This restricts amplification; it does not
    // stabilize a moving face. An empty face in face-only mode deliberately amplifies nothing.
    void set_region(float x, float y, float w, float h, bool face_only) {
        float* mask = (float*)region.buffer;
        for (size_m row = 0; row < small_height; ++row) {
            for (size_m col = 0; col < small_width; ++col) {
                float value = 1.0f;
                if (face_only) {
                    value = 0.0f;
                    if (w > 0.0f && h > 0.0f) {
                        float nx = (((col + 0.5f) / small_width) - x - w * 0.5f) / (w * 0.46f);
                        float ny = (((row + 0.5f) / small_height) - y - h * 0.5f) / (h * 0.48f);
                        value = std::clamp((1.0f - nx * nx - ny * ny) * 4.0f, 0.0f, 1.0f);
                    }
                }
                mask[row * small_width + col] = value;
            }
        }
        region.mark_changed();
    }

private:
    ColourAmplificationControls controls;
    matrix input, previous_fast, previous_slow, next_fast, next_slow, dt, fade, gate;
    bool started = false;
    double last_timestamp = 0.0, age = 0.0, gate_value = 0.0;
    float last_low = 0.0f, last_high = 0.0f;

    static size_m preview_size(size_m value, size_m h, size_m w) {
        double scale = std::min(1.0, 640.0 / (double)std::max(h, w));
        return std::max((size_m)8, (size_m)(value * scale) / 8 * 8);
    }
    static void write_scalar(matrix& leaf, float value) {
        *(float*)leaf.buffer = value;
        leaf.mark_changed();
    }
    static void copy_history(matrix& leaf, const matrix& value) {
        memcpy(leaf.buffer, value.buffer, value.total_size * sizeof(float));
        leaf.mark_changed();
    }
    static void evaluate(matrix& value) {
        value.tape->invalidate_pass(++global_epoch);
        value.eval_metal();
    }
};
