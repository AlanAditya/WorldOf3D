#pragma once
// mlxpipe face landmarks (MediaPipe's face mesh on MLX) as a matrix graph node.
//
// One MlxpipeFace lives for the whole applet: it owns mlxpipe's landmarker, whose models and
// tracking state (the face region found last frame) carry over from frame to frame. Each
// frame, track() returns a host_op node that sends that frame to it:
//
//     auto tracker = std::make_shared<MlxpipeFace>(model_path);   // once
//     matrix face = MlxpipeFace::track(tracker, frame, time);      // every frame
//     face.eval();
//     if (const mlxpipe_face_landmarks* f = MlxpipeFace::face(face)) { f->xmin, f->landmarks[1], ... }
//
// The frame is not copied: the node holds it like any input (refcount) and mlxpipe reads the
// face region straight from its buffer during the call, never afterwards. The node's output
// is [count, box x y w h, 478 x (x y z), 52 blendshapes] Float, written in place by mlxpipe.
//
// libmlxpipe_face.dylib is loaded at runtime (dlopen), so the app needs no link settings, only
// mlxpipe's include/ folder on the header search path for mlxpipe_face.h. It is looked up in
// MLXPIPE_FACE_DYLIB, then the app's Contents/Frameworks (a packaged app, see
// tools/package_applet.sh), then kDefaultDylib. Use from the applet's serial queue only.
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include "../matrix/matrix.h"
#include "mlxpipe_face.h"

class MlxpipeFace {
public:
    static constexpr const char* kDefaultDylib =
        "/Users/adityadude/Documents/C++XCODE/MEDIAPIPE_MLX_PORT/cmake-build/libmlxpipe_face.dylib";
    // count + the C API's result struct, which is all floats.
    static constexpr size_m kFloats = 1 + sizeof(mlxpipe_face_landmarks) / sizeof(float);   // 1491
    static_assert(sizeof(mlxpipe_face_landmarks) == 1490 * sizeof(float));

    explicit MlxpipeFace(const char* model_path, bool smooth = false) : api_(Api::get()) {
        mlxpipe_face_landmarker_options options;
        api_.default_options(&options);
        options.model_path = model_path;
        options.smooth_landmarks = smooth;
        handle_ = api_.create(&options);
        if (!handle_) throw std::runtime_error(std::string("MlxpipeFace: ") + api_.last_error());
    }
    ~MlxpipeFace() { api_.destroy(handle_); }
    MlxpipeFace(const MlxpipeFace&) = delete;
    MlxpipeFace& operator=(const MlxpipeFace&) = delete;

    // This frame's face as a lazy node. `frame`: packed BGRA [H, W, 4] UInt8. The node captures
    // `self`, so the tracker outlives every node that can still call it.
    static matrix track(const std::shared_ptr<MlxpipeFace>& self, const matrix& frame, double time_s) {
        const int64_t timestamp_ms = (int64_t)std::llround(time_s * 1000.0);
        return matrix::host_op({kFloats}, dtype::Float, [self, timestamp_ms](matrix& out, std::vector<matrix>& ins) {
            self->run(ins[0], timestamp_ms, (float*)out.buffer);
        }, {frame});
    }

    // The face in an evaluated track() output, or nullptr when there is none.
    static const mlxpipe_face_landmarks* face(const matrix& out) {
        const float* values = (const float*)out.buffer;
        return values && values[0] > 0.0f ? (const mlxpipe_face_landmarks*)(values + 1) : nullptr;
    }

    // Mesh indices of a feature (eyes, eyebrows, irises, nose, lips, face oval).
    const int* region(mlxpipe_face_region r, int* count) const {
        const int* indices = nullptr;
        *count = api_.region_indices(r, &indices);
        return indices;
    }

    // The last error mlxpipe reported on a frame ("" if none).
    const std::string& error() const { return error_; }

private:
    // The C API, resolved once per process. The library is never unloaded: MLX keeps
    // process-wide GPU state that must outlive every tracker.
    struct Api {
        decltype(&::mlxpipe_face_landmarker_default_options) default_options;
        decltype(&::mlxpipe_face_landmarker_create) create;
        decltype(&::mlxpipe_face_landmarker_destroy) destroy;
        decltype(&::mlxpipe_face_landmarker_detect_for_video) detect_for_video;
        decltype(&::mlxpipe_face_region_indices) region_indices;
        decltype(&::mlxpipe_last_error) last_error;

        static const Api& get() {
            static const Api api = load();
            return api;
        }
        // The copy in the app's Contents/Frameworks, or "" if the app has none.
        static std::string bundled_dylib() {
            char exe[PATH_MAX];
            uint32_t size = sizeof(exe);
            if (_NSGetExecutablePath(exe, &size) != 0) return "";
            std::string path(exe);
            path.erase(path.rfind('/'));   // Contents/MacOS
            path += "/../Frameworks/libmlxpipe_face.dylib";
            return access(path.c_str(), F_OK) == 0 ? path : "";
        }
        static Api load() {
            std::string bundled = bundled_dylib();
            const char* path = getenv("MLXPIPE_FACE_DYLIB") ?: (bundled.empty() ? kDefaultDylib : bundled.c_str());
            void* lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (!lib) throw std::runtime_error(std::string("MlxpipeFace: can't load ") + path + ": " + dlerror());
            auto symbol = [&](const char* name) {
                void* f = dlsym(lib, name);
                if (!f) throw std::runtime_error(std::string("MlxpipeFace: ") + path + " has no " + name);
                return f;
            };
            Api api;
            api.default_options = (decltype(api.default_options))symbol("mlxpipe_face_landmarker_default_options");
            api.create = (decltype(api.create))symbol("mlxpipe_face_landmarker_create");
            api.destroy = (decltype(api.destroy))symbol("mlxpipe_face_landmarker_destroy");
            api.detect_for_video = (decltype(api.detect_for_video))symbol("mlxpipe_face_landmarker_detect_for_video");
            api.region_indices = (decltype(api.region_indices))symbol("mlxpipe_face_region_indices");
            api.last_error = (decltype(api.last_error))symbol("mlxpipe_last_error");
            return api;
        }
    };

    void run(const matrix& frame, int64_t timestamp_ms, float* out) {
        // mlxpipe tracks across calls and needs increasing timestamps.
        timestamp_ms = std::max(timestamp_ms, last_timestamp_ms_ + 1);
        last_timestamp_ms_ = timestamp_ms;
        const int height = (int)frame.shape()[0], width = (int)frame.shape()[1];
        mlxpipe_image image = {(const uint8_t*)frame.buffer, width, height, width * 4, MLXPIPE_PIXEL_BGRA};
        int n = api_.detect_for_video(handle_, &image, timestamp_ms, (mlxpipe_face_landmarks*)(out + 1), 1);
        error_ = n < 0 ? api_.last_error() : "";
        out[0] = n > 0 ? 1.0f : 0.0f;
        if (n <= 0) std::fill(out + 1, out + 5, 0.0f);   // no face: empty box
    }

    const Api& api_;
    mlxpipe_face_landmarker* handle_ = nullptr;
    int64_t last_timestamp_ms_ = -1;
    std::string error_;
};
