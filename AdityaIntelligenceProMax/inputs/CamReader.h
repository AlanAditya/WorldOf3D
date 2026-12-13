#pragma once

#include <memory>
#include <TargetConditionals.h>
#include "../matrix/matrix.h"

// A live camera: CapReader (MatrixH.mm) ported to the VideoFileInput style. A tapeless updater:
// each read writes plain pixels into `frame`, reusing its memory when it fits, and drops its tape.
//
// Reads don't wait: they copy the newest frame the camera delivered, the same one again if nothing
// new arrived (compare latest_frame_time() with current_frame_time()). Unlike VideoFileInput's
// read_gpu, read_metal commits: the camera runs at its own pace and recycles its pixel buffers.
// Use from one thread.
class CamReader {
public:
    // macOS: camera 0 = built-in, anything else = external. iOS: the back LiDAR camera (`camera`
    // ignored), 1920-wide video + depth at 30 FPS, portrait. `disparity`: depth reads return
    // disparity (1/m) instead of depth (m). Asks for camera access if it hasn't been decided.
    explicit CamReader(int camera = 0, bool disparity = false);
    ~CamReader();
    CamReader(const CamReader&) = delete;
    CamReader& operator=(const CamReader&) = delete;

    bool is_open() const;   // false without a camera or permission to use it
    void start();           // the constructor starts it
    void stop();

    // [height, width, 4] UInt8 BGRA. False, and `frame` untouched, until the first frame arrives.
    bool read_cpu(matrix& frame);
    // Same, copied on the GPU. Commits the thread's command buffer and waits for it.
    bool read_metal(matrix& frame);

    // iOS only (false on macOS): [height, width] Float16 depth or disparity, plus the calibration
    // that came with it (in the sensor's landscape frame).
    bool read_depth_cpu(matrix& depth, CameraIntrinsics* intrinsics = nullptr);
    bool read_depth_metal(matrix& depth, CameraIntrinsics* intrinsics = nullptr);
    CameraIntrinsics intrinsics() const;
    void set_disparity(bool disparity);   // takes effect from the next depth frame
    bool disparity() const;

    // Capture-clock seconds of what the last read returned, and of the newest delivered frame; 0 before any.
    double current_frame_time() const;
    double current_depth_time() const;
    double latest_frame_time() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
