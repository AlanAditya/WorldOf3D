#pragma once

#include <memory>
#include <string>
#include <CoreMedia/CMTime.h>
#include "../matrix/matrix.h"

class VideoFileInput {
public:
    explicit VideoFileInput(const std::string& path);
    bool read_cpu(matrix& frame);
    // Like read_cpu, but the GPU copies the frame, and only once the thread's command buffer is
    // committed. Two rules come with that:
    //  1. Until a commit has completed, frame.buffer still holds the old pixels. Commit with
    //     GlobalGPUManager.commitCommandBuffer() before reading the frame on the CPU.
    //  2. Nothing commits it for you: eval() only commits a command buffer it opened itself, so
    //     kernels evaluated after read_gpu are encoded into the same one, after the blit. Commit
    //     once when the frame's GPU work is encoded; holding many uncommitted frames keeps each
    //     one's decoded buffer alive until then.
    //  3. Commit before handing control to anything else that evaluates on this thread, such as
    //     Renderer::wait_key/poll/show: the Viewer evaluates while drawing and hit-testing a tap,
    //     then reads the results on the CPU. With the command buffer still open those evals return
    //     unfinished, and their GPU writes land later, in temporaries already freed (heap corruption).
    bool read_gpu(matrix& frame);
    bool seek_time(double seconds);
    bool seek_frame(int64_t index);
    
    size_t frame_count() const;

    // Times in seconds, on the video's timeline (the first frame is at 0), all 0 until a frame
    // has been read. A frame is shown from its own time until the next frame's.
    double current_frame_time() const;   // when the frame the last read returned appears
    double next_frame_time() const;      // when the frame after it appears (after the last frame: one frame later)
    double time() const;                 // how long the current frame stays up: next_frame_time() - current_frame_time()
    ~VideoFileInput();
    
private:
    CMTime frame_time_map(uint64_t index);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

