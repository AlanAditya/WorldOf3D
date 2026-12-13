#pragma once
#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#include <arm_neon.h>
#include <string>
#include <type_traits>
#include <unistd.h>
#include "./../matrix/matrix.h"

#if !__has_feature(objc_arc)
#error "VideoIO.h holds AVFoundation objects in C++ members, which needs ARC (-fobjc-arc)"
#endif

// Streaming video I/O, modelled on OpenCV's VideoCapture / VideoWriter. matrix::fromVideo-style
// loading decodes the whole file into one [N, H, W, 4] matrix, which stops being practical past a
// few minutes of footage. These keep one frame in memory at a time:
//
//     VideoReader in("clip.mov");                 // decoder, frames are pulled
//     VideoWriter out("out.mp4", in.fps());       // encoder, frames are pushed; size from frame 1
//     matrix frame;
//     while (in.read(frame)) {                    // [H, W, 4] UInt8 RGBA, same as fromImage
//         out.write(process(frame));
//     }
//     out.release();                              // finishes the file (the destructor does too)
//
// Decoding and encoding are AVFoundation (VideoToolbox, so hardware H.264/HEVC/ProRes).
// read() reuses `frame`'s buffer when its shape already fits, so a loop allocates once. If
// `frame` is a graph leaf (matrix::leaf({H, W, 4}, dtype::UInt8)) it's written in place and
// mark_changed() is called, so the graph built on it re-runs on its next pass.
//
// Both are single-threaded: use one from one thread (see .agents/Concurrency.md).

namespace video_detail {

// BGRA <-> RGBA is the same swap of bytes 0 and 2 in each pixel, both ways.
inline void swap_rb_row(const uint8_t* src, uint8_t* dst, size_t width) {
    size_t x = 0;
    for (; x + 16 <= width; x += 16) {
        uint8x16x4_t px = vld4q_u8(src + x * 4);
        uint8x16_t r = px.val[0];
        px.val[0] = px.val[2];
        px.val[2] = r;
        vst4q_u8(dst + x * 4, px);
    }
    for (; x < width; x++) {
        const uint8_t* s = src + x * 4;
        uint8_t* d = dst + x * 4;
        uint8_t r = s[0];
        d[0] = s[2]; d[1] = s[1]; d[2] = r; d[3] = s[3];
    }
}

template <typename T>
inline uint8_t to_u8(T v) {
    if constexpr (std::is_integral_v<T>) {
        return (uint8_t)std::clamp<int64_t>((int64_t)v, 0, 255);
    } else {
        float f = (float)v * 255.0f + 0.5f;   // floating frames are [0, 1]
        return (uint8_t)std::clamp(f, 0.0f, 255.0f);
    }
}

// Packs an evaluated [H, W, 4] RGBA, [H, W, 3] RGB or [H, W] / [H, W, 1] gray frame of any dtype
// and any strides into a BGRA pixel buffer's rows.
inline void pack_bgra(const matrix& f, uint8_t* dst, size_t dst_stride) {
    const size_m H = f.shape()[0], W = f.shape()[1];
    const size_m C = f.dims == 3 ? f.shape()[2] : 1;
    const size_m sy = f.strides()[0], sx = f.strides()[1];
    const size_m sc = f.dims == 3 ? f.strides()[2] : 0;

    if (f.type == dtype::UInt8 && C == 4 && sc == 1 && sx == 4) {
        for (size_m y = 0; y < H; y++)
            swap_rb_row((const uint8_t*)f.buffer + y * sy, dst + y * dst_stride, W);
        return;
    }
    dispatch_type(f.type, f.buffer, [&](auto* p) {
        for (size_m y = 0; y < H; y++) {
            uint8_t* d = dst + y * dst_stride;
            for (size_m x = 0; x < W; x++, d += 4) {
                const auto* px = p + y * sy + x * sx;
                if (C >= 3) {
                    d[0] = to_u8(px[2 * sc]);
                    d[1] = to_u8(px[sc]);
                    d[2] = to_u8(px[0]);
                    d[3] = C == 4 ? to_u8(px[3 * sc]) : 255;
                } else {
                    d[0] = d[1] = d[2] = to_u8(px[0]);
                    d[3] = 255;
                }
            }
        }
    });
}

// The completion-handler loaders, waited on. The handlers run on AVFoundation's own queue, so
// this is fine from any thread, the main one included.
inline AVAssetTrack* load_video_track(AVURLAsset* asset) {
    __block AVAssetTrack* track = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:AVMediaTypeVideo
                 completionHandler:^(NSArray<AVAssetTrack*>* tracks, NSError* _Nullable) {
        track = tracks.firstObject;
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    return track;
}

inline void load_keys(id<AVAsynchronousKeyValueLoading> object, NSArray<NSString*>* keys) {
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [object loadValuesAsynchronouslyForKeys:keys completionHandler:^{
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
}

} // namespace video_detail

class VideoReader {
public:
    enum class Order { RGBA, BGRA };   // RGBA matches fromImage; BGRA is what CapReader gives

    // `width`/`height` > 0 scale the frames while decoding (cheap, done by VideoToolbox): worth
    // it for 4K footage you only process at a lower resolution.
    explicit VideoReader(const std::string& path, Order order = Order::RGBA,
                         size_m width = 0, size_m height = 0)
        : order_(order) {
        @autoreleasepool {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
            asset_ = [[AVURLAsset alloc] initWithURL:url options:nil];
            video_detail::load_keys(asset_, @[@"duration"]);
            track_ = video_detail::load_video_track(asset_);
            if (!track_) {
                std::cerr << "VideoReader: no video track in " << path << "\n";
                return;
            }
            video_detail::load_keys(track_, @[@"nominalFrameRate", @"naturalSize", @"preferredTransform"]);

            duration_ = CMTimeGetSeconds(asset_.duration);
            fps_ = track_.nominalFrameRate;
            CGSize size = track_.naturalSize;
            width_ = width ? width : (size_m)size.width;
            height_ = height ? height : (size_m)size.height;
            CGAffineTransform t = track_.preferredTransform;
            rotation_ = (int)lround(atan2(t.b, t.a) * 180.0 / M_PI);
            if (rotation_ < 0) rotation_ += 360;

            NSMutableDictionary* settings = [@{
                (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
            } mutableCopy];
            if (width || height) {
                settings[(id)kCVPixelBufferWidthKey] = @(width_);
                settings[(id)kCVPixelBufferHeightKey] = @(height_);
            }
            output_settings_ = settings;
            open_reader(kCMTimeZero);
        }
    }

    ~VideoReader() { release(); }
    VideoReader(const VideoReader&) = delete;
    VideoReader& operator=(const VideoReader&) = delete;

    bool is_open() const { return reader_ != nil; }

    // Decodes the next frame into `frame` ([H, W, 4] UInt8). False at the end of the video or on
    // an error, and `frame` is left as it was.
    bool read(matrix& frame) {
        if (!reader_) return false;
        @autoreleasepool {
            while (true) {
                CMSampleBufferRef sample = [output_ copyNextSampleBuffer];
                if (!sample) {
                    if (reader_.status == AVAssetReaderStatusFailed)
                        NSLog(@"VideoReader: %@", reader_.error);
                    return false;
                }
                CVImageBufferRef image = CMSampleBufferGetImageBuffer(sample);
                double t = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample));
                // After a seek the reader starts at the keyframe before the target.
                if (!image || t < skip_until_) {
                    CFRelease(sample);
                    continue;
                }
                skip_until_ = -1;
                copy_frame(image, frame);
                CFRelease(sample);
                time_ = t;
                index_ = next_index_++;
                return true;
            }
        }
    }

    VideoReader& operator>>(matrix& frame) { read(frame); return *this; }

    // Jump so the next read() returns frame `index` (or the frame at `seconds`). AVAssetReader
    // can't seek, so this opens a new reader at the keyframe before it and decodes forward:
    // cost grows with the distance to that keyframe, not to the start.
    bool seek_frame(size_t index) { return seek_time(fps_ > 0 ? index / fps_ : 0.0, index); }
    bool seek_time(double seconds) { return seek_time(seconds, (size_t)llround(seconds * fps_)); }

    // Frame size as read() returns it (after any scaling), not rotated.
    size_m width() const { return width_; }
    size_m height() const { return height_; }
    double fps() const { return fps_; }                // nominal: variable-rate files vary around it
    double duration() const { return duration_; }      // seconds
    size_t frame_count() const { return (size_t)llround(duration_ * fps_); }  // an estimate, like OpenCV's
    // Of the last frame read(): its presentation time in seconds and its index.
    double time() const { return time_; }
    size_t index() const { return index_; }
    // Clockwise rotation the player applies (phones record portrait as landscape + 90). Frames
    // are returned as stored; rotate them yourself if it matters.
    int rotation() const { return rotation_; }

    void release() {
        [reader_ cancelReading];
        reader_ = nil;
        output_ = nil;
    }

private:
    bool seek_time(double seconds, size_t index) {
        if (!track_) return false;
        seconds = std::clamp(seconds, 0.0, duration_);
        release();
        // Skip from half a frame early, so rounding in the timestamps can't drop the target itself.
        double half = fps_ > 0 ? 0.5 / fps_ : 0.0;
        skip_until_ = seconds - half;
        next_index_ = index;
        // The reader retimes the frame straddling the range start to start at it, so a range
        // starting at the target would pass the previous frame off as the target. Starting well
        // before puts that retimed frame in the skipped part.
        return open_reader(CMTimeMakeWithSeconds(std::max(0.0, seconds - 0.5), 600));
    }

    bool open_reader(CMTime start) {
        NSError* error = nil;
        reader_ = [[AVAssetReader alloc] initWithAsset:asset_ error:&error];
        if (!reader_) {
            NSLog(@"VideoReader: %@", error);
            return false;
        }
        reader_.timeRange = CMTimeRangeMake(start, kCMTimePositiveInfinity);
        output_ = [[AVAssetReaderTrackOutput alloc] initWithTrack:track_ outputSettings:output_settings_];
        output_.alwaysCopiesSampleData = NO;   // we copy out of it ourselves
        [reader_ addOutput:output_];
        if (![reader_ startReading]) {
            NSLog(@"VideoReader: %@", reader_.error);
            reader_ = nil;
            output_ = nil;
            return false;
        }
        return true;
    }

    void copy_frame(CVImageBufferRef image, matrix& frame) {
        const size_m H = CVPixelBufferGetHeight(image), W = CVPixelBufferGetWidth(image);
        bool fits = frame.buffer && frame.type == dtype::UInt8 && frame.dims == 3 &&
                    frame.shape()[0] == H && frame.shape()[1] == W && frame.shape()[2] == 4 &&
                    frame.strides()[0] == W * 4 && frame.strides()[1] == 4 && frame.strides()[2] == 1;
        if (!fits) {
            if (frame.tape)   // replacing it would cut it out of its graph
                throw std::runtime_error("VideoReader::read: the frame has a tape but isn't a contiguous [H, W, 4] UInt8 matrix of the video's size");
            matrix fresh = matrix::withShape({H, W, 4}, dtype::UInt8);
            fresh.begin_refcount();
            if (!fresh.metalBuffer) fresh.buildMetalBuffer();
            frame = std::move(fresh);
        }

        CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
        const uint8_t* src = (const uint8_t*)CVPixelBufferGetBaseAddress(image);
        const size_t src_stride = CVPixelBufferGetBytesPerRow(image);
        uint8_t* dst = (uint8_t*)frame.buffer;
        for (size_m y = 0; y < H; y++) {
            if (order_ == Order::RGBA)
                video_detail::swap_rb_row(src + y * src_stride, dst + y * W * 4, W);
            else
                memcpy(dst + y * W * 4, src + y * src_stride, W * 4);
        }
        CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);

        if (frame.tape) frame.mark_changed();
    }

    Order order_;
    AVURLAsset* asset_ = nil;
    AVAssetTrack* track_ = nil;
    AVAssetReader* reader_ = nil;
    AVAssetReaderTrackOutput* output_ = nil;
    NSDictionary* output_settings_ = nil;
    size_m width_ = 0, height_ = 0;
    double fps_ = 0, duration_ = 0, time_ = 0, skip_until_ = -1;
    size_t index_ = 0, next_index_ = 0;
    int rotation_ = 0;
};

class VideoWriter {
public:
    enum class Codec { H264, HEVC, ProRes422, ProRes4444 };

    // The container comes from the extension: .mp4, .m4v, anything else is .mov. An existing
    // file is replaced. `width`/`height` 0 take the size of the first frame written.
    // `bitrate_mbps` 0 lets the encoder choose (ignored by ProRes).
    explicit VideoWriter(const std::string& path, double fps = 30, size_m width = 0, size_m height = 0,
                         Codec codec = Codec::H264, double bitrate_mbps = 0)
        : path_(path), fps_(fps), width_(width), height_(height), codec_(codec), bitrate_mbps_(bitrate_mbps) {
        if (width_ && height_) open();
    }

    ~VideoWriter() { release(); }
    VideoWriter(const VideoWriter&) = delete;
    VideoWriter& operator=(const VideoWriter&) = delete;

    bool is_open() const { return writer_ != nil; }

    // Encodes one frame: [H, W, 4] RGBA, [H, W, 3] RGB or [H, W] / [H, W, 1] gray; UInt8, or a
    // floating type in [0, 1]. Any strides, and a lazy graph node is evaluated first. Blocks while
    // the encoder is busy, so a fast producer can't queue up unbounded memory.
    bool write(const matrix& frame_in) {
        if (finished_) return false;
        matrix frame = frame_in;
        if (frame.tape) frame.eval();
        if (frame.dims < 2 || frame.dims > 3 || !frame.buffer) {
            std::cerr << "VideoWriter::write: expected an [H, W, C] or [H, W] frame\n";
            return false;
        }
        if (!writer_) {
            width_ = frame.shape()[1];
            height_ = frame.shape()[0];
            if (!open()) return false;
        }
        if (frame.shape()[0] != height_ || frame.shape()[1] != width_) {
            std::cerr << "VideoWriter::write: frame is " << frame.shape()[1] << "x" << frame.shape()[0]
                      << ", the video is " << width_ << "x" << height_ << "\n";
            return false;
        }

        @autoreleasepool {
            while (!input_.readyForMoreMediaData) {
                if (writer_.status != AVAssetWriterStatusWriting) {
                    NSLog(@"VideoWriter: %@", writer_.error);
                    return false;
                }
                usleep(500);
            }
            CVPixelBufferRef pb = nullptr;
            if (CVPixelBufferPoolCreatePixelBuffer(nullptr, adaptor_.pixelBufferPool, &pb) != kCVReturnSuccess) {
                NSLog(@"VideoWriter: no pixel buffer (%@)", writer_.error);
                return false;
            }
            CVPixelBufferLockBaseAddress(pb, 0);
            video_detail::pack_bgra(frame, (uint8_t*)CVPixelBufferGetBaseAddress(pb), CVPixelBufferGetBytesPerRow(pb));
            CVPixelBufferUnlockBaseAddress(pb, 0);

            // fps as a ratio over 1000, so 29.97 stays exact
            CMTime pts = CMTimeMake((int64_t)frames_ * 1000, (int32_t)llround(fps_ * 1000));
            BOOL ok = [adaptor_ appendPixelBuffer:pb withPresentationTime:pts];
            CVPixelBufferRelease(pb);
            if (!ok) {
                NSLog(@"VideoWriter: %@", writer_.error);
                return false;
            }
            frames_++;
            return true;
        }
    }

    VideoWriter& operator<<(const matrix& frame) { write(frame); return *this; }

    size_t frames_written() const { return frames_; }

    // Finishes the file and waits for it to be written. Nothing can be written after it.
    void release() {
        if (finished_) return;
        finished_ = true;
        if (!writer_) return;
        [input_ markAsFinished];
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [writer_ finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (writer_.status != AVAssetWriterStatusCompleted)
            NSLog(@"VideoWriter: %@", writer_.error);
        writer_ = nil;
        input_ = nil;
        adaptor_ = nil;
    }

private:
    bool open() {
        @autoreleasepool {
            NSString* file = [NSString stringWithUTF8String:path_.c_str()];
            NSString* ext = file.pathExtension.lowercaseString;
            AVFileType type = [ext isEqualToString:@"mp4"] ? AVFileTypeMPEG4
                            : [ext isEqualToString:@"m4v"] ? AVFileTypeAppleM4V
                            : AVFileTypeQuickTimeMovie;
            [[NSFileManager defaultManager] removeItemAtPath:file error:nil];

            NSError* error = nil;
            writer_ = [[AVAssetWriter alloc] initWithURL:[NSURL fileURLWithPath:file] fileType:type error:&error];
            if (!writer_) {
                NSLog(@"VideoWriter: %@", error);
                finished_ = true;
                return false;
            }

            AVVideoCodecType codec = codec_ == Codec::HEVC ? AVVideoCodecTypeHEVC
                                   : codec_ == Codec::ProRes422 ? AVVideoCodecTypeAppleProRes422
                                   : codec_ == Codec::ProRes4444 ? AVVideoCodecTypeAppleProRes4444
                                   : AVVideoCodecTypeH264;
            NSMutableDictionary* settings = [@{
                AVVideoCodecKey : codec,
                AVVideoWidthKey : @(width_),
                AVVideoHeightKey : @(height_),
                // Untagged, the encoder and a later decoder can pick different YUV matrices and
                // every color comes back shifted (black read as R 11, G 8). Rec.709 = sRGB primaries.
                AVVideoColorPropertiesKey : @{
                    AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
                    AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_709_2,
                    AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
                },
            } mutableCopy];
            bool prores = codec_ == Codec::ProRes422 || codec_ == Codec::ProRes4444;
            if (bitrate_mbps_ > 0 && !prores)
                settings[AVVideoCompressionPropertiesKey] = @{ AVVideoAverageBitRateKey : @(bitrate_mbps_ * 1e6) };

            input_ = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:settings];
            input_.expectsMediaDataInRealTime = NO;
            adaptor_ = [AVAssetWriterInputPixelBufferAdaptor
                assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input_
                                           sourcePixelBufferAttributes:@{
                (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
                (id)kCVPixelBufferWidthKey : @(width_),
                (id)kCVPixelBufferHeightKey : @(height_),
            }];
            if (![writer_ canAddInput:input_]) {
                NSLog(@"VideoWriter: can't add a %@ input to %@", codec, type);
                writer_ = nil;
                finished_ = true;
                return false;
            }
            [writer_ addInput:input_];
            if (![writer_ startWriting]) {
                NSLog(@"VideoWriter: %@", writer_.error);
                writer_ = nil;
                finished_ = true;
                return false;
            }
            [writer_ startSessionAtSourceTime:kCMTimeZero];
            return true;
        }
    }

    std::string path_;
    double fps_;
    size_m width_, height_;
    Codec codec_;
    double bitrate_mbps_;
    AVAssetWriter* writer_ = nil;
    AVAssetWriterInput* input_ = nil;
    AVAssetWriterInputPixelBufferAdaptor* adaptor_ = nil;
    size_t frames_ = 0;
    bool finished_ = false;
};
