#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#include "VideoFileInput.h"
#include <print>
#include <vector>
#include <algorithm>
#include <cmath>

struct VideoFileInput::Impl {
    AVURLAsset* asset = nil;
    AVAssetTrack* track = nil;
    AVAssetReader* reader = nil;
    AVAssetReaderTrackOutput* output = nil;
    
    size_t width = 0;
    size_t height = 0;
    
    double fps = 0;
    double duration = 0;
    
    std::vector<CMTime> frame_times;

    // Wraps a decoded CVPixelBuffer as an MTLTexture without copying (read_gpu). A CF type, so ARC
    // doesn't release it: ~Impl does.
    CVMetalTextureCacheRef texture_cache = nullptr;

    // Presentation time of the frame the last read returned; invalid until the first read.
    CMTime current_time = kCMTimeInvalid;
    // Where the video track ends: when the last frame stops being shown.
    CMTime end_time = kCMTimeInvalid;

    ~Impl() {
        if (texture_cache) CFRelease(texture_cache);
    }

    bool open_reader(CMTime start) {
        NSError* error = nil;
        reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
        if (!reader) {
            std::println(stderr, "VideoFileInput: can't create a reader: {}",
                             error.localizedDescription.UTF8String);
            return false;
        }
        reader.timeRange = CMTimeRangeMake(start, kCMTimePositiveInfinity);
        
        
        NSDictionary* settings = @{
            (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
            // IOSurface-backed and Metal-compatible, so read_gpu can wrap them as textures
            (id)kCVPixelBufferMetalCompatibilityKey : @YES,
            (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        };
        
        output = [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:settings];
        output.alwaysCopiesSampleData = NO;
        
        if (![reader canAddOutput:output]) {
            std::println(stderr, "VideoFileInput: can't add the output");
            reader = nil;
            output = nil;
            return false;
        }
        [reader addOutput:output];

        if (![reader startReading]) {
            std::println(stderr, "VideoFileInput: can't start reading: {}",
                         reader.error ? reader.error.localizedDescription.UTF8String : "unknown error");
            reader = nil;
            output = nil;
            return false;
        }
        return true;
    }

    // A reader can't move backwards or jump, so a seek replaces it with one starting at `start`.
    bool seek(CMTime start) {
        [reader cancelReading];
        reader = nil;
        output = nil;
        return open_reader(start);
    }
};

VideoFileInput::~VideoFileInput() = default;

VideoFileInput::VideoFileInput(const std::string& path) {
    impl_ = std::make_unique<Impl>();
    if (CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, GlobalGPUManager.metalDevice, nil, &impl_->texture_cache) != kCVReturnSuccess) {
        std::println(stderr, "VideoFileInput: can't create the Metal texture cache, read_gpu will use the CPU copy");
        impl_->texture_cache = nullptr;
    }
    NSString* path_as_nsstring = [[NSString alloc] initWithBytes:path.data() length:path.length() encoding:NSUTF8StringEncoding];
    NSURL* url = [NSURL fileURLWithPath:path_as_nsstring];
    
    impl_->asset = [[AVURLAsset alloc] initWithURL:url options:nil];
    
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block AVAssetTrack* track = nil;
    __block NSError* load_error = nil;
    [impl_->asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack *>* tracks, NSError* error) {
        track = tracks.firstObject;
        load_error = error;
        dispatch_semaphore_signal(sem);
    }];
    
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    impl_->track = track;
    
    if (!track) {
        const char* reason = load_error ? load_error.localizedDescription.UTF8String
                                        : "the file has no video track";
        std::println(stderr, "VideoFileInput: can't open {}: {}", path, reason);
        return;
    }
    
    [track loadValuesAsynchronouslyForKeys:@[@"naturalSize", @"nominalFrameRate", @"segments", @"timeRange"]
                         completionHandler:^{
        dispatch_semaphore_signal(sem);
    }];
    
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    
    [impl_->asset loadValuesAsynchronouslyForKeys:@[@"duration"]
                                completionHandler:^{
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    
    impl_->width    = (size_t)track.naturalSize.width;
    impl_->height   = (size_t)track.naturalSize.height;
    impl_->fps      = track.nominalFrameRate;
    impl_->duration = CMTimeGetSeconds(impl_->asset.duration);
    impl_->end_time = CMTimeRangeGetEnd(track.timeRange);

    AVSampleCursor* cursor = [track makeSampleCursorWithPresentationTimeStamp:kCMTimeNegativeInfinity];
    if (cursor) {
        do {
            CMTime pts = cursor.presentationTimeStamp;
            for (AVAssetTrackSegment* seg in track.segments) {
                if (seg.empty) continue;
                CMTimeMapping m = seg.timeMapping;
                if (CMTimeRangeContainsTime(m.source, pts)) {
                    impl_->frame_times.push_back(CMTimeMapTimeFromRangeToRange(pts, m.source, m.target));
                    break;
                }
            }
        } while ([cursor stepInPresentationOrderByCount:1] == 1);
    }
    impl_->open_reader(kCMTimeZero);
}

double VideoFileInput::current_frame_time() const {
    return CMTIME_IS_NUMERIC(impl_->current_time) ? CMTimeGetSeconds(impl_->current_time) : 0.0;
}

double VideoFileInput::next_frame_time() const {
    if (!CMTIME_IS_NUMERIC(impl_->current_time)) return 0.0;
    double one_frame_later = current_frame_time() + (impl_->fps > 0 ? 1.0 / impl_->fps : 0.0);
    bool has_end = CMTIME_IS_NUMERIC(impl_->end_time) && CMTimeCompare(impl_->end_time, impl_->current_time) > 0;
    double end = has_end ? CMTimeGetSeconds(impl_->end_time) : one_frame_later;
    
    const std::vector<CMTime>& times = impl_->frame_times;
    if (times.empty()) return std::min(one_frame_later, end);   // no table: estimate, but not past the end
    
    // the current frame's place in the table, then the entry after it
    auto it = std::lower_bound(times.begin(), times.end(), impl_->current_time,
        [](const CMTime& a, const CMTime& b) { return CMTimeCompare(a, b) < 0; });
    if (it != times.end() && it + 1 != times.end()) return CMTimeGetSeconds(*(it + 1));
    return end;   // the last frame stays up until the track ends
}

double VideoFileInput::time() const {
    return next_frame_time() - current_frame_time();
}

size_t VideoFileInput::frame_count() const {
    if (!impl_->frame_times.empty()) {
        return impl_->frame_times.size();
    } else {
        return impl_->duration * impl_->fps;
    }
}

CMTime VideoFileInput::frame_time_map(uint64_t index) {
    if (!impl_->frame_times.empty()) {
        return impl_->frame_times[index];
    } else {
        return CMTimeMakeWithSeconds(index / impl_->fps, 600);
    }
}

// Makes `frame` a packed [height, width, 4] UInt8 matrix ready to be written in place: reuses it
// when it already fits (including a slice of a bigger matrix), else replaces it. Drops its tape.
static void prepare_frame(matrix& frame, size_m height, size_m width) {
    // frame must be a packed [height, width, 4] UInt8 matrix, or the copy writes the wrong bytes
    bool fits = (frame.buffer || frame.tape)
             && frame.type == dtype::UInt8
             && frame.dims == 3
             && frame.shape()[0] == height && frame.shape()[1] == width && frame.shape()[2] == 4
             && frame.strides()[0] == width * 4 && frame.strides()[1] == 4 && frame.strides()[2] == 1;
    if (!fits) {
        // wrong layout setting the correct one
        frame = matrix::withShape({height, width, 4}, dtype::UInt8);
    }
    
    if (frame.tape) {
        if (!frame.buffer) frame.eval();
        frame.releaseTape();
    }
    frame.begin_refcount();
}

// CPU copy of a BGRA pixel buffer into a prepared frame, row by row past any row padding.
static void copy_pixels_cpu(CVPixelBufferRef pixels, matrix& frame) {
    CVPixelBufferLockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
    const uint8_t* baseaddress = (const uint8_t*)CVPixelBufferGetBaseAddress(pixels);
    size_t width = CVPixelBufferGetWidth(pixels);
    size_t height = CVPixelBufferGetHeight(pixels);
    size_t row_bytes = CVPixelBufferGetBytesPerRow(pixels);
    
    if (row_bytes == width * 4) {
        memcpy(frame.buffer, baseaddress, frame.total_size);
    } else {
        uint8_t *dst = (uint8_t*)frame.buffer;
        for (size_t y = 0; y < height; ++y) {
            memcpy(dst + y * width * 4, baseaddress + y * row_bytes, width * 4);
        }
    }
    CVPixelBufferUnlockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
}

bool VideoFileInput::read_cpu(matrix& frame) {
    if (!impl_->reader) return false;
    CMSampleBufferRef sample = [impl_->output copyNextSampleBuffer];
    if (!sample) return false;
    impl_->current_time = CMSampleBufferGetPresentationTimeStamp(sample);
    
    CVImageBufferRef pixels = CMSampleBufferGetImageBuffer(sample);
    prepare_frame(frame, (size_m)CVPixelBufferGetHeight(pixels), (size_m)CVPixelBufferGetWidth(pixels));
    copy_pixels_cpu(pixels, frame);
    
    CFRelease(sample);
    return true;
}

// Same as read_cpu, but the GPU does the copy: the decoded pixel buffer is wrapped as a Metal
// texture through the texture cache (no copy) and blitted into frame's metalBuffer, the way
// CapReader::read_metal does. The blit is only encoded into the thread's command buffer: the
// frame's memory holds the new pixels once that command buffer is committed and has completed.
bool VideoFileInput::read_gpu(matrix& frame) {
    if (!impl_->reader) return false;
    CMSampleBufferRef sample = [impl_->output copyNextSampleBuffer];
    if (!sample) return false;
    impl_->current_time = CMSampleBufferGetPresentationTimeStamp(sample);
    
    CVImageBufferRef pixels = CMSampleBufferGetImageBuffer(sample);
    size_t width = CVPixelBufferGetWidth(pixels);
    size_t height = CVPixelBufferGetHeight(pixels);
    prepare_frame(frame, (size_m)height, (size_m)width);
    
    // The blit writes through frame's MTLBuffer. A frame with only host memory gets a wrapper; a
    // view whose parent's wrapper isn't attached (a slice) can't, so it falls back to the CPU copy.
    if (!frame.metalBuffer && !(frame.flags & NON_OWNERSHIP_FLAG)) frame.buildMetalBuffer();
    CVMetalTextureRef texture_ref = NULL;
    if (!frame.metalBuffer || !impl_->texture_cache ||
        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, impl_->texture_cache, pixels, nil,
                                                  MTLPixelFormatBGRA8Unorm, width, height, 0,
                                                  &texture_ref) != kCVReturnSuccess) {
        copy_pixels_cpu(pixels, frame);
        CFRelease(sample);
        return true;
    }
    
    id<MTLTexture> texture = CVMetalTextureGetTexture(texture_ref);
    // a view writes at its own offset inside the parent's buffer (0 for a frame that owns its memory)
    size_t offset = (uint8_t*)frame.buffer - (uint8_t*)frame.metalBuffer.contents;
    
    GlobalGPUManager.endCommandEncoding();
    id<MTLCommandBuffer> command_buffer = GlobalGPUManager.getCommandBuffer();
    id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
    [blit copyFromTexture:texture
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(width, height, 1)
                 toBuffer:frame.metalBuffer
        destinationOffset:offset
   destinationBytesPerRow:width * 4
 destinationBytesPerImage:width * 4 * height];
    [blit endEncoding];
    
    // Not committed here: unlike a camera, the reader doesn't overwrite the frame behind our back,
    // so the blit can wait in the thread's command buffer for the next commit, with the GPU work
    // that uses the frame. The texture and the sample must live until the GPU has run it.
    [command_buffer addCompletedHandler:^(id<MTLCommandBuffer>) {
        CFRelease(texture_ref);
        CFRelease(sample);
    }];
    return true;
}

bool VideoFileInput::seek_time(double seconds) {
    if (!impl_->track) return false;
    // no frame table (the cursor wasn't available): fall back to the nominal frame rate
    if (impl_->frame_times.empty()) return seek_frame((int64_t)std::floor(seconds * impl_->fps));
    seconds = std::clamp<double>(seconds, 0, impl_->duration);

    size_t l = 0;
    size_t r = impl_->frame_times.size()-1;
    
    while (l < r) {
        size_t m = l + (r - l + 1) / 2;
        if (CMTimeGetSeconds(impl_->frame_times[m]) <= seconds)
            l = m;
        else
            r = m-1;
    }
    
    return impl_->seek(impl_->frame_times[l]);
}

bool VideoFileInput::seek_frame(int64_t index) {
    if (!impl_->track) return false;
    int64_t total_frames = frame_count();
    if (total_frames == 0) return false;   // clamp(index, 0, -1) would be undefined
    if (index < 0) index += total_frames;
    index = std::clamp<int64_t>(index, 0, total_frames-1);

    return impl_->seek(frame_time_map(index));
}
