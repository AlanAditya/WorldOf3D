#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#include "CamReader.h"
#include <atomic>
#include <mutex>
#include <print>

// The newest frame and depth map, written by the capture queue and taken by the reads.
struct CamLatest {
    struct Slot {
        CVPixelBufferRef buffer = nullptr;
        CMTime time = kCMTimeInvalid;
    };
    std::mutex lock;
    Slot pixels, depth;
    CameraIntrinsics intrinsics {};
    std::atomic<bool> disparity {false};

    ~CamLatest() {
        if (pixels.buffer) CVPixelBufferRelease(pixels.buffer);
        if (depth.buffer) CVPixelBufferRelease(depth.buffer);
    }

    void put(Slot& slot, CVPixelBufferRef buffer, CMTime time) {
        CVPixelBufferRetain(buffer);
        std::lock_guard<std::mutex> guard(lock);
        if (slot.buffer) CVPixelBufferRelease(slot.buffer);
        slot = {buffer, time};
    }

    // Retained for the caller, or null if nothing has arrived.
    CVPixelBufferRef take(const Slot& slot, CMTime& time, CameraIntrinsics* out_intrinsics) {
        std::lock_guard<std::mutex> guard(lock);
        if (!slot.buffer) return nullptr;
        time = slot.time;
        if (out_intrinsics) *out_intrinsics = intrinsics;
        return CVPixelBufferRetain(slot.buffer);
    }
};

@interface CamReaderDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate
#if TARGET_OS_IPHONE
                                        , AVCaptureDepthDataOutputDelegate
#endif
                                        >
- (instancetype)initWithLatest:(CamLatest*)latest;
@end

@implementation CamReaderDelegate {
    CamLatest* _latest;
}

- (instancetype)initWithLatest:(CamLatest*)latest {
    self = [super init];
    _latest = latest;
    return self;
}

- (void)captureOutput:(AVCaptureOutput*)output didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection*)connection {
    if (CVImageBufferRef image = CMSampleBufferGetImageBuffer(sampleBuffer))
        _latest->put(_latest->pixels, image, CMSampleBufferGetPresentationTimeStamp(sampleBuffer));
}

#if TARGET_OS_IPHONE
- (void)depthDataOutput:(AVCaptureDepthDataOutput*)output didOutputDepthData:(AVDepthData*)depthData
              timestamp:(CMTime)timestamp connection:(AVCaptureConnection*)connection {
    OSType wanted = _latest->disparity ? kCVPixelFormatType_DisparityFloat16 : kCVPixelFormatType_DepthFloat16;
    if (depthData.depthDataType != wanted) depthData = [depthData depthDataByConvertingToDepthDataType:wanted];
    // Calibration before the map, so a read never pairs this map with an older calibration.
    if (AVCameraCalibrationData* calibration = depthData.cameraCalibrationData) {
        std::lock_guard<std::mutex> guard(_latest->lock);
        _latest->intrinsics.intrinsicMatrix = calibration.intrinsicMatrix;
        _latest->intrinsics.referenceWidth = calibration.intrinsicMatrixReferenceDimensions.width;
        _latest->intrinsics.referenceHeight = calibration.intrinsicMatrixReferenceDimensions.height;
    }
    _latest->put(_latest->depth, depthData.depthDataMap, timestamp);
}
#endif

@end

struct CamReader::Impl {
    CamLatest latest;
    CamReaderDelegate* delegate = nil;
    dispatch_queue_t queue = nil;
    AVCaptureDevice* device = nil;
    AVCaptureDeviceInput* input = nil;
    AVCaptureSession* session = nil;
    AVCaptureVideoDataOutput* video_output = nil;
#if TARGET_OS_IPHONE
    AVCaptureDepthDataOutput* depth_output = nil;
#endif
    CVMetalTextureCacheRef texture_cache = nullptr;   // CF type: released by hand
    CMTime frame_time = kCMTimeInvalid, depth_time = kCMTimeInvalid;

    ~Impl() {
        [session stopRunning];
        [video_output setSampleBufferDelegate:nil queue:nil];
#if TARGET_OS_IPHONE
        [depth_output setDelegate:nil callbackQueue:nil];
#endif
        if (queue) dispatch_sync(queue, ^{});   // let a running callback finish before `latest` goes
        if (texture_cache) CFRelease(texture_cache);
    }
};

// Without permission the session runs but never delivers a frame, and a command-line tool gets no
// prompt of its own, so ask.
static bool camera_allowed() {
    AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
    if (status == AVAuthorizationStatusNotDetermined) {
        dispatch_semaphore_t answered = dispatch_semaphore_create(0);
        __block BOOL granted = NO;
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL ok) {
            granted = ok;
            dispatch_semaphore_signal(answered);
        }];
        dispatch_semaphore_wait(answered, DISPATCH_TIME_FOREVER);
        status = granted ? AVAuthorizationStatusAuthorized : AVAuthorizationStatusDenied;
    }
    if (status == AVAuthorizationStatusAuthorized) return true;
    std::println(stderr, "CamReader: camera access {} (System Settings > Privacy & Security > Camera)",
                 status == AVAuthorizationStatusRestricted ? "is restricted" : "was denied");
    return false;
}

CamReader::~CamReader() = default;

CamReader::CamReader(int camera, bool disparity) {
    impl_ = std::make_unique<Impl>();
    Impl& im = *impl_;
    im.latest.disparity = disparity;

    if (CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, GlobalGPUManager.metalDevice, nil, &im.texture_cache) != kCVReturnSuccess) {
        std::println(stderr, "CamReader: no Metal texture cache, read_metal will copy on the CPU");
        im.texture_cache = nullptr;
    }

#if TARGET_OS_IPHONE
    (void)camera;
    im.device = [AVCaptureDevice defaultDeviceWithDeviceType:AVCaptureDeviceTypeBuiltInLiDARDepthCamera
                                                   mediaType:AVMediaTypeVideo
                                                    position:AVCaptureDevicePositionBack];
#else
    im.device = [AVCaptureDevice defaultDeviceWithDeviceType:camera == 0 ? AVCaptureDeviceTypeBuiltInWideAngleCamera
                                                                         : AVCaptureDeviceTypeExternal
                                                   mediaType:AVMediaTypeVideo
                                                    position:AVCaptureDevicePositionUnspecified];
#endif
    if (!im.device) {
        std::println(stderr, "CamReader: no camera {} found", camera);
        return;
    }
    if (!camera_allowed()) return;

    NSError* error = nil;
    im.input = [[AVCaptureDeviceInput alloc] initWithDevice:im.device error:&error];
    if (!im.input) {
        std::println(stderr, "CamReader: can't open the camera: {}",
                     error ? error.localizedDescription.UTF8String : "unknown error");
        return;
    }

    im.queue = dispatch_queue_create("CamReader", DISPATCH_QUEUE_SERIAL);
    im.delegate = [[CamReaderDelegate alloc] initWithLatest:&im.latest];
    im.video_output = [[AVCaptureVideoDataOutput alloc] init];
    [im.video_output setSampleBufferDelegate:im.delegate queue:im.queue];
    im.video_output.alwaysDiscardsLateVideoFrames = YES;
    NSMutableDictionary* settings = [@{ (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA) } mutableCopy];
    im.session = [[AVCaptureSession alloc] init];

#if !TARGET_OS_IPHONE
    // Frames at the active format's size, as CapReader did.
    CMVideoDimensions size = CMVideoFormatDescriptionGetDimensions(im.device.activeFormat.formatDescription);
    if (size.width > 0 && size.height > 0) {
        settings[(id)kCVPixelBufferWidthKey] = @(size.width);
        settings[(id)kCVPixelBufferHeightKey] = @(size.height);
    }
    im.video_output.videoSettings = settings;
    im.session.sessionPreset = AVCaptureSessionPresetMedium;
    if ([im.session canAddInput:im.input]) [im.session addInput:im.input];
    if ([im.session canAddOutput:im.video_output]) [im.session addOutput:im.video_output];
#else
    [im.session beginConfiguration];
    im.session.sessionPreset = AVCaptureSessionPresetInputPriority;
    if ([im.session canAddInput:im.input]) [im.session addInput:im.input];   // before setting the format

    // A 1920-wide format with depth, and its depth format of the requested type: [0] is typically
    // disparity, so pick by subtype.
    AVCaptureDeviceFormat* video_format = nil;
    AVCaptureDeviceFormat* depth_format = nil;
    OSType wanted = disparity ? kCVPixelFormatType_DisparityFloat16 : kCVPixelFormatType_DepthFloat16;
    for (AVCaptureDeviceFormat* format in im.device.formats) {
        NSArray<AVCaptureDeviceFormat*>* depth_formats = format.supportedDepthDataFormats;
        if (depth_formats.count == 0 || CMVideoFormatDescriptionGetDimensions(format.formatDescription).width != 1920)
            continue;
        video_format = format;
        depth_format = depth_formats[0];
        for (AVCaptureDeviceFormat* candidate in depth_formats) {
            if (CMFormatDescriptionGetMediaSubType(candidate.formatDescription) == wanted) {
                depth_format = candidate;
                break;
            }
        }
        break;
    }
    if (video_format && [im.device lockForConfiguration:nil]) {
        im.device.activeFormat = video_format;
        im.device.activeDepthDataFormat = depth_format;
        im.device.activeVideoMinFrameDuration = CMTimeMake(1, 30);
        im.device.activeVideoMaxFrameDuration = CMTimeMake(1, 30);
        [im.device unlockForConfiguration];
    } else {
        std::println(stderr, "CamReader: no 1920-wide video + depth format found");
    }

    im.video_output.videoSettings = settings;
    if ([im.session canAddOutput:im.video_output]) [im.session addOutput:im.video_output];

    im.depth_output = [[AVCaptureDepthDataOutput alloc] init];
    [im.depth_output setDelegate:im.delegate callbackQueue:im.queue];
    im.depth_output.alwaysDiscardsLateDepthData = YES;
    im.depth_output.filteringEnabled = YES;
    if ([im.session canAddOutput:im.depth_output]) {
        [im.session addOutput:im.depth_output];
        AVCaptureConnection* depth_connection = [im.depth_output connectionWithMediaType:AVMediaTypeDepthData];
        depth_connection.enabled = YES;
        if ([depth_connection isVideoRotationAngleSupported:90]) depth_connection.videoRotationAngle = 90;   // portrait
        AVCaptureConnection* video_connection = [im.video_output connectionWithMediaType:AVMediaTypeVideo];
        if ([video_connection isVideoRotationAngleSupported:90]) video_connection.videoRotationAngle = 90;
    } else {
        std::println(stderr, "CamReader: can't add the depth output");
    }
    [im.session commitConfiguration];
#endif
    [im.session startRunning];
}

bool CamReader::is_open() const { return impl_->session != nil; }
void CamReader::start() { [impl_->session startRunning]; }
void CamReader::stop() { [impl_->session stopRunning]; }

void CamReader::set_disparity(bool disparity) { impl_->latest.disparity = disparity; }
bool CamReader::disparity() const { return impl_->latest.disparity; }

CameraIntrinsics CamReader::intrinsics() const {
    std::lock_guard<std::mutex> guard(impl_->latest.lock);
    return impl_->latest.intrinsics;
}

static double seconds(CMTime t) { return CMTIME_IS_NUMERIC(t) ? CMTimeGetSeconds(t) : 0.0; }
double CamReader::current_frame_time() const { return seconds(impl_->frame_time); }
double CamReader::current_depth_time() const { return seconds(impl_->depth_time); }
double CamReader::latest_frame_time() const {
    std::lock_guard<std::mutex> guard(impl_->latest.lock);
    return seconds(impl_->latest.pixels.time);
}

// How a buffer lands in a matrix: colour [H, W, 4] UInt8 BGRA, depth [H, W] Float16.
struct Layout {
    bool depth;
    dtype type;
    size_t pixel_bytes;
    MTLPixelFormat texture_format;
};
static const Layout kColour{false, dtype::UInt8, 4, MTLPixelFormatBGRA8Unorm};
static const Layout kDepth{true, dtype::Float16, 2, MTLPixelFormatR16Float};

// Makes `frame` a packed matrix of that shape, reusing it when it fits (a slice of a bigger matrix
// too), and drops its tape.
static void prepare_frame(matrix& frame, size_m height, size_m width, const Layout& layout) {
    const size_m channels = layout.depth ? 1 : 4;
    bool fits = (frame.buffer || frame.tape) && frame.type == layout.type && frame.dims == (layout.depth ? 2u : 3u) &&
                frame.shape()[0] == height && frame.shape()[1] == width &&
                frame.strides()[0] == width * channels && frame.strides()[1] == channels &&
                (layout.depth || (frame.shape()[2] == 4 && frame.strides()[2] == 1));
    if (!fits) frame = layout.depth ? matrix::withShape({height, width}, layout.type)
                                    : matrix::withShape({height, width, 4}, layout.type);
    if (frame.tape) {
        if (!frame.buffer) frame.eval();
        frame.releaseTape();
    }
    frame.begin_refcount();
}

static void copy_rows_cpu(CVPixelBufferRef pixels, matrix& frame, size_t row_bytes) {
    CVPixelBufferLockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
    const uint8_t* src = (const uint8_t*)CVPixelBufferGetBaseAddress(pixels);
    const size_t src_row_bytes = CVPixelBufferGetBytesPerRow(pixels), height = CVPixelBufferGetHeight(pixels);
    uint8_t* dst = (uint8_t*)frame.buffer;
    if (src_row_bytes == row_bytes) memcpy(dst, src, row_bytes * height);
    else for (size_t y = 0; y < height; ++y) memcpy(dst + y * row_bytes, src + y * src_row_bytes, row_bytes);
    CVPixelBufferUnlockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
}

// Wraps the buffer as a texture (no copy), blits it into frame's MTLBuffer, commits and waits.
// False when it can't (no wrapper on a slice, texture creation failed): copy on the CPU instead.
static bool copy_rows_gpu(CVMetalTextureCacheRef cache, CVPixelBufferRef pixels, MTLPixelFormat format,
                          size_t row_bytes, matrix& frame) {
    if (!frame.metalBuffer && !(frame.flags & NON_OWNERSHIP_FLAG)) frame.buildMetalBuffer();
    if (!frame.metalBuffer) return false;

    const size_t width = CVPixelBufferGetWidth(pixels), height = CVPixelBufferGetHeight(pixels);
    CVMetalTextureRef texture_ref = NULL;
    if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pixels, nil, format,
                                                  width, height, 0, &texture_ref) != kCVReturnSuccess)
        return false;

    GlobalGPUManager.endCommandEncoding();
    id<MTLBlitCommandEncoder> blit = [GlobalGPUManager.getCommandBuffer() blitCommandEncoder];
    [blit copyFromTexture:CVMetalTextureGetTexture(texture_ref)
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(width, height, 1)
                 toBuffer:frame.metalBuffer
        destinationOffset:(uint8_t*)frame.buffer - (uint8_t*)frame.metalBuffer.contents   // a view's offset
   destinationBytesPerRow:row_bytes
 destinationBytesPerImage:row_bytes * height];
    [blit endEncoding];
    GlobalGPUManager.commitCommandBuffer();

    CFRelease(texture_ref);
    CVMetalTextureCacheFlush(cache, 0);
    return true;
}

// The newest buffer of `slot` into `out`, on the GPU when `cache` is given. False if none has
// arrived or its format is unexpected; `time` is only updated on success.
static bool read_slot(CamLatest& latest, const CamLatest::Slot& slot, const Layout& layout,
                      CVMetalTextureCacheRef cache, matrix& out, CMTime& time, CameraIntrinsics* intrinsics) {
    CMTime t;
    CVPixelBufferRef buffer = latest.take(slot, t, intrinsics);
    if (!buffer) return false;
    const OSType format = CVPixelBufferGetPixelFormatType(buffer);
    const bool expected = layout.depth ? format == kCVPixelFormatType_DepthFloat16 || format == kCVPixelFormatType_DisparityFloat16
                                       : format == kCVPixelFormatType_32BGRA;
    if (!expected) {
        std::println(stderr, "CamReader: unexpected pixel format 0x{:08X}", (uint32_t)format);
        CVPixelBufferRelease(buffer);
        return false;
    }
    const size_m height = (size_m)CVPixelBufferGetHeight(buffer), width = (size_m)CVPixelBufferGetWidth(buffer);
    prepare_frame(out, height, width, layout);
    const size_t row_bytes = width * layout.pixel_bytes;
    if (!cache || !copy_rows_gpu(cache, buffer, layout.texture_format, row_bytes, out))
        copy_rows_cpu(buffer, out, row_bytes);
    CVPixelBufferRelease(buffer);
    time = t;
    return true;
}

bool CamReader::read_cpu(matrix& frame) {
    return read_slot(impl_->latest, impl_->latest.pixels, kColour, nullptr, frame, impl_->frame_time, nullptr);
}
bool CamReader::read_metal(matrix& frame) {
    return read_slot(impl_->latest, impl_->latest.pixels, kColour, impl_->texture_cache, frame, impl_->frame_time, nullptr);
}
bool CamReader::read_depth_cpu(matrix& depth, CameraIntrinsics* intrinsics) {
    return read_slot(impl_->latest, impl_->latest.depth, kDepth, nullptr, depth, impl_->depth_time, intrinsics);
}
bool CamReader::read_depth_metal(matrix& depth, CameraIntrinsics* intrinsics) {
    return read_slot(impl_->latest, impl_->latest.depth, kDepth, impl_->texture_cache, depth, impl_->depth_time, intrinsics);
}
