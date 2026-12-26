#pragma once

#include "Video/Decode.hpp"

#include <ffnvcodec/dynlink_cuda.h>

extern "C" {
typedef struct _GstCudaContext GstCudaContext;
gboolean gst_cuda_context_push(GstCudaContext* ctx);
gboolean gst_cuda_context_pop(CUcontext* cuda_ctx);
GstContext* gst_context_new_cuda_context(GstCudaContext* cuda_ctx);
}

namespace wallpaper::video {

int CudaDevice(const Device& device);
bool MatchesCudaDevice(GObject* object, int expected);
const char* CudaErrorName(CUresult result);

// A mapped NV12/P010 sample keeps the decoder context current until it is
// released. Kernel launches and external semaphore operations use its stream.
class CudaFrame {
public:
    CudaFrame(const GstVideoInfo& info, GstBuffer* buffer);
    ~CudaFrame();
    CudaFrame(const CudaFrame&) = delete;
    CudaFrame& operator=(const CudaFrame&) = delete;

    explicit operator bool() const { return context != nullptr; }
    bool matches(const GstCudaContext* owner, int device) const;
    CUresult synchronize() const;

    GstCudaContext* context {};
    CUstream stream {};
    CUdeviceptr y {}, uv {};
    int y_pitch {}, uv_pitch {};
    unsigned sample_bytes {};

private:
    GstVideoFrame frame_;
};

// One compiled conversion module per renderer or scene texture. The owning
// context outlives the decoder pipeline, including across loop restarts.
class CudaKernel {
public:
    CudaKernel(const char* ptx, const char* name) : ptx_(ptx), name_(name) {}
    ~CudaKernel() { reset(); }
    CudaKernel(const CudaKernel&) = delete;
    CudaKernel& operator=(const CudaKernel&) = delete;

    CUresult launch(const CudaFrame& frame, unsigned width, unsigned height, void** params);
    GstCudaContext* context() const { return context_; }
    void reset();

private:
    const char* ptx_;
    const char* name_;
    GstCudaContext* context_ {};
    CUmodule module_ {};
    CUfunction function_ {};
};

} // namespace wallpaper::video
