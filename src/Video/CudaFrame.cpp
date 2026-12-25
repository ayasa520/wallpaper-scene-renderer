#include "Video/CudaFrame.hpp"

#include <cstdio>
#include <cstring>

// GStreamer's CUDA headers include the full CUDA SDK. The loader also
// exposes these functions on distributions shipping only nv-codec-headers.
extern "C" {
gboolean gst_cuda_load_library(void);
CUresult CUDAAPI CuInit(unsigned int flags);
CUresult CUDAAPI CuDeviceGetCount(int* count);
CUresult CUDAAPI CuDeviceGet(CUdevice* device, int ordinal);
#if GST_CHECK_VERSION(1, 28, 0)
CUresult CUDAAPI CuDeviceGetUuid(CUuuid* uuid, CUdevice device);
#else
CUresult CUDAAPI CuDeviceGetAttribute(int* value, CUdevice_attribute attribute, CUdevice device);
#endif

typedef struct _GstCudaMemory GstCudaMemory;
typedef struct _GstCudaStream GstCudaStream;
gboolean gst_is_cuda_memory(GstMemory* mem);
GstCudaStream* gst_cuda_memory_get_stream(GstCudaMemory* mem);
CUstream gst_cuda_stream_get_handle(GstCudaStream* stream);

CUresult CUDAAPI CuGetErrorName(CUresult error, const char** name);
CUresult CUDAAPI CuModuleLoadData(CUmodule* module, const void* image);
CUresult CUDAAPI CuModuleUnload(CUmodule module);
CUresult CUDAAPI CuModuleGetFunction(CUfunction* function, CUmodule module, const char* name);
CUresult CUDAAPI CuLaunchKernel(CUfunction function,
                                unsigned grid_x, unsigned grid_y, unsigned grid_z,
                                unsigned block_x, unsigned block_y, unsigned block_z,
                                unsigned shared_bytes, CUstream stream, void** params, void** extra);
CUresult CUDAAPI CuStreamSynchronize(CUstream stream);
CUresult CUDAAPI CuCtxSynchronize(void);
}

namespace wallpaper::video {

int CudaDevice(const Device& device) {
    // Avoid initializing CUDA for another vendor's Vulkan device. The UUID
    // or PCI match below still decides which adapter can share the memory.
    constexpr uint32_t NvidiaVendorId = 0x10de;
    if (device.vendor_id != NvidiaVendorId) return -1;
    if (!gst_cuda_load_library() || CuInit(0) != CUDA_SUCCESS) return -1;
    int count = 0;
    if (CuDeviceGetCount(&count) != CUDA_SUCCESS) return -1;

#if GST_CHECK_VERSION(1, 28, 0)
    if (device.uuid.size() != sizeof(CUuuid)) return -1;
#else
    // Older GStreamer CUDA loaders lack CuDeviceGetUuid. Resolve the selected
    // DRM node by PCI identity, never by enumeration order.
    if (!device.render_node || !*device.render_node) return -1;
    g_autofree char* node = g_path_get_basename(device.render_node);
    g_autofree char* path = g_build_filename("/sys/class/drm", node, "device", nullptr);
    g_autofree char* link = g_file_read_link(path, nullptr);
    if (!link) return -1;
    g_autofree char* pci = g_path_get_basename(link);
    unsigned int domain, bus, slot, function;
    if (std::sscanf(pci, "%x:%x:%x.%x", &domain, &bus, &slot, &function) != 4) return -1;
#endif

    for (int ordinal = 0; ordinal < count; ++ordinal) {
        CUdevice gpu;
        if (CuDeviceGet(&gpu, ordinal) != CUDA_SUCCESS) continue;
#if GST_CHECK_VERSION(1, 28, 0)
        CUuuid uuid;
        if (CuDeviceGetUuid(&uuid, gpu) == CUDA_SUCCESS &&
            std::memcmp(&uuid, device.uuid.data(), sizeof(uuid)) == 0)
            return ordinal;
#else
        auto matches = [gpu](CUdevice_attribute attribute, unsigned int expected) {
            int value = 0;
            return CuDeviceGetAttribute(&value, attribute, gpu) == CUDA_SUCCESS &&
                   static_cast<unsigned int>(value) == expected;
        };
        if (matches(CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, domain) &&
            matches(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, bus) &&
            matches(CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, slot))
            return ordinal;
#endif
    }
    return -1;
}

bool MatchesCudaDevice(GObject* object, int expected) {
    if (!object || expected < 0 ||
        !g_object_class_find_property(G_OBJECT_GET_CLASS(object), "cuda-device-id")) return false;
    guint id = G_MAXUINT;
    g_object_get(object, "cuda-device-id", &id, nullptr);
    return id == static_cast<guint>(expected);
}

const char* CudaErrorName(CUresult result) {
    const char* name = nullptr;
    return CuGetErrorName(result, &name) == CUDA_SUCCESS && name ? name : "unknown";
}

CudaFrame::CudaFrame(const GstVideoInfo& info, GstBuffer* buffer) {
    const auto format = GST_VIDEO_INFO_FORMAT(&info);
    if (format != GST_VIDEO_FORMAT_NV12 && format != GST_VIDEO_FORMAT_P010_10LE) return;
    if (!gst_buffer_n_memory(buffer)) return;
    auto* memory = gst_buffer_peek_memory(buffer, 0);
    if (!gst_is_cuda_memory(memory)) return;

    // The public GstCudaMemory prefix is GstMemory followed by the owning
    // GstCudaContext pointer. Read only this field, without aliasing the object.
    struct MemoryHeader {
        GstMemory memory;
        GstCudaContext* context;
    } header;
    std::memcpy(&header, memory, sizeof(header));
    auto* owner = header.context;
    if (!owner) return;
    constexpr auto read_cuda = static_cast<GstMapFlags>(GST_MAP_READ | (GST_MAP_FLAG_LAST << 1));
    if (!gst_video_frame_map(&frame_, &info, buffer, read_cuda)) return;
    if (!gst_cuda_context_push(owner)) {
        gst_video_frame_unmap(&frame_);
        return;
    }
    context = owner;
    auto* gst_stream = gst_cuda_memory_get_stream(reinterpret_cast<GstCudaMemory*>(memory));
    stream = gst_stream ? gst_cuda_stream_get_handle(gst_stream) : nullptr;

    // P010 stores the most significant eight bits in the high byte of
    // each little-endian component. Both formats report byte pitches.
    sample_bytes = format == GST_VIDEO_FORMAT_P010_10LE ? 2u : 1u;
    y = reinterpret_cast<CUdeviceptr>(GST_VIDEO_FRAME_PLANE_DATA(&frame_, 0)) + sample_bytes - 1;
    uv = reinterpret_cast<CUdeviceptr>(GST_VIDEO_FRAME_PLANE_DATA(&frame_, 1)) + sample_bytes - 1;
    y_pitch = GST_VIDEO_FRAME_PLANE_STRIDE(&frame_, 0);
    uv_pitch = GST_VIDEO_FRAME_PLANE_STRIDE(&frame_, 1);
}

CudaFrame::~CudaFrame() {
    if (!context) return;
    CUcontext popped {};
    gst_cuda_context_pop(&popped);
    gst_video_frame_unmap(&frame_);
}

bool CudaFrame::matches(const GstCudaContext* owner, int device) const {
    return owner ? owner == context : MatchesCudaDevice(G_OBJECT(context), device);
}

CUresult CudaFrame::synchronize() const {
    return stream ? CuStreamSynchronize(stream) : CuCtxSynchronize();
}

CUresult CudaKernel::launch(const CudaFrame& frame, unsigned width, unsigned height, void** params) {
    if (!function_) {
        CUresult result = CuModuleLoadData(&module_, ptx_);
        if (result != CUDA_SUCCESS) return result;
        result = CuModuleGetFunction(&function_, module_, name_);
        if (result != CUDA_SUCCESS) {
            CuModuleUnload(module_);
            module_ = nullptr;
            return result;
        }
        context_ = static_cast<GstCudaContext*>(gst_object_ref(frame.context));
    }
    return CuLaunchKernel(function_, (width + 15u) / 16u, (height + 15u) / 16u, 1,
                          16, 16, 1, 0, frame.stream, params, nullptr);
}

void CudaKernel::reset() {
    if (!context_) return;
    if (gst_cuda_context_push(context_)) {
        CuModuleUnload(module_);
        CUcontext popped {};
        gst_cuda_context_pop(&popped);
    }
    gst_clear_object(&context_);
    module_ = nullptr;
    function_ = nullptr;
}

} // namespace wallpaper::video
