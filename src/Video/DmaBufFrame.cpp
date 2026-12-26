#include "Video/DmaBufFrame.hpp"

#include <gst/allocators/gstdmabuf.h>
#include <fcntl.h>
#include <unistd.h>

#ifdef WP_VIDEO_HAS_VA
#include <gst/va/gstvaallocator.h>
#include <gst/va/gstvadisplay.h>
#include <va/va_drmcommon.h>
#endif

namespace wallpaper::video {

DmaBufFrame::DmaBufFrame(const FrameFormat& format, GstBuffer* buffer) {
    if (!buffer || !gst_buffer_n_memory(buffer)) return;
    auto* memory = gst_buffer_peek_memory(buffer, 0);
    if (gst_is_dmabuf_memory(memory)) {
        if (!format.drm_fourcc_ || gst_buffer_n_memory(buffer) != 1) return;

        // VideoMeta describes the plane relative to the buffer, which can
        // itself be a subrange of the allocator's DMA-BUF.
        const auto& info = format.info();
        const auto* meta = gst_buffer_get_video_meta(buffer);
        const auto pitch = meta ? meta->stride[0] : GST_VIDEO_INFO_PLANE_STRIDE(&info, 0);
        if (pitch <= 0 || (meta && meta->n_planes != 1)) return;
        gsize start, allocation;
        gst_memory_get_sizes(memory, &start, &allocation);
        size = allocation;
        width = GST_VIDEO_INFO_WIDTH(&info);
        height = GST_VIDEO_INFO_HEIGHT(&info);
        fourcc = format.drm_fourcc_;
        modifier = format.drm_modifier_;
        offset = start + (meta ? meta->offset[0] : GST_VIDEO_INFO_PLANE_OFFSET(&info, 0));
        stride = pitch;
        // GStreamer owns this fd. VA export below already gives us one
        // that can be transferred directly to Vulkan.
        fd = fcntl(gst_dmabuf_memory_get_fd(memory), F_DUPFD_CLOEXEC, 0);
        return;
    }

#ifdef WP_VIDEO_HAS_VA
    if (!gst_memory_is_type(memory, GST_ALLOCATOR_VASURFACE)) return;
    GstVaDisplay* display = gst_va_memory_peek_display(memory);
    VASurfaceID surface = gst_va_memory_get_surface(memory);
    if (!display) display = gst_va_buffer_peek_display(buffer);
    if (surface == VA_INVALID_SURFACE) surface = gst_va_buffer_get_surface(buffer);
    if (!display || surface == VA_INVALID_SURFACE) return;
    auto va = gst_va_display_get_va_dpy(display);
    if (!va) return;

    // Exporting a VA surface does not wait for decoding or postprocessing.
    const auto sync = vaSyncSurface(va, surface);
    if (sync != VA_STATUS_SUCCESS) {
        g_warning("vaSyncSurface failed: %s", vaErrorStr(sync));
        return;
    }

    VADRMPRIMESurfaceDescriptor desc {};
    const auto status = vaExportSurfaceHandle(
        va, surface, VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
        VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_COMPOSED_LAYERS, &desc);
    if (status != VA_STATUS_SUCCESS) {
        g_warning("vaExportSurfaceHandle failed: %s", vaErrorStr(status));
        return;
    }

    const auto& layer = desc.layers[0];
    if (desc.num_layers == 1 && layer.num_planes == 1 &&
        layer.object_index[0] < desc.num_objects) {
        auto& object = desc.objects[layer.object_index[0]];
        width = desc.width;
        height = desc.height;
        fourcc = layer.drm_format;
        modifier = object.drm_format_modifier;
        size = object.size;
        offset = layer.offset[0];
        stride = layer.pitch[0];
        fd = object.fd;
        object.fd = -1;
    }
    for (uint32_t i = 0; i < desc.num_objects; ++i)
        if (desc.objects[i].fd >= 0) close(desc.objects[i].fd);
#endif
}

DmaBufFrame::~DmaBufFrame() {
    if (fd >= 0) close(fd);
}

} // namespace wallpaper::video
