#include <ffnvcodec/dynlink_cuda.h>
#include <gst/video/video.h>
#include <stddef.h>
#include <string.h>

/* The full GStreamer CUDA headers require the CUDA SDK. Only the public
 * memory prefix and stream accessors are needed with nv-codec-headers. */
typedef struct _GstCudaContext GstCudaContext;
typedef struct _GstCudaStream GstCudaStream;
typedef struct _GstCudaMemory GstCudaMemory;
gboolean gst_is_cuda_memory(GstMemory* memory);
GstCudaStream* gst_cuda_memory_get_stream(GstCudaMemory* memory);
CUstream gst_cuda_stream_get_handle(GstCudaStream* stream);

GstCudaContext* wp_video_map_cuda_frame(GstVideoFrame* frame, const GstVideoInfo* info,
                                        GstBuffer* buffer, CUstream* stream) {
    if (!gst_buffer_n_memory(buffer)) return NULL;
    GstMemory* memory = gst_buffer_peek_memory(buffer, 0);
    if (!gst_is_cuda_memory(memory)) return NULL;

    struct MemoryPrefix {
        GstMemory memory;
        GstCudaContext* context;
    };
    GstCudaContext* owner;
    memcpy(&owner, (const guint8*)memory + offsetof(struct MemoryPrefix, context), sizeof(owner));

    /* GST_MAP_CUDA extends GstMapFlags beyond its C++ enum range. Combine
     * the extension bit with GST_MAP_READ on the C side of the API. */
    const GstMapFlags flags = GST_MAP_READ | (GST_MAP_FLAG_LAST << 1);
    if (!owner || !gst_video_frame_map(frame, info, buffer, flags)) return NULL;
    GstCudaStream* cuda_stream = gst_cuda_memory_get_stream((GstCudaMemory*)memory);
    *stream = cuda_stream ? gst_cuda_stream_get_handle(cuda_stream) : NULL;
    return owner;
}
