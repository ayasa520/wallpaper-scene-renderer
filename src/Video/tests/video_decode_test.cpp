#include "Video/Decode.hpp"
#include "Video/DmaBufFrame.hpp"

#include <drm_fourcc.h>
#include <gst/allocators/gstdmabuf.h>
#include <sys/mman.h>
#include <fcntl.h>

#include <array>

using namespace wallpaper::video;

namespace {

void SelectSoftware() {
    const Device device {};
    g_autoptr(GstCaps) input = gst_caps_from_string(
        "video/x-vp9,width=320,height=180,profile=(string)0,alignment=super-frame");
    g_autoptr(GstCaps) original = gst_caps_copy(input);
    g_autoptr(GstElementFactory) vp9 = gst_element_factory_find("vp9dec");
    const guint rank = vp9 ? gst_plugin_feature_get_rank(GST_PLUGIN_FEATURE(vp9)) : 0;
    auto plan = SelectDecoders(input, device);
    g_assert_true(gst_caps_is_equal(input, original));
    if (vp9)
        g_assert_cmpuint(gst_plugin_feature_get_rank(GST_PLUGIN_FEATURE(vp9)), ==, rank);
    if (!plan) {
        g_assert_cmpuint(rank, <, GST_RANK_MARGINAL);
        g_test_skip("No VP9 decoder in this GStreamer installation");
        return;
    }

    // A regular VP9 track cannot feed a decoder requiring a second alpha stream.
    gst_caps_set_simple(input, "codec-alpha", G_TYPE_BOOLEAN, FALSE, nullptr);
    size_t count = 0;
    do {
        const auto& decoder = plan.current();
        g_assert_true(decoder.transfer == Transfer::System);
        g_autoptr(GstElementFactory) factory = gst_element_factory_find(decoder.factory.c_str());
        g_assert_nonnull(factory);
        g_assert_true(gst_element_factory_can_sink_any_caps(factory, input));
        ++count;
    } while (plan.advance());
    g_assert_cmpuint(count, ==, plan.decoders.size());
}

void UpdateYuvConversion() {
    FrameFormat format;
    g_autoptr(GstCaps) sd = gst_caps_from_string(
        "video/x-raw,format=NV12,width=720,height=480,colorimetry=bt601");
    g_assert_true(format.update(sd));
    g_assert_cmpint(format.yuv().y_offset, ==, 16);
    g_assert_cmpint(format.yuv().r_v, ==, 409);

    GstVideoInfo hd;
    gst_video_info_set_format(&hd, GST_VIDEO_FORMAT_P010_10LE, 1920, 1080);
    hd.colorimetry.matrix = GST_VIDEO_COLOR_MATRIX_BT709;
    hd.colorimetry.range = GST_VIDEO_COLOR_RANGE_0_255;
    g_autoptr(GstCaps) full = gst_video_info_to_caps(&hd);
    g_assert_true(format.update(full));
    g_assert_cmpint(format.yuv().y_offset, ==, 0);
    g_assert_cmpint(format.yuv().y_scale, ==, 256);
    g_assert_cmpint(format.yuv().r_v, ==, 403);
}

void ConvertPaddedFrame() {
    FrameFormat format;
    g_autoptr(GstCaps) caps = gst_caps_from_string(
        "video/x-raw,format=RGBA,width=2,height=2,framerate=30/1");
    g_assert_true(format.update(caps));
    const guint8 pixels[] = {
        1, 2, 3, 255, 4, 5, 6, 255, 0, 0, 0, 0,
        7, 8, 9, 255, 10, 11, 12, 255, 0, 0, 0, 0
    };
    g_autoptr(GstBuffer) buffer = gst_buffer_new_memdup(pixels, sizeof(pixels));
    gsize offsets[GST_VIDEO_MAX_PLANES] {};
    gint strides[GST_VIDEO_MAX_PLANES] { 12 };
    gst_buffer_add_video_meta_full(buffer, GST_VIDEO_FRAME_FLAG_NONE, GST_VIDEO_FORMAT_RGBA,
                                   2, 2, 1, offsets, strides);

    std::array<guint8, 16> output {};
    const FrameFormat::Target bgra { GST_VIDEO_FORMAT_BGRA, 2, 2 };
    g_assert_true(format.convert(buffer, output.data(), bgra));
    const guint8 expected[] = {
        3, 2, 1, 255, 6, 5, 4, 255,
        9, 8, 7, 255, 12, 11, 10, 255
    };
    g_assert_cmpmem(output.data(), output.size(), expected, sizeof(expected));

    // Switching fill mode can move the destination without changing input caps.
    const FrameFormat::Target crop {
        GST_VIDEO_FORMAT_RGBA, 2, 2, { 1, 0, 1, 2 }, { 0, 0, 1, 2 }
    };
    g_assert_true(format.update(caps));
    g_assert_true(format.convert(buffer, output.data(), crop));
    const guint8 cropped[] = {
        4, 5, 6, 255, 0, 0, 0, 255,
        10, 11, 12, 255, 0, 0, 0, 255
    };
    g_assert_cmpmem(output.data(), output.size(), cropped, sizeof(cropped));

    // Reuse the output layout after renegotiation with different input channels.
    g_autoptr(GstCaps) changed = gst_caps_from_string("video/x-raw,format=BGRA,width=2,height=2");
    g_assert_true(format.update(changed));
    g_autoptr(GstBuffer) next = gst_buffer_new_memdup(expected, sizeof(expected));
    g_assert_true(format.convert(next, output.data(), crop));
    g_assert_cmpmem(output.data(), output.size(), cropped, sizeof(cropped));
}

#if GST_CHECK_VERSION(1, 24, 0)
void ImportDmaBufLayout() {
    // No GPU is needed to exercise the allocator and VideoMeta byte layout.
    const int fd = memfd_create("video-frame", MFD_CLOEXEC);
    g_assert_cmpint(fd, >=, 0);
    g_autoptr(GstAllocator) allocator = gst_dmabuf_allocator_new();
    g_autoptr(GstBuffer) buffer = gst_buffer_new();
    auto* memory = gst_dmabuf_allocator_alloc(allocator, fd, 4096);
    gst_memory_resize(memory, 128, 2048);
    gst_buffer_append_memory(buffer, memory);
    gsize offsets[GST_VIDEO_MAX_PLANES] { 16 };
    gint strides[GST_VIDEO_MAX_PLANES] { 64 };
    gst_buffer_add_video_meta_full(buffer, GST_VIDEO_FRAME_FLAG_NONE, GST_VIDEO_FORMAT_BGRA,
                                   8, 4, 1, offsets, strides);
    FrameFormat format;
    g_autoptr(GstCaps) caps = gst_caps_from_string(
        "video/x-raw(memory:DMABuf),format=DMA_DRM,drm-format=AR24,width=8,height=4");
    g_assert_true(format.update(caps));
    {
        DmaBufFrame frame(format, buffer);
        g_assert_true(static_cast<bool>(frame));
        g_assert_cmpuint(frame.fourcc, ==, DRM_FORMAT_ARGB8888);
        g_assert_cmpuint(frame.modifier, ==, DRM_FORMAT_MOD_LINEAR);
        g_assert_cmpuint(frame.offset, ==, 144);
        g_assert_cmpuint(frame.stride, ==, 64);
        g_assert_cmpuint(frame.size, ==, 4096);
        const int import_fd = frame.release_fd();
        g_assert_cmpint(import_fd, !=, fd);
        g_assert_cmpint(fcntl(import_fd, F_GETFD), >=, 0);
        g_assert_false(static_cast<bool>(frame));
        close(import_fd);
    }
    g_assert_cmpint(fcntl(fd, F_GETFD), >=, 0);

    g_autoptr(GstCaps) system = gst_caps_from_string("video/x-raw,format=BGRA,width=8,height=4");
    g_assert_true(format.update(system));
    g_assert_false(static_cast<bool>(DmaBufFrame(format, buffer)));
}
#endif

} // namespace

int main(int argc, char** argv) {
    gst_init(&argc, &argv);
    g_test_init(&argc, &argv, nullptr);
    g_test_add_func("/video/software-selection", SelectSoftware);
    g_test_add_func("/video/yuv-conversion", UpdateYuvConversion);
    g_test_add_func("/video/padded-frame", ConvertPaddedFrame);
#if GST_CHECK_VERSION(1, 24, 0)
    g_test_add_func("/video/dmabuf-layout", ImportDmaBufLayout);
#endif
    return g_test_run();
}
