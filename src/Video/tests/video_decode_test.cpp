#include "Video/Decode.hpp"

#include <array>

using namespace wallpaper::video;

namespace {

void SelectSoftware() {
    const Device device { "", {}, false, false };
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

} // namespace

int main(int argc, char** argv) {
    gst_init(&argc, &argv);
    g_test_init(&argc, &argv, nullptr);
    g_test_add_func("/video/software-selection", SelectSoftware);
    g_test_add_func("/video/padded-frame", ConvertPaddedFrame);
    return g_test_run();
}
