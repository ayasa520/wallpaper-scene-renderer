#include "Video/Decode.hpp"

#include <ffnvcodec/dynlink_cuda.h>
#include <gio/gio.h>
#if GST_CHECK_VERSION(1, 24, 0)
#include <gst/video/video-info-dma.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>

// GStreamer's CUDA loader provides these entry points even on builds without
// an installed CUDA toolkit. The driver is loaded only on the CUDA route.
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
}

namespace wallpaper::video {
namespace {

constexpr char CudaCaps[] = "video/x-raw(memory:CUDAMemory),format=(string){NV12,P010_10LE}";
constexpr char VaCaps[] = "video/x-raw(memory:VAMemory),format=BGRA";
constexpr char SystemCaps[] = "video/x-raw";

using Features = std::unique_ptr<GList, decltype(&gst_plugin_feature_list_free)>;

Features PluginFactories(const char* name) {
    // Device-specific features can be absent from the on-disk registry. Let
    // the plugin probe this process's drivers before listing its factories.
    g_autoptr(GstPlugin) plugin = gst_plugin_load_by_name(name);
    GList* list = plugin ? gst_registry_get_feature_list_by_plugin(gst_registry_get(), name) : nullptr;
    return { g_list_sort(list, gst_plugin_feature_rank_compare_func), gst_plugin_feature_list_free };
}

Features VideoFactories(GstElementFactoryListType type) {
    return { gst_element_factory_list_get_elements(type | GST_ELEMENT_FACTORY_TYPE_MEDIA_VIDEO |
                                                   GST_ELEMENT_FACTORY_TYPE_MEDIA_IMAGE,
                                                   GST_RANK_MARGINAL),
             gst_plugin_feature_list_free };
}

int CudaDevice(const Device& device) {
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

#ifdef WP_VIDEO_HAS_VA
bool MatchesVaDevice(GstElement* element, const char* node) {
    if (!element || !g_object_class_find_property(G_OBJECT_GET_CLASS(element), "device-path"))
        return false;
    g_autofree char* path = nullptr;
    g_object_get(element, "device-path", &path, nullptr);
    return g_strcmp0(node, path) == 0;
}
#endif

bool Decodes(GstElementFactory* factory, const GstCaps* input, const GstCaps* output) {
    return gst_element_factory_list_is_type(factory, GST_ELEMENT_FACTORY_TYPE_DECODER) &&
           gst_element_factory_can_sink_any_caps(factory, input) &&
           gst_element_factory_can_src_any_caps(factory, output);
}

void AppendCuda(DecodePlan& plan, const GstCaps* input, int ordinal) {
    if (ordinal < 0) return;
    const auto features = PluginFactories("nvcodec");
    g_autoptr(GstCaps) output = gst_caps_from_string(CudaCaps);
    for (auto* it = features.get(); it; it = it->next) {
        if (!GST_IS_ELEMENT_FACTORY(it->data)) continue;
        auto* factory = GST_ELEMENT_FACTORY(it->data);
        if (!Decodes(factory, input, output)) continue;
        g_autoptr(GstElement) element = gst_element_factory_create(factory, nullptr);
        if (MatchesCudaDevice(G_OBJECT(element), ordinal))
            plan.decoders.push_back({ GST_OBJECT_NAME(factory), Transfer::CudaYuv420, {}, ordinal });
    }
}

#ifdef WP_VIDEO_HAS_VA
void AppendVa(DecodePlan& plan, const GstCaps* input, const char* node) {
    if (!node || !*node) return;
    const auto features = PluginFactories("va");
    g_autoptr(GstCaps) raw = gst_caps_from_string("video/x-raw(memory:VAMemory)");
    g_autoptr(GstCaps) bgra = gst_caps_from_string(VaCaps);
    std::string postprocessor;
    for (auto* it = features.get(); it; it = it->next) {
        if (!GST_IS_ELEMENT_FACTORY(it->data)) continue;
        auto* factory = GST_ELEMENT_FACTORY(it->data);
        if (!gst_element_factory_can_sink_any_caps(factory, raw) ||
            !gst_element_factory_can_src_any_caps(factory, bgra)) continue;
        g_autoptr(GstElement) element = gst_element_factory_create(factory, nullptr);
        if (MatchesVaDevice(element, node)) {
            postprocessor = GST_OBJECT_NAME(factory);
            break;
        }
    }
    if (postprocessor.empty()) return;

    for (auto* it = features.get(); it; it = it->next) {
        if (!GST_IS_ELEMENT_FACTORY(it->data)) continue;
        auto* factory = GST_ELEMENT_FACTORY(it->data);
        if (!Decodes(factory, input, raw)) continue;
        g_autoptr(GstElement) element = gst_element_factory_create(factory, nullptr);
        if (MatchesVaDevice(element, node))
            plan.decoders.push_back({ GST_OBJECT_NAME(factory), Transfer::VaBgra, postprocessor });
    }
}
#endif

GstElement* MakePipeline(const Source& source, const std::string& branch) {
    const auto* path = std::get_if<const char*>(&source);
    std::string launch = path ? "filesrc" : "giostreamsrc";
    launch += " name=src ! qtdemux name=demux demux.video_0 ! ";
    launch += branch;
    g_autoptr(GError) error = nullptr;
    g_autoptr(GstElement) pipeline = gst_parse_launch(launch.c_str(), &error);
    if (error || !pipeline) {
        g_warning("Cannot create video pipeline: %s", error ? error->message : "unknown error");
        return nullptr;
    }
    g_autoptr(GstElement) src = gst_bin_get_by_name(GST_BIN(pipeline), "src");
    if (path) {
        g_object_set(src, "location", *path, nullptr);
    } else {
        const auto bytes = std::get<std::span<const uint8_t>>(source);
        g_autoptr(GInputStream) stream =
            g_memory_input_stream_new_from_data(bytes.data(), static_cast<gssize>(bytes.size()), nullptr);
        g_object_set(src, "stream", stream, nullptr);
    }
    return g_steal_pointer(&pipeline);
}

} // namespace

bool MatchesCudaDevice(GObject* object, int expected) {
    if (!object || expected < 0 ||
        !g_object_class_find_property(G_OBJECT_GET_CLASS(object), "cuda-device-id")) return false;
    guint id = G_MAXUINT;
    g_object_get(object, "cuda-device-id", &id, nullptr);
    return id == static_cast<guint>(expected);
}

bool DecodePlan::advance() {
    if (index + 1 >= decoders.size()) return false;
    ++index;
    return true;
}

static const char* OutputCaps(Transfer transfer) {
    switch (transfer) {
    case Transfer::CudaYuv420: return CudaCaps;
    case Transfer::VaBgra: return VaCaps;
    case Transfer::System: return SystemCaps;
    }
    return nullptr;
}

const char* Decoder::name() const {
    switch (transfer) {
    case Transfer::CudaYuv420: return "nvdec-hardware";
    case Transfer::VaBgra: return "va-hardware";
    case Transfer::System: return "software";
    }
    return "unknown";
}

DecodePlan SelectDecoders(const GstCaps* input, const Device& device) {
    DecodePlan plan;
    if (!input || !gst_caps_is_fixed(input)) return plan;
    plan.codec = gst_structure_get_name(gst_caps_get_structure(input, 0));

    // A parser can reframe e.g. AV1 temporal units as frames or AVC as Annex B.
    // Do not discard profile or dimension constraints when testing decoders.
    g_autoptr(GstCaps) stream = gst_caps_copy(input);
    GstStructure* format = gst_caps_get_structure(stream, 0);
    // Missing codec-alpha means a single stream. Otherwise an alpha decoder
    // bin can outrank a normal decoder even though its second stream is absent.
    if (!gst_structure_has_field(format, "codec-alpha"))
        gst_structure_set(format, "codec-alpha", G_TYPE_BOOLEAN, FALSE, nullptr);
    const auto parsers = VideoFactories(GST_ELEMENT_FACTORY_TYPE_PARSER);
    for (auto* it = parsers.get(); it; it = it->next) {
        auto* factory = GST_ELEMENT_FACTORY(it->data);
        if (!gst_element_factory_can_sink_any_caps(factory, input)) continue;
        plan.parser = GST_OBJECT_NAME(factory);
        gst_structure_remove_fields(format, "alignment", "stream-format", "parsed", "framed", nullptr);
        break;
    }

    if (device.prefer_cuda) AppendCuda(plan, stream, CudaDevice(device));
#ifdef WP_VIDEO_HAS_VA
    if (device.va_import && plan.decoders.empty()) AppendVa(plan, stream, device.render_node);
#endif

    // Keep software last and never let an unrelated hardware decoder choose
    // another GPU. Hardware factories are ranked locally, without changing
    // process-wide registry ranks or the optional audio decoder's policy.
    const auto software = VideoFactories(GST_ELEMENT_FACTORY_TYPE_DECODER);
    g_autoptr(GstCaps) raw = gst_caps_from_string(SystemCaps);
    for (auto* it = software.get(); it; it = it->next) {
        auto* factory = GST_ELEMENT_FACTORY(it->data);
        if (!gst_element_factory_list_is_type(factory, GST_ELEMENT_FACTORY_TYPE_HARDWARE) &&
            Decodes(factory, stream, raw))
            plan.decoders.push_back({ GST_OBJECT_NAME(factory), Transfer::System, {} });
    }
    return plan;
}

DecodePlan PlanPlayback(const Source& source, const Device& device) {
    if (!gst_is_initialized()) gst_init(nullptr, nullptr);
    g_autoptr(GstElement) probe = MakePipeline(source, "fakesink name=probe");
    if (!probe) return {};
    g_autoptr(GstElement) sink = gst_bin_get_by_name(GST_BIN(probe), "probe");
    g_autoptr(GstPad) pad = gst_element_get_static_pad(sink, "sink");
    g_autoptr(GstCaps) caps = nullptr;
    if (gst_element_set_state(probe, GST_STATE_PAUSED) != GST_STATE_CHANGE_FAILURE &&
        gst_element_get_state(probe, nullptr, nullptr, 5 * GST_SECOND) == GST_STATE_CHANGE_SUCCESS)
        caps = gst_pad_get_current_caps(pad);
    gst_element_set_state(probe, GST_STATE_NULL);
    return SelectDecoders(caps, device);
}

GstElement* CreatePipeline(const Source& source, const DecodePlan& plan) {
    const auto& decoder = plan.current();
    std::string branch = "queue max-size-buffers=3 max-size-bytes=0 max-size-time=0 ! ";
    if (!plan.parser.empty()) branch += plan.parser + " ! ";
    branch += decoder.factory + " name=decoder ! ";
    if (!decoder.postprocessor.empty()) branch += decoder.postprocessor + " ! ";
    branch += "appsink name=sink max-buffers=1 drop=true sync=true enable-last-sample=false";

    g_autoptr(GstElement) pipeline = MakePipeline(source, branch);
    if (!pipeline) return nullptr;
    g_autoptr(GstElement) sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
    g_autoptr(GstCaps) caps = gst_caps_from_string(OutputCaps(decoder.transfer));
    g_object_set(sink, "caps", caps, nullptr);
    return g_steal_pointer(&pipeline);
}

FrameFormat::~FrameFormat() {
    if (converter_) gst_video_converter_free(converter_);
    gst_clear_caps(&caps_);
}

bool FrameFormat::update(GstCaps* caps) {
    if (!caps) return false;
    if (caps == caps_) return true;
    GstVideoInfo input;
    uint32_t fourcc = 0;
    uint64_t modifier = 0;
#if GST_CHECK_VERSION(1, 24, 0)
    if (gst_video_is_dma_drm_caps(caps)) {
        GstVideoInfoDmaDrm drm;
        gst_video_info_dma_drm_init(&drm);
        if (!gst_video_info_dma_drm_from_caps(&drm, caps)) return false;
        input = drm.vinfo;
        fourcc = drm.drm_fourcc;
        modifier = drm.drm_modifier;
    } else
#endif
    if (!gst_video_info_from_caps(&input, caps)) return false;
    drm_fourcc_ = fourcc;
    drm_modifier_ = modifier;
    gst_caps_replace(&caps_, caps);
    input_ = input;
    g_clear_pointer(&converter_, gst_video_converter_free);
    return true;
}

bool FrameFormat::convert(GstBuffer* buffer, void* mapped, const Target& target) {
    if (!converter_ || target != target_) {
        g_clear_pointer(&converter_, gst_video_converter_free);
        if (!gst_video_info_set_format(&output_, target.format, target.width, target.height))
            return false;
        output_.fps_n = input_.fps_n;
        output_.fps_d = input_.fps_d;
        output_.interlace_mode = input_.interlace_mode;
        // Conversion shares CPU time with the decoder. Limit parallelism to
        // four slices even on large machines, and keep small textures serial.
        const guint threads = std::min(4u, static_cast<guint>(g_get_num_processors()));
        GstStructure* options = gst_structure_new_empty("GstVideoConverter");
        if (std::max(input_.height, output_.height) >= 720)
            gst_structure_set(options, GST_VIDEO_CONVERTER_OPT_THREADS, G_TYPE_UINT, threads, nullptr);
        const auto& src = target.source;
        const auto& dst = target.destination;
        if (src.width > 0)
            gst_structure_set(options,
                              GST_VIDEO_CONVERTER_OPT_SRC_X, G_TYPE_INT, src.x,
                              GST_VIDEO_CONVERTER_OPT_SRC_Y, G_TYPE_INT, src.y,
                              GST_VIDEO_CONVERTER_OPT_SRC_WIDTH, G_TYPE_INT, src.width,
                              GST_VIDEO_CONVERTER_OPT_SRC_HEIGHT, G_TYPE_INT, src.height, nullptr);
        if (dst.width > 0)
            gst_structure_set(options,
                              GST_VIDEO_CONVERTER_OPT_DEST_X, G_TYPE_INT, dst.x,
                              GST_VIDEO_CONVERTER_OPT_DEST_Y, G_TYPE_INT, dst.y,
                              GST_VIDEO_CONVERTER_OPT_DEST_WIDTH, G_TYPE_INT, dst.width,
                              GST_VIDEO_CONVERTER_OPT_DEST_HEIGHT, G_TYPE_INT, dst.height, nullptr);
        converter_ = gst_video_converter_new(&input_, &output_, options);
        if (!converter_) return false;
        target_ = target;
    }

    GstVideoFrame src;
    if (!gst_video_frame_map(&src, &input_, buffer, GST_MAP_READ)) return false;
    GstVideoFrame dst {};
    dst.info = output_;
    dst.data[0] = mapped;
    gst_video_converter_frame(converter_, &src, &dst);
    gst_video_frame_unmap(&src);
    return true;
}

} // namespace wallpaper::video
