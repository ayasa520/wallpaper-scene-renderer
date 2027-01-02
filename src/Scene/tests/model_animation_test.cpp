#include "WPMdlParser.hpp"
#include "WPSceneParser.hpp"
#include "SceneParser/WPSceneParserShared.hpp"
#include "WPShaderValueUpdater.hpp"
#include "Fs/MemBinaryStream.h"
#include "Fs/VFS.h"
#include "Scene/Scene.h"
#include "Scene/SceneMesh.h"

#include <array>
#include <bit>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <utility>

using namespace wallpaper;

namespace
{
void check(bool ok, const char* message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::abort();
}

struct ModelFile : fs::Fs {
    std::vector<uint8_t> bytes;
    std::map<std::string, std::string, std::less<>> assets;
    size_t reads { 0 };
    bool Contains(std::string_view path) const override {
        return path == "/test.mdl" || assets.contains(path);
    }
    std::shared_ptr<fs::IBinaryStream> Open(std::string_view path) override {
        if (const auto it = assets.find(path); it != assets.end()) {
            const auto& data = it->second;
            return std::make_shared<fs::MemBinaryStream>(std::vector<uint8_t>(data.begin(), data.end()));
        }
        if (path != "/test.mdl") return {};
        ++reads;
        return std::make_shared<fs::MemBinaryStream>(std::vector<uint8_t>(bytes));
    }
    std::shared_ptr<fs::IBinaryStreamW> OpenW(std::string_view) override { return {}; }

    void string(std::string_view text) {
        bytes.insert(bytes.end(), text.begin(), text.end());
        bytes.push_back(0);
    }
    void word(uint32_t value, int size = 4) {
        for (int i = 0; i < size; ++i) bytes.push_back(static_cast<uint8_t>(value >> (8 * i)));
    }
    void number(float value) { word(std::bit_cast<uint32_t>(value)); }
    void zeros(size_t count) { bytes.resize(bytes.size() + count); }
    void section(std::string_view tag, auto write) {
        string(tag);
        const auto position = bytes.size();
        zeros(4);
        write();
        for (int i = 0; i < 4; ++i) bytes[position + i] = (bytes.size() >> (8 * i)) & 255;
    }

    void geometry(int width, std::initializer_list<uint32_t> indices, float x = 0.0f) {
        string("MDLV0026");
        word(0x0180000f);
        word(1);
        word(1);
        string("material.json");
        word(width == 4 ? 1 : 0);
        zeros(6 * sizeof(float));
        word(0x0180000f);
        word(3 * 80);
        number(x);
        zeros(3 * 80 - sizeof(float));
        word(static_cast<uint32_t>(indices.size()) * width);
        for (uint32_t index : indices) word(index, width);
        zeros(6);
    }

    void mesh(bool groups) {
        geometry(2, { 0, 1, 2 });
        word(0);
        word(groups ? 1 : 0);
        if (groups) {
            word(0, 2);
            word(1);
            word(1);
            word(0);
        }
        section("MDLS0004", [&] {
            word(1);
            string("Root");
            word(0);
            word(UINT32_MAX);
            word(64);
            for (int i = 0; i < 16; ++i) number(i % 5 == 0 ? 1.0f : 0.0f);
            string("");
            zeros(14);
        });
        section("MDAT0001", [&] {
            word(1, 2);
            word(0, 2);
            string("socket");
            for (int i = 0; i < 16; ++i) number(i % 5 == 0 ? 1.0f : 0.0f);
        });
    }

    void clipHeader(uint32_t id, uint32_t length, uint32_t flags,
                    std::initializer_list<float> keys) {
        word(id);
        word(0);
        string("clip");
        string("");
        number(2);
        word(length);
        word(flags);
        word(keys.size() ? 1 : 0);
        if (keys.size()) {
            word(0);
            word(keys.size() * 9 * sizeof(float));
            for (float x : keys) {
                number(x);
                zeros(5 * sizeof(float));
                for (int i = 0; i < 3; ++i) number(1);
            }
        }
    }

    size_t clip(uint32_t id, uint32_t length, uint32_t flags, std::initializer_list<float> keys,
                uint32_t first = 0, uint16_t source = 0, uint32_t tracks = 2) {
        clipHeader(id, length, flags, keys);
        const auto track_count_offset = bytes.size();
        const uint32_t count = keys.size() ? tracks : 0;
        word(count);
        for (uint32_t i = 0; i < count; ++i) {
            word(i);
            word(keys.size() * sizeof(float));
            for (float value : keys) number(value);
        }
        zeros(2 + 6 * sizeof(float) + 1);
        if (flags & 1) {
            word(source, 2);
            word(first);
            word(first + length);
            word(0);
            word(UINT32_MAX);
        }
        word(1);
        number(0.5f);
        string("{}");
        word(0);
        return track_count_offset;
    }
};

float position(const WPMdl& model, int id, double time) {
    WPPuppetLayer layer(model.puppet);
    std::array layers { WPPuppetLayer::AnimationLayer { .id = id } };
    layer.prepared(layers);
    check(layer.AnimationDefinition(0) && layer.AnimationDefinition(0)->id == id,
          "clip identity lost while resolving a source range");
    return layer.genFrame(time).front().translation().x();
}

void testPackedGeometry(fs::VFS& vfs, ModelFile& file) {
    for (const int width : { 2, 4 }) {
        WPMdl model;
        const auto parse = [&] {
            return WPMdlParser::ParseStaticModel("test.mdl", vfs, model, false);
        };
        for (const bool even : { false, true }) {
            file.bytes.clear();
            if (even) file.geometry(width, { 0, 1, 2, 2, 1, 0 }, 1.25f);
            else file.geometry(width, { 0, 1, 2 }, 1.25f);
            check(parse() && model.static_chunks.size() == 1, "missing packed mesh");
            auto& chunk = model.static_chunks.front();
            const auto* vertices = chunk.vertices.get();
            const auto* indices = chunk.indices.get();
            SceneMesh mesh;
            WPMdlParser::GenStaticMesh(mesh, chunk);
            const auto& vertex = mesh.GetVertexArray(0);
            const auto& index = mesh.GetIndexArray(0);
            check(vertex.Data() == vertices && vertex.VertexCount() == 3 &&
                  vertex.Data()[0] == 1.25f && index.Data() == indices &&
                  mesh.IndexElementBytes() == static_cast<uint32_t>(width),
                  "mesh must take ownership of the packed data without changing the stride");
            if (width == 2) {
                const auto pair = std::bit_cast<std::array<uint16_t, 2>>(indices[1]);
                check(index.DataCount() == (even ? 4u : 2u) && pair[0] == 2 &&
                      pair[1] == (even ? 2 : 0) && (!even || indices[3] == 0),
                      "16-bit index padding changed");
            } else {
                check(index.DataCount() == (even ? 6u : 3u) && indices[1] == 1 && indices[2] == 2,
                      "32-bit indices lost their original layout");
            }
            file.bytes.resize(file.bytes.size() - 7);
            check(!parse(), "truncated index data was accepted");
        }
        file.bytes.clear();
        file.geometry(width, { 0, 3, 1 });
        check(!parse(), "out-of-bounds index in the second element was accepted");
    }
}

void testFileInstances(fs::VFS& vfs, ModelFile& file) {
    file.assets["/test.json"] = R"({"skins":[{},{"material":"other"}]})";
    file.assets["/material.json"] = R"({"passes":[{"shader":"first"}]})";
    file.assets["/other.json"] = R"({"passes":[{"shader":"second"}]})";
    for (std::string name : { "first", "second" }) {
        file.assets["/shaders/" + name + ".vert"] =
            "attribute vec3 a_Position;\nvoid main() { gl_Position = vec4(a_Position, 1.0); }";
        file.assets["/shaders/" + name + ".frag"] = "void main() { gl_FragColor = CAST4(1.0); }";
    }
    ParseContext context {};
    context.vfs = &vfs;
    context.scene = std::make_shared<Scene>();
    WPShaderValueUpdater updater(context.scene.get());
    context.shader_updater = &updater;
    const auto before = file.reads;
    const auto load = [&](int id, int skin, bool animate) {
        WPModelObject object;
        object.id = id;
        object.model = "test.mdl";
        object.skin = skin;
        if (animate) object.animation_layers.push_back({ .id = 10 });
        ParseModelObj(context, object);
        const auto& children = context.object_nodes.at(id)->GetChildren();
        check(children.size() == 1, "missing file model chunk");
        return children.front()->Mesh();
    };
    const auto* first = load(1, 0, false);
    const auto* second = load(2, 1, false);
    check(first != second && first->GpuStorageOwner().lock() == second->GpuStorageOwner().lock(),
          "file models must share the geometry behind independent draw wrappers");
    check(first->Material() != second->Material() &&
          first->Material()->name != second->Material()->name, "model instance lost its own skin");
    const auto* animated = load(3, 0, true);
    const auto* other = load(4, 0, true);
    check(file.reads == before + 2 && animated->GpuStorageOwner().lock() ==
              other->GpuStorageOwner().lock(), "unexpected file model read or upload identity");
    check(!context.object_puppets.contains(1) &&
              context.object_puppets.at(3) != context.object_puppets.at(4),
          "bone output leaked between models");
}

void testAttachedTube(const WPMdl& model) {
    Scene scene;
    scene.vfs = std::make_unique<fs::VFS>();
    auto updater = std::make_unique<WPShaderValueUpdater>(&scene);
    auto parent = std::make_shared<SceneNode>();
    parent->ID() = 1;
    parent->SetTranslate({ 10, 20, 30 });
    parent->SetScale({ 2, 3, 4 });
    scene.sceneGraph->AppendChild(parent);
    scene.EnsureSceneObject(1).SetKind(SceneObjectKind::Model);
    scene.SetLayerNode(1, parent.get());
    scene.layerOrder.push_back(1);
    WPShaderValueData data;
    data.puppet_layer = WPPuppetLayer(model.puppet);
    data.puppet_layer.prepared(std::array { WPPuppetLayer::AnimationLayer { .id = 10 } });
    updater->SetNodeData(parent.get(), data);
    scene.shaderValueUpdater = std::move(updater);

    const nlohmann::json light {
        { "id", 2 }, { "light", "ltube" }, { "parent", 1 }, { "attachment", "socket" },
        { "origin", "1 0 0" }, { "controlpoint", "0 -2 3" }, { "scale", "1 2 1" },
        { "angles", "0 0 0" }, { "color", "1 1 1" }, { "radius", 9 }, { "intensity", 1 }
    };
    check(CreateDynamicSceneLayer(scene, light, nullptr) && scene.lights.size() == 1,
          "could not create a tube on an animated model");
    const auto& tube = *scene.lights.front();
    check(scene.FindSceneObject(2)->Attachment() == "socket" && tube.radius() == 9,
          "lost the light attachment or scaled the influence radius");
    scene.frameTime = 0.25;
    for (float x : { 20.0f, 24.0f }) {
        scene.shaderValueUpdater->PrepareFrame();
        check(tube.WorldOrigin().isApprox(Eigen::Vector3f(x, 20, 30)) &&
                  tube.WorldTubeEnd().isApprox(Eigen::Vector3f(x, 8, 42)),
              "tube endpoints did not follow the same animated pose");
    }
}

void checkMaskOrder(std::vector<WPMdl::MaskBlock> masks,
                    std::initializer_list<std::pair<uint32_t, int32_t>> expected) {
    WPMdl model;
    model.vertexs.resize(3);
    model.indices.resize(expected.size(), { 0, 1, 2 });
    for (uint32_t i = 0; i < expected.size(); ++i) {
        model.parts.push_back({ .first_index = 3 * i, .index_count = 3 });
    }
    model.masks = std::move(masks);
    SceneMesh mesh;
    WPMdlParser::GenPuppetMesh(mesh, model);
    const auto& plan = mesh.MaskedDraw();
    check(plan.orderedRanges.size() == expected.size(), "lost or duplicated a puppet part");
    size_t index = 0, unmasked = 0;
    for (auto [part, group] : expected) {
        const auto& draw = plan.orderedRanges[index++];
        check(draw.range.firstIndex == 3 * part && draw.range.indexCount == 3 &&
                  draw.groupIndex == group,
              "incorrect puppet mask draw order");
        if (group < 0) {
            check(unmasked < plan.unmaskedRanges.size() &&
                      plan.unmaskedRanges[unmasked].firstIndex == draw.range.firstIndex,
                  "incorrect unmasked puppet range");
            ++unmasked;
        }
    }
    check(unmasked == plan.unmaskedRanges.size(), "extra unmasked puppet ranges");
}

void testMaskOrder() {
    // Two irises share their whites and identity. The eyelid must still cover both eyes,
    // even when the mask records appear in the opposite order to the iris parts.
    checkMaskOrder({ { .identity = 7, .clipped_part_indices = { 1 }, .source_part_indices = { 3, 2 } },
                     { .identity = 7, .clipped_part_indices = { 0 }, .source_part_indices = { 2, 3 } } },
                   { { 2, -1 }, { 3, -1 }, { 0, 1 }, { 1, 0 }, { 4, -1 } });
    // A child must wait for its parent's source even when its own source comes first.
    checkMaskOrder({ { .clipped_part_indices = { 1 }, .source_part_indices = { 0 } },
                     { .clipped_part_indices = { 0 }, .source_part_indices = { 3 } } },
                   { { 2, -1 }, { 3, -1 }, { 0, 1 }, { 1, 0 } });
    // Nonadjacent content moves together in part order, ahead of intervening overlays.
    checkMaskOrder({ { .clipped_part_indices = { 4, 2 }, .source_part_indices = { 0 } },
                     { .clipped_part_indices = { 3 }, .source_part_indices = { 0 } } },
                   { { 0, -1 }, { 2, 0 }, { 4, 0 }, { 3, 1 }, { 1, -1 } });
    // Each group follows its own last source, even with interleaved source parts.
    checkMaskOrder({ { .clipped_part_indices = { 0 }, .source_part_indices = { 2, 4 } },
                     { .clipped_part_indices = { 1 }, .source_part_indices = { 3 } } },
                   { { 2, -1 }, { 3, -1 }, { 1, 1 }, { 4, -1 }, { 0, 0 } });
    checkMaskOrder({ { .flags = 8, .clipped_part_indices = { 0, 2 }, .source_part_indices = { 1 } } },
                   { { 0, 0 }, { 1, -1 }, { 2, 0 } });
}
} // namespace

int main() {
    testMaskOrder();
    fs::VFS vfs;
    auto file = std::make_unique<ModelFile>();
    auto& input = *file;
    check(vfs.Mount("/assets", std::move(file)), "cannot mount test model");
    testPackedGeometry(vfs, input);
    WPMdl model;
    auto parse = [&] { return WPMdlParser::ParseStaticModel("test.mdl", vfs, model, true); };
    for (bool groups : { false, true }) {
        input.bytes.clear();
        input.mesh(groups);
        input.section("MDLA0007", [&] {
            input.word(5);
            input.clip(10, 2, 4, { 2, 6 });
            input.clip(11, 0, 1, {}, 1);
            input.clip(12, 1, 1, {}, 1);
            input.clip(13, 2, 0x401, { 3, 5, 9 });
            input.clip(14, 2, 8, { 1, 7 }, 0, 0, 17);
            input.zeros(12);
        });
        input.word(0, 1);
        check(parse() && model.mdls == 4 && model.mdla == 7, "missing model sections");
        check(model.puppet->attachments.size() == 1 &&
              model.puppet->attachments.front().name == "socket", "missing attachment");
        check(model.puppet->anims.size() == 5 && model.puppet->anims[3].events.size() == 1,
              "lost a clip or event at a record boundary");
        const auto& trans = model.puppet->anims.front().trans;
        check(trans && trans->main_track.size() == 2 && trans->tail_tracks.size() == 1,
              "misread the counted tracks");
        const auto& many = model.puppet->anims.back().trans;
        check(many && many->tail_tracks.size() == 16 && many->tail_tracks.back().back() == 7,
              "discarded valid tracks within the section");
        check(position(model, 10, 0.75) == 4, "last interval did not wrap to first key");
        check(position(model, 10, -0.25) == 4, "reverse playback missed the wrapping interval");
        check(position(model, 11, 9) == 6, "fixed pose did not use the referenced frame");
        check(position(model, 12, 0.25) == 4, "range ignored the source endpoint");
        check(position(model, 13, 0.75) == 7, "baked clip lost its own terminal key");
        check(position(model, 14, 0.75) == 7, "last-key hold read past the track");
        if (!groups) {
            testAttachedTube(model);
            testFileInstances(vfs, input);
        }
    }

    input.bytes.clear();
    input.mesh(false);
    const auto start = input.bytes.size();
    for (bool extra : { false, true }) {
        input.bytes.resize(start);
        input.section("MDLA0003", [&] {
            input.word(1);
            input.clipHeader(1, 1, 0, { 1, 2 });
            input.word(extra);
            for (float value : { 3.f, 5.f }) {
                input.word(2 * sizeof(float));
                input.number(value);
                input.number(value);
                if (extra || value == 3.f) input.word(0);
            }
            input.word(0, 1);
            input.word(0);
        });
        check(parse(), "failed to read legacy translation tracks");
        const auto& trans = model.puppet->anims.front().trans;
        check(trans && trans->main_track.front() == (extra ? 5 : 3), "wrong legacy main track");
        check(extra ? trans->extra_track.front() == 3 : trans->tail_tracks.front().front() == 5,
              "lost a legacy translation track");
    }
    auto reject = [&](auto write, const char* message) {
        input.bytes.resize(start);
        input.section("MDLA0007", [&] {
            input.word(1);
            write();
            input.zeros(12);
        });
        check(!parse(), message);
    };
    reject([&] { input.clip(1, 0, 1, {}); }, "accepted a self-referencing range");
    reject([&] { input.clip(1, 2, 4, { 3 }); }, "accepted a short track");
    reject([&] { input.clip(1, 2, 12, { 3, 5 }); }, "accepted conflicting endpoints");
    reject([&] {
        const auto offset = input.clip(1, 1, 0, { 2, 3 });
        for (size_t i = 0; i < sizeof(uint32_t); ++i) input.bytes[offset + i] = 255;
    }, "accepted a track count larger than the animation section");
    reject([&] { input.clip(1, 0, 8, { 1 }); }, "accepted an empty hold interval");
    input.bytes.resize(start);
    input.string("MDLA00x7");
    check(!parse(), "accepted a malformed animation tag");
    input.bytes.resize(start);
    input.section("MDLA0007", [&] {
        input.word(2);
        input.clip(1, 2, 4, { 2, 6 });
        input.clip(2, 1, 1, {}, 2);
        input.zeros(12);
    });
    check(!parse(), "accepted a range past the end of its source");
}
