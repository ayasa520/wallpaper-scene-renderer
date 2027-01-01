#include "WPMdlParser.hpp"
#include "Fs/MemBinaryStream.h"
#include "Fs/VFS.h"

#include <array>
#include <bit>
#include <cstdlib>
#include <iostream>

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
    bool Contains(std::string_view path) const override { return path == "/test.mdl"; }
    std::shared_ptr<fs::IBinaryStream> Open(std::string_view) override {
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

    void mesh(bool groups) {
        string("MDLV0026");
        word(0x0180000f);
        word(1);
        word(1);
        string("material.json");
        zeros(4 + 6 * sizeof(float));
        word(0x0180000f);
        word(3 * 80);
        zeros(3 * 80);
        word(6);
        for (int index : { 0, 1, 2 }) word(index, 2);
        zeros(6);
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
} // namespace

int main() {
    fs::VFS vfs;
    auto file = std::make_unique<ModelFile>();
    auto& input = *file;
    check(vfs.Mount("/assets", std::move(file)), "cannot mount test model");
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
