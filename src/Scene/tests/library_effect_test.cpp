#include "Fs/MemBinaryStream.h"
#include "Fs/VFS.h"
#include "Fs/SharedAssetsFs.h"
#include "wpscene/WPEffect.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>

using namespace wallpaper;
using namespace wallpaper::wpscene;

namespace
{
using Json = nlohmann::json;

void check(bool ok, const char* message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::abort();
}

struct LocalFiles final : fs::Fs {
    std::map<std::string, Json, std::less<>> files;

    bool Contains(std::string_view path) const override { return files.contains(path); }
    std::shared_ptr<fs::IBinaryStream> Open(std::string_view path) override {
        const auto text = files.at(std::string(path)).dump();
        return std::make_shared<fs::MemBinaryStream>(std::vector<uint8_t>(text.begin(), text.end()));
    }
    std::shared_ptr<fs::IBinaryStreamW> OpenW(std::string_view) override { return {}; }
};

WPImageEffect load(fs::VFS& vfs, const std::string& name, Json options = {}) {
    WPImageEffect fx;
    options["file"] = "effects/" + name + "/effect.json";
    check(fx.FromJson(options, vfs), "cannot instantiate effect");
    return fx;
}

void test_library_paths() {
    namespace sys = std::filesystem;
    auto pattern = (sys::temp_directory_path() / "vivid-library-XXXXXX").string();
    check(mkdtemp(pattern.data()) != nullptr, "cannot create temporary library");
    const sys::path root(pattern);
    for (const auto* name : { "first", "second" }) {
        auto dir = root / "effects" / name / "materials" / "effects";
        sys::create_directories(dir);
        std::ofstream(dir / "ambiguous.json") << "{}";
        std::ofstream(dir / "explicit.json") << "{}";
        std::ofstream(dir / (std::string(name) + ".json"))
            << R"({"tags":["a,}b", /* optional */ ],"script":"x,]y",})";
    }
    sys::create_directories(root / "materials" / "effects");
    std::ofstream(root / "materials/effects/explicit.json") << R"({"direct":true})";
    std::ofstream(root / "materials/effects/broken.json") << R"({"passes":[1,,2]})";
    fs::VFS vfs;
    check(vfs.Mount("/assets", std::make_unique<fs::SharedAssetsFs>(pattern), "assets"),
          "cannot mount fixture library");
    check(!vfs.Contains("/assets/materials/effects/ambiguous.json"),
          "collision resolved by filesystem order");
    Json value;
    check(ReadAssetObject(vfs, "/assets/materials/effects/explicit.json", value) &&
              value["direct"] == true, "library root must win");
    check(ReadAssetObject(vfs, "/assets/materials/effects/first.json", value) &&
              value["tags"][0] == "a,}b" && value["script"] == "x,]y",
          "cannot read nested effect or string was modified");
    vfs.TrackRequiredReads("/assets");
    check(!ReadAssetObject(vfs, "/assets/materials/effects/broken.json", value) &&
              vfs.FinishTrackingReads() == "invalid file: /assets/materials/effects/broken.json",
          "invalid library data must report its path");
    sys::remove_all(root);
}

void test_feedback(fs::VFS& vfs) {
    const auto ripple = load(vfs, "cursorripple");
    check(ripple.passes.size() == 3 && ripple.fbos.size() == 2 && ripple.fbos.front().fit == 512,
          "missing wave targets");
    const auto feedback = ripple.FeedbackFboNames();
    check(feedback.size() == 1 && feedback.contains(ripple.passes[1].target) &&
              ripple.passes[0].bind[0].name == ripple.passes[1].target &&
              ripple.passes[2].bind[1].name == "previous", "wave history is not retained");
    check(ripple.materials[1].alphawriting == "enabled", "simulation lost its alpha channel");

    const auto motion = load(vfs, "motionblur");
    check(motion.passes.size() == 2 && motion.material_records.size() == 3 &&
              !motion.material_records[1] && motion.commands.size() == 1 &&
              motion.commands[0].afterpos == 1 && motion.commands[0].source == motion.passes[0].target &&
              motion.commands[0].target == motion.fbos[0].name, "copy command changed order");
}

void test_conditions(fs::VFS& vfs) {
    for (int lighting : { 0, 1 }) {
        for (int rendering : { 0, 3 }) {
            Json instance;
            instance["combos"] = { { "LIGHTING", lighting }, { "RENDERING", rendering } };
            instance["passes"][17]["constantshadervalues"]["gain"] = 3.0;
            const auto smoke = load(vfs, "fluidsimulation", instance);
            check(smoke.fbos.size() == 8u + lighting && smoke.passes.size() == 17u + lighting,
                  "unexpected fluid graph");
            check(smoke.materials.back().constantshadervalues.contains("gain") &&
                      smoke.commands.size() == 2 && smoke.commands.back().afterpos == 17 + lighting,
                  "conditional pass shifted instance overrides");
            const auto& inputs = smoke.passes.back().bind;
            check(inputs.size() == 2u + lighting + (rendering == 3) &&
                      (rendering != 3 || inputs.back().index == 4), "wrong fluid composite inputs");
            check(smoke.clear_functions.at("clearDye") == 2 &&
                      smoke.clear_functions.at("clearVelocity") == 2, "lost clear function");
        }
    }
}

void test_overrides(fs::VFS& vfs) {
    auto project = std::make_unique<LocalFiles>();
    auto& files = project->files;
    check(vfs.Mount("/assets", std::move(project)), "cannot mount project");
    files["/materials/effects/blur_gaussian_x.json"]["passes"][0]["shader"] = "custom";
    const auto blur = load(vfs, "blur");
    check(blur.materials[1].shader == "custom" && blur.materials[2].combos.at("VERTICAL") == 1 &&
              blur.passes[3].bind.back().index == 2, "material override leaked to another pass");
    files["/effects/blur/effect.json"]["passes"][0]["material"] = "materials/effects/opacity.json";
    const auto custom = load(vfs, "blur");
    check(custom.passes.size() == 1 && custom.materials[0].shader == "effects/opacity",
          "project graph was replaced");
}
} // namespace

int main(int argc, char** argv) {
    test_library_paths();
    fs::VFS vfs;
    vfs.TrackRequiredReads("/assets");
    WPImageEffect effect;
    check(!effect.FromJson(Json { { "file", "effects/blur/effect.json" } }, vfs) &&
              vfs.FinishTrackingReads() == "missing file: /assets/effects/blur/effect.json",
          "a missing effect must report its path");
    if (argc == 2) {
        check(vfs.Mount("/assets", std::make_unique<fs::SharedAssetsFs>(argv[1]), "assets"),
              "cannot mount asset library");
        test_feedback(vfs);
        test_conditions(vfs);
        test_overrides(vfs);
    }
}
