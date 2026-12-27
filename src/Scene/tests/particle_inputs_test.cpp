#include "WPParticleParser.hpp"

#include <array>
#include <bit>
#include <cmath>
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

Particle sample_operator(nlohmann::json settings, float age, float duration = 4.0f) {
    auto op = WPParticleParser::genParticleOperatorOp(settings, {});
    check(static_cast<bool>(op), "operator missing");
    std::array<Particle, 1> particles {};
    auto& p = particles[0];
    p.init.lifetime = duration;
    p.lifetime = duration - age;
    std::array<ParticleControlpoint, 1> points {};
    op(ParticleInfo { particles, points, 17.0, 1.0 / 30.0 });
    return p;
}

void test_oscillation() {
    nlohmann::json osc = {
        { "name", "oscillatealpha" }, { "scalemin", 0.25 }, { "scalemax", 0.25 },
        { "frequencymin", 1 }, { "frequencymax", 1 }, { "phasemin", 0 }, { "phasemax", 0 }
    };
    check(sample_operator(osc, 1).alpha == 0.25f, "default modulation lost");
    osc["blendinend"] = 1.0;
    osc["blendoutstart"] = 0.0;
    check(sample_operator(osc, 2).alpha == 0.8125f && sample_operator(osc, 1, 2).alpha == 0.8125f,
          "overlapping envelopes must multiply at the same normalized age");
    osc["name"] = "oscillatesize";
    auto half = sample_operator(osc, 2);
    check(half.size == half.init.size * 0.8125f, "size did not blend from the neutral scale");
    osc["name"] = "oscillateposition";
    osc["mask"] = "1 0 0";
    auto shifted = sample_operator(osc, 2);
    check(std::abs(shifted.position.x() - 0.0625 * (std::sin(2.0) - std::sin(2.0 - 1.0 / 30.0))) < 1e-6 &&
              shifted.position.y() == 0, "position must blend the displacement of this step");
    osc["name"] = "oscillatealpha";
    osc["blendinstart"] = 0.9;
    osc["blendinend"] = 0.25;
    osc["blendoutstart"] = 0.75;
    osc["blendoutend"] = 0.75;
    check(sample_operator(osc, 0.5).alpha == 1 && sample_operator(osc, 2).alpha == 0.25f &&
              sample_operator(osc, 3.5).alpha == 1, "reversed and zero-length blend windows changed");
    osc["blendinend"] = 0.0;
    osc["blendoutstart"] = osc["blendoutend"] = 0.0;
    check(sample_operator(osc, 2).alpha == 0.25f, "disabled envelope suppressed the oscillator");
}

void test_attraction() {
    auto p = sample_operator({ { "name", "controlpointattract" }, { "controlpoint", 0 },
                     { "offset", "100 0 0" }, { "origin", "-20 0 0" } }, 1);
    check(p.velocity.isZero(), "operator data displaced the resolved control point");
}

void test_spawn_oscillation() {
    nlohmann::json settings = {
        { "name", "oscillatealpha" }, { "scalemin", 0.25 }, { "scalemax", 1.0 },
        { "frequencymin", 0.5 }, { "frequencymax", 1.5 }, { "phasemin", 0 }, { "phasemax", 2 }
    };
    std::array<Particle, 1> particles {};
    std::array<ParticleControlpoint, 1> points {};
    for (bool size : { false, true }) {
        if (size) {
            settings["name"] = "oscillatesize";
            settings["scalemin"] = 1.0;
            settings["scalemax"] = 0.25;
        }
        const auto op = WPParticleParser::genParticleOperatorOp(settings, {});
        // Exercise the same emitter slot with different spawns, including a zero-amplitude one.
        for (float unit : { 0.5f, 0.25f, 0.0f, 1.0f }) {
            auto& p = particles.front();
            p = Particle {};
            p.remap_seed = std::bit_cast<uint32_t>(unit);
            p.init.lifetime = 10;
            p.lifetime = 8;
            op(ParticleInfo { particles, points, 17.0, 1.0 / 60.0 });
            const double wave = 0.5 + 0.5 * std::sin((0.5 + unit) * (2.0 + 2.0 * unit));
            const double expected = size ? 1.0 - 0.75 * unit * wave : 0.25 + 0.75 * unit * wave;
            const double actual = size ? p.size / p.init.size : p.alpha;
            check(std::abs(actual - expected) < 1e-6, "oscillation lost the spawn's range or phase");
        }
    }
}
} // namespace

int main() {
    test_oscillation();
    test_spawn_oscillation();
    test_attraction();
}
