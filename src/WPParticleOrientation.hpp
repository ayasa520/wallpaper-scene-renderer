#pragma once

#include <array>
#include <cstdint>

namespace wallpaper
{
struct ParticleOrientation {
    // These values select the ORIENTATION shader variant.
    enum class Mode : uint8_t { Screen, Upright, Fixed };
    Mode mode { Mode::Screen };
    // Screen sprites use camera roll and fixed sprites use world axes when set.
    bool ignore_emitter_rotation { false };
    std::array<float, 3> axis {};

    constexpr bool UsesDynamicBasis(bool perspective_sprite) const noexcept {
        return mode == Mode::Fixed || (mode == Mode::Screen && perspective_sprite);
    }
};
} // namespace wallpaper
