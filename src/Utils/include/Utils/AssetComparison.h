#pragma once

namespace wallpaper::diagnostics
{

// Explicit, lockstep-only inputs for comparing rendered output. A reference
// run disables the built-in bundle while retaining project overrides.
#if WESCENE_ENABLE_DIAGNOSTICS
bool PreferSharedAssets();
bool IgnoreSharedAssets();
bool TraceSharedAssets();
bool HoldVideoPreroll();
#else
inline constexpr bool PreferSharedAssets() { return false; }
inline constexpr bool IgnoreSharedAssets() { return false; }
inline constexpr bool TraceSharedAssets() { return false; }
inline constexpr bool HoldVideoPreroll() { return false; }
#endif

} // namespace wallpaper::diagnostics
