#pragma once
#include <algorithm>
#include <cstdlib>
#include <string_view>
#include <filesystem>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif
#include "Core/StringHelper.hpp"

namespace wallpaper 
{
namespace platform
{

inline unsigned AvailableCpuCount() {
    const auto host = std::thread::hardware_concurrency();
    if (host <= 1) return 1;
#ifdef __linux__
    // New threads inherit the caller's affinity, which may be narrower
    // than the online CPU count in a desktop session or a container.
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0)
        return std::clamp(static_cast<unsigned>(CPU_COUNT(&allowed)), 1u, host);
#endif
    return host;
}

inline std::filesystem::path GetCachePath(std::string_view name) {
    using namespace std::filesystem;

    path p_cache;
    std::string_view home = sview_nullsafe(std::getenv("HOME"));
    if(!home.empty()) {
        std::string_view cache = sview_nullsafe(std::getenv("XDG_CACHE_HOME"));
        if(cache.empty()) 
            p_cache = path(home) / ".cache";
        else 
            p_cache = path(cache);
    }
    return p_cache / name;
}

}
}
