# This target is also usable by file players without the scene graph or Vulkan.
find_package(PkgConfig REQUIRED)
pkg_check_modules(WP_VIDEO REQUIRED IMPORTED_TARGET
    gstreamer-1.0 gstreamer-video-1.0 gstreamer-app-1.0 gstreamer-allocators-1.0
    gstreamer-cuda-1.0 gio-2.0 libdrm)

option(WP_VIDEO_VA "Enable VA-API video decoding when available" ON)
if(WP_VIDEO_VA)
    pkg_check_modules(WP_VA QUIET IMPORTED_TARGET gstreamer-va-1.0>=1.22 libva)
endif()

add_library(wpVideo STATIC Decode.cpp DmaBufFrame.cpp CudaFrame.cpp)
target_include_directories(wpVideo PUBLIC include)
target_compile_features(wpVideo PUBLIC cxx_std_20)
target_link_libraries(wpVideo PUBLIC PkgConfig::WP_VIDEO)
if(TARGET PkgConfig::WP_VA)
    target_link_libraries(wpVideo PRIVATE PkgConfig::WP_VA)
    target_compile_definitions(wpVideo PRIVATE WP_VIDEO_HAS_VA GST_USE_UNSTABLE_API)
endif()
set_property(TARGET wpVideo PROPERTY POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    add_executable(video_decode_test tests/video_decode_test.cpp)
    target_link_libraries(video_decode_test PRIVATE wpVideo)
    add_test(NAME video_decode COMMAND video_decode_test)
endif()
