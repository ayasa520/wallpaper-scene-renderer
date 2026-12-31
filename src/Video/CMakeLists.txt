# This target is also usable by file players without the scene graph or Vulkan.
find_package(PkgConfig REQUIRED)
pkg_check_modules(WP_VIDEO REQUIRED IMPORTED_TARGET
    gstreamer-1.0 gstreamer-video-1.0 gstreamer-app-1.0 gstreamer-allocators-1.0
    libdrm)

option(WP_VIDEO_VA "Enable VA-API video decoding when available" ON)
if(WP_VIDEO_VA)
    pkg_check_modules(WP_VA QUIET IMPORTED_TARGET gstreamer-va-1.0>=1.22 libva)
endif()

option(WP_VIDEO_CUDA "Enable NVIDIA video decoding when available" ON)
if(WP_VIDEO_CUDA)
    # The Vulkan upload path needs the CUDA loader's external memory and
    # semaphore entry points, not just support for mapping GstCudaMemory.
    pkg_check_modules(WP_CUDA QUIET IMPORTED_TARGET gstreamer-cuda-1.0>=1.26 ffnvcodec>=12.0)
endif()

add_library(wpVideo STATIC Decode.cpp DmaBufFrame.cpp)
target_include_directories(wpVideo PUBLIC include)
target_compile_features(wpVideo PUBLIC cxx_std_20)
target_link_libraries(wpVideo PUBLIC PkgConfig::WP_VIDEO)

set(video_backends "software")
if(TARGET PkgConfig::WP_VA)
    string(APPEND video_backends ", VA-API")
    target_link_libraries(wpVideo PRIVATE PkgConfig::WP_VA)
    target_compile_definitions(wpVideo PRIVATE WP_VIDEO_HAS_VA GST_USE_UNSTABLE_API)
endif()
if(TARGET PkgConfig::WP_CUDA)
    string(APPEND video_backends ", CUDA")
    target_sources(wpVideo PRIVATE CudaMemory.c CudaFrame.cpp)
    target_link_libraries(wpVideo PUBLIC PkgConfig::WP_CUDA)
    target_compile_definitions(wpVideo PUBLIC WP_VIDEO_HAS_CUDA)
endif()
message(STATUS "Video decoding: ${video_backends}")
set_property(TARGET wpVideo PROPERTY POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    add_executable(video_decode_test tests/video_decode_test.cpp)
    target_link_libraries(video_decode_test PRIVATE wpVideo)
    add_test(NAME video_decode COMMAND video_decode_test)
endif()

# The two Vulkan frontends opt in before adding this directory. A decoder-only
# client can configure wpVideo and its tests without a shader toolchain or loader.
option(WP_VIDEO_VULKAN "Build Vulkan video uploads and Anime4K kernels" OFF)
if(NOT WP_VIDEO_VULKAN)
    return()
endif()

add_library(wpVideoVulkan INTERFACE)
target_link_libraries(wpVideoVulkan INTERFACE wpVideo)
if(TARGET PkgConfig::WP_CUDA)
    target_sources(wpVideoVulkan INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/CudaVulkanBuffer.cpp")
endif()

# Keep model translation out of the playback path. Both the standalone
# video renderer and the scene renderer use the same embedded kernels.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(WP_GLSLANG NAMES glslangValidator glslang REQUIRED)
find_package(Vulkan REQUIRED)
set(upscale_shaders "${CMAKE_CURRENT_BINARY_DIR}/UpscaleShaders.inc")
add_custom_command(
    OUTPUT "${upscale_shaders}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/compile.py"
            "${WP_GLSLANG}" "${upscale_shaders}"
    DEPENDS shaders/compile.py shaders/Anime4K_Upscale_CNN_x2_S.glsl
            shaders/Anime4K_Upscale_CNN_x2_M.glsl
            shaders/Anime4K_Restore_CNN_Soft_M.glsl
            shaders/Anime4K_Restore_CNN_M.glsl
    VERBATIM)
add_library(wpUpscale STATIC Upscale.cpp "${upscale_shaders}")
target_include_directories(wpUpscale PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" PUBLIC include)
target_compile_features(wpUpscale PUBLIC cxx_std_20)
target_link_libraries(wpUpscale PUBLIC Vulkan::Vulkan)
set_property(TARGET wpUpscale PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(wpVideoVulkan INTERFACE wpUpscale)

if(BUILD_TESTING)
    add_executable(video_upscale_test tests/video_upscale_test.cpp)
    target_link_libraries(video_upscale_test PRIVATE wpUpscale PkgConfig::WP_VIDEO)
    add_test(NAME video_upscale COMMAND video_upscale_test)
endif()
