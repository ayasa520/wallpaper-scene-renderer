set(LIB_NAME wpVulkan)

find_package(Vulkan REQUIRED)
pkg_check_modules(GSTREAMER REQUIRED
    gstreamer-allocators-1.0
    gstreamer-va-1.0
    libdrm
    libva)

add_library(${LIB_NAME}
STATIC
Instance.cpp
Device.cpp
GraphicsPipeline.cpp
Shader.cpp
StagingBuffer.cpp
Swapchain.cpp
VulkanExSwapchain.cpp
TextureCache.cpp
VideoTextureCache.cpp
ImmutableMeshStore.cpp
Parameters.cpp
Vma.cpp
vulkan_wrapper.cpp
)

target_link_libraries(${LIB_NAME}
PUBLIC
    spirv-reflect-static
	${Vulkan_LIBRARIES}
    wpScene
PRIVATE
    wpVideo
    ${GSTREAMER_LIBRARIES}
)
if(HANABI_HAS_DXC)
    target_compile_definitions(${LIB_NAME} PRIVATE HANABI_HAS_DXC=1)
    target_link_libraries(${LIB_NAME} PRIVATE Hanabi::DxCompiler)
    if(TARGET HanabiVendoredDxc)
        add_dependencies(${LIB_NAME} HanabiVendoredDxc)
    endif()
endif()
target_include_directories(${LIB_NAME} PUBLIC include PRIVATE include/Vulkan include/vkk ${GSTREAMER_INCLUDE_DIRS})
target_compile_definitions(${LIB_NAME} PRIVATE GST_USE_UNSTABLE_API)
target_compile_options(${LIB_NAME} PRIVATE ${warn_opts} -Wno-missing-field-initializers ${GSTREAMER_CFLAGS_OTHER})
set_property(TARGET ${LIB_NAME} PROPERTY POSITION_INDEPENDENT_CODE ON)
