set(LIB_NAME wpVulkan)

find_package(Vulkan REQUIRED)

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
TexturePixels.cpp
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
    wpVideoVulkan
)
if(HANABI_HAS_DXC)
    target_compile_definitions(${LIB_NAME} PRIVATE HANABI_HAS_DXC=1)
    target_link_libraries(${LIB_NAME} PRIVATE Hanabi::DxCompiler)
    if(TARGET HanabiVendoredDxc)
        add_dependencies(${LIB_NAME} HanabiVendoredDxc)
    endif()
endif()
target_include_directories(${LIB_NAME} PUBLIC include PRIVATE include/Vulkan include/vkk)
target_compile_definitions(${LIB_NAME} PRIVATE GST_USE_UNSTABLE_API)
target_compile_options(${LIB_NAME} PRIVATE ${warn_opts} -Wno-missing-field-initializers)
set_property(TARGET ${LIB_NAME} PROPERTY POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    add_executable(texture_pixels_test tests/texture_pixels_test.cpp)
    target_link_libraries(texture_pixels_test PRIVATE wpVulkan)
    target_include_directories(texture_pixels_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME texture_pixels COMMAND texture_pixels_test)
endif()
