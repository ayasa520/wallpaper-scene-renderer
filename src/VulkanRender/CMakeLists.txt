set(LIB_NAME wpVulkanRender)

add_library(${LIB_NAME}
STATIC
ClearPass.cpp
CompositionTarget.cpp
MipHistoryPass.cpp
CopyPass.cpp
CustomShaderPass.cpp
VolumetricsSingleFillPass.cpp
ShadowAtlasPass.cpp
ShaderDrawCore.cpp
SpriteOcclusion.cpp
MaskedDrawAttachmentCache.cpp
MaskedDrawComposite.cpp
MaskedDrawRenderer.cpp
MaskedDrawShaderContract.cpp
MaskedMeshPass.cpp
FinPass.cpp
Msaa.cpp
PrePass.cpp
RenderTargetOps.cpp
SceneToRenderGraph.cpp
TextPass.cpp
VulkanPass.cpp
VulkanRender.cpp
)

target_sources(${LIB_NAME} PRIVATE
    "$<$<CONFIG:Debug>:${CMAKE_CURRENT_SOURCE_DIR}/FrameTraceDump.cpp>"
    "$<$<CONFIG:Debug>:${CMAKE_CURRENT_SOURCE_DIR}/GpuPassProfiler.cpp>")

target_link_libraries(${LIB_NAME}
PRIVATE
	wpVulkan
    wpScene
    wpRGraph
    wpUpscale
)
target_include_directories(${LIB_NAME} PUBLIC include PRIVATE include/VulkanRender)
target_compile_options(${LIB_NAME} PRIVATE ${warn_opts} -Wno-missing-field-initializers)
set_property(TARGET ${LIB_NAME} PROPERTY POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    add_executable(composition_target_test tests/composition_target_test.cpp)
    target_link_libraries(composition_target_test PRIVATE wpVulkanRender wpVulkan wpScene wescene-renderer)
    target_include_directories(composition_target_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME composition_target COMMAND composition_target_test)

    add_executable(image_upscale_test tests/image_upscale_test.cpp)
    target_link_libraries(image_upscale_test PRIVATE wpVulkanRender wpScene wpUpscale wescene-renderer)
    add_test(NAME image_upscale COMMAND image_upscale_test)

    add_executable(layer_destination_test tests/layer_destination_test.cpp)
    target_link_libraries(layer_destination_test PRIVATE wpVulkanRender wpVulkan wpRGraph wpScene wescene-renderer)
    target_include_directories(layer_destination_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME layer_destination COMMAND layer_destination_test)
endif()
