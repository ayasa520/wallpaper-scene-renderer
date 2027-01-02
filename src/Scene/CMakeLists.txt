set(LIB_NAME wpScene)

add_library(${LIB_NAME}
STATIC

Scene.cpp
SceneCamera.cpp
SceneLight.cpp
SceneDestinationTarget.cpp
SceneDraw.cpp
SceneFrustum.cpp
SceneImageEffectLayer.cpp
SceneImageSource.cpp
SceneIndexArray.cpp
SceneModelData.cpp
SceneMotionPath.cpp
SceneNode.cpp
SceneResidency.cpp
SceneTransform.cpp
SceneVertexArray.cpp
SceneShader.cpp
SceneShapeGeometry.cpp
)

target_link_libraries(${LIB_NAME}
PUBLIC
    wpUtils
    nlohmann_json
PRIVATE
    wpFs
    wpParticle
)
target_include_directories(${LIB_NAME} PUBLIC include PRIVATE include/Scene)
target_compile_options(${LIB_NAME} PRIVATE ${warn_opts})
set_property(TARGET ${LIB_NAME} PROPERTY POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
  add_executable(scene_identity_test tests/scene_identity_test.cpp)
  # Scene.h reaches into parser-side types (script host, text runtime state), so the test
  # links the full renderer library; wescene-renderer is defined later in src/CMakeLists.txt,
  # which is fine because CMake resolves target references at generate time.
  target_link_libraries(scene_identity_test PRIVATE ${LIB_NAME} wescene-renderer)
  target_include_directories(scene_identity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  add_test(NAME scene_identity COMMAND scene_identity_test)

  add_executable(script_options_test tests/script_options_test.cpp)
  target_link_libraries(script_options_test PRIVATE ${LIB_NAME} wescene-renderer)
  target_include_directories(script_options_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  add_test(NAME script_options COMMAND script_options_test)

  add_executable(puppet_playback_test tests/puppet_playback_test.cpp)
  target_link_libraries(puppet_playback_test PRIVATE wescene-renderer)
  target_include_directories(puppet_playback_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  add_test(NAME puppet_playback COMMAND puppet_playback_test)

  add_executable(model_animation_test tests/model_animation_test.cpp)
  target_link_libraries(model_animation_test PRIVATE wescene-renderer wpScene wpFs wpParticle)
  add_test(NAME model_animation COMMAND model_animation_test)

  add_executable(motion_path_test tests/motion_path_test.cpp)
  target_link_libraries(motion_path_test PRIVATE wescene-renderer wpScene wpFs wpParticle)
  add_test(NAME motion_path COMMAND motion_path_test)

  add_executable(shader_compat_test tests/shader_compat_test.cpp)
  target_link_libraries(shader_compat_test PRIVATE wescene-renderer ${LIB_NAME} wescene-renderer wpFs wpVulkan wpParticle)
  target_include_directories(shader_compat_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  add_test(NAME shader_compat COMMAND shader_compat_test)

  add_executable(library_texture_test tests/library_texture_test.cpp)
  target_link_libraries(library_texture_test PRIVATE ${LIB_NAME} wescene-renderer wpFs)
  target_include_directories(library_texture_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  add_test(NAME library_texture COMMAND library_texture_test)

  add_executable(package_assets_test tests/package_assets_test.cpp)
  target_link_libraries(package_assets_test PRIVATE wescene-renderer wpFs wpAudio)
  target_include_directories(package_assets_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  add_test(NAME package_assets COMMAND package_assets_test)

  add_executable(particle_inputs_test tests/particle_inputs_test.cpp)
  target_link_libraries(particle_inputs_test PRIVATE ${LIB_NAME} wescene-renderer wpParticle)
  target_include_directories(particle_inputs_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  add_test(NAME particle_inputs COMMAND particle_inputs_test)

  add_executable(library_effect_test tests/library_effect_test.cpp)
  # Effect routing calls scene helpers that also use the renderer's image and script services.
  target_link_libraries(library_effect_test PRIVATE wescene-renderer ${LIB_NAME} wescene-renderer wpFs)
  target_include_directories(library_effect_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
  add_test(NAME library_effect COMMAND library_effect_test)
endif()
