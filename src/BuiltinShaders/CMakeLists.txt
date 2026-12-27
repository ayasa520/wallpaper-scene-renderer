# Ship source with the renderer so all frontends share the same implementation.
# Rebuild only the generated translation unit when a shader is edited.
set(builtin_shaders
    base/model_fragment_v1.h
    base/model_vertex_v1.h
    base/morph_vertex_v1.h
    common.h
    common_billboard.h
    common_blending.h
    common_blur.h
    common_composite.h
    common_depth.h
    common_fog.h
    common_foliage.h
    common_fragment.h
    common_normal.h
    common_particles.h
    common_pbr.h
    common_pbr_2.h
    common_pbr_legacy.h
    common_perspective.h
    common_scene_ssao.h
    common_softblending.h
    common_vertex.h
    common_volumetrics.h
    background.vert background.frag
    blended.vert blended.frag
    capture.vert capture.frag
    flat.vert flat.frag
    vivid_particle.h genericparticle.vert genericparticle.geom genericparticle.frag
    ribbon.vert ribbon.geom
    image.vert screen.vert
    scroll.vert scroll.frag
    cloth.vert cloth.frag
    sprite.vert sprite.frag
    classic.vert classic.frag
    copy.frag legacy.frag opacity.frag tint.frag coverage.frag
    volume_entry.vert volume_entry.frag
    volume_exit.vert volume_exit.frag
    volume_filter.vert volume_filter.frag
    volume_combine.frag
    vivid_cube.h vivid_brdf.h vivid_lighting.h vivid_layer.h vivid_skin.h vivid_morph.h vivid_surface.h
    vivid_coverage.h vivid_light_resources.h
    vivid_lit_layer.h vivid_surface_maps.h vivid_array_surface.h
    lit_image.vert lit_image.frag lit_image2.frag lit_image3.frag
    model.vert model.frag
)

# Pair public program names with reusable vertex and fragment stages. Only
# complete pairs are exposed to the material loader.
macro(effect_program program vertex fragment)
    list(APPEND builtin_shaders effects/${program}.vert effects/${program}.frag)
    if("${vertex}" STREQUAL "screen")
        set(source_effects/${program}.vert screen.vert)
    else()
        set(source_effects/${program}.vert fx/${vertex}.vert)
    endif()
    set(source_effects/${program}.frag fx/${fragment}.frag)
endmacro()
include(fx/Programs.cmake)

# The names in the manifest are virtual shader paths. Programs can share
# a physical stage, including the same fullscreen vertex and sampling code.
macro(scene_program program vertex fragment)
    set(key "programs/${program}")
    list(APPEND builtin_shaders "${key}.vert" "${key}.frag")
    set("source_${key}.vert" "${vertex}")
    set("source_${key}.frag" "${fragment}")
    if(${ARGC} GREATER 3)
        list(APPEND builtin_shaders "${key}.geom")
        set("source_${key}.geom" "${ARGV3}")
    endif()
endmacro()

file(GLOB program_groups CONFIGURE_DEPENDS "programs/*.cmake")
foreach(group IN LISTS program_groups)
    include("${group}")
endforeach()
file(GLOB_RECURSE shader_helpers CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "*.h")
list(APPEND builtin_shaders ${shader_helpers})
list(REMOVE_DUPLICATES builtin_shaders)

list(SORT builtin_shaders)
set(entries "")
set(literals "")
foreach(name IN LISTS builtin_shaders)
    if(DEFINED source_${name})
        set(path "${source_${name}}")
    else()
        set(path "${name}")
    endif()
    if(NOT DEFINED literal_${path})
        set(file "${CMAKE_CURRENT_SOURCE_DIR}/${path}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
        file(READ "${file}" content)
        string(MAKE_C_IDENTIFIER "text_${path}" symbol)
        set("literal_${path}" "${symbol}")
        string(APPEND literals "static constexpr char ${symbol}[] = R\"shader(${content})shader\";\n")
    endif()
    string(APPEND entries "    { \"${name}\", ${literal_${path}} },\n")
endforeach()
configure_file(Sources.cpp.in Sources.cpp @ONLY)
target_sources(${PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/Sources.cpp")
