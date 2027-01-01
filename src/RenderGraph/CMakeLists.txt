set(LIB_NAME wpRGraph)
add_library(${LIB_NAME}
STATIC
DependencyGraph.cpp
TexNode.cpp
PassNode.cpp
RenderGraph.cpp
)

target_link_libraries(${LIB_NAME} PUBLIC wpUtils)
target_include_directories(${LIB_NAME} PUBLIC include PRIVATE include/RenderGraph)
target_compile_options(${LIB_NAME} PRIVATE ${warn_opts})
set_property(TARGET ${LIB_NAME} PROPERTY POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    add_executable(render_graph_test tests/render_graph_test.cpp)
    target_link_libraries(render_graph_test PRIVATE wpRGraph)
    add_test(NAME render_graph COMMAND render_graph_test)
endif()
