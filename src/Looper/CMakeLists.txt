set(LIB_NAME wpLooper)

add_library(${LIB_NAME}
STATIC
Looper.cpp
)

target_link_libraries(${LIB_NAME} PUBLIC wpUtils)
target_include_directories(${LIB_NAME} PUBLIC include PRIVATE include/Looper)
target_compile_options(${LIB_NAME} PRIVATE ${warn_opts})
set_property(TARGET ${LIB_NAME} PROPERTY POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
  add_executable(looper_delivery_test tests/looper_delivery_test.cpp)
  target_link_libraries(looper_delivery_test PRIVATE ${LIB_NAME})
  add_test(NAME looper_delivery COMMAND looper_delivery_test)
endif()
