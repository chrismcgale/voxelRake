cmake_minimum_required(VERSION 3.25)
project(voxelrake VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(host_warnings INTERFACE)
target_compile_options(host_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

# Reference backend. It needs no CUDA.
add_library(${PROJECT_NAME}_host STATIC src/cpu/status.cpp src/cpu/voxel_filter.cpp)
target_include_directories(${PROJECT_NAME}_host PUBLIC include)
target_link_libraries(${PROJECT_NAME}_host PRIVATE host_warnings)
