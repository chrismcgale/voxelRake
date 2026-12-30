cmake_minimum_required(VERSION 3.25)
project(voxelrake VERSION 0.1.0 LANGUAGES CXX)

# A project that uses add_subdirectory gets only the library.
option(VR_CUDA "Build the device library" ON)
option(VR_CUB "Build the CUB reference for tests and benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(VR_TESTS "Build the tests (needs Catch2 3)" ${PROJECT_IS_TOP_LEVEL})
option(VR_TOOLS "Build the demo and the benchmark" ${PROJECT_IS_TOP_LEVEL})
option(VR_INSTALL "Make the install and find_package files" ${PROJECT_IS_TOP_LEVEL})
option(VR_PYTHON "Build the Python module (needs nanobind and VR_CUDA)" OFF)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(${PROJECT_NAME}_warnings INTERFACE)
target_compile_options(${PROJECT_NAME}_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
                                               $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>)

# Reference backend and readers. They need no CUDA.
add_library(${PROJECT_NAME}_host STATIC src/cpu/status.cpp src/cpu/voxel_filter.cpp
                                         src/cpu/ground.cpp src/cpu/clusters.cpp src/cpu/boxes.cpp
                                         src/cpu/object_detector.cpp src/cpu/pose.cpp
                                         src/cpu/registration.cpp src/cpu/odometry.cpp
                                         src/cpu/pose_graph.cpp src/cpu/place_finder.cpp
                                         src/cpu/mapper.cpp)
target_include_directories(${PROJECT_NAME}_host PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                                       $<INSTALL_INTERFACE:include>)
# The public headers need C++20, also in a project that uses add_subdirectory.
target_compile_features(${PROJECT_NAME}_host PUBLIC cxx_std_20)
target_link_libraries(${PROJECT_NAME}_host PRIVATE ${PROJECT_NAME}_warnings)
# The CPU and the GPU must round each float operation in the same way. See src/common.
target_compile_options(${PROJECT_NAME}_host PRIVATE -ffp-contract=off)

add_library(${PROJECT_NAME}::${PROJECT_NAME}_host ALIAS ${PROJECT_NAME}_host)

add_library(${PROJECT_NAME}_io STATIC io/boreas.cpp io/synthetic.cpp)
target_include_directories(${PROJECT_NAME}_io PUBLIC io)
target_link_libraries(${PROJECT_NAME}_io PUBLIC ${PROJECT_NAME}_host PRIVATE ${PROJECT_NAME}_warnings)

if(VR_CUDA)
    # Volta to Ampere, Jetson Orin, and the newest consumer cards. Override it for a faster build.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75 87 120)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    find_package(CUDAToolkit REQUIRED)

    add_library(${PROJECT_NAME} STATIC src/cuda/buffer.cpp src/cuda/scan.cu src/cuda/reduce.cu
                                       src/cuda/radix_sort.cu src/cuda/voxel_filter.cu
                                       src/cuda/ground.cu src/cuda/neighbour_grid.cu
                                       src/cuda/clusters.cu src/cuda/boxes.cu src/cuda/registration.cu src/cuda/odometry.cu
                                       src/cuda/object_detector.cpp src/cuda/device_aligner.cpp)
    set_source_files_properties(src/cuda/ground.cu src/cuda/clusters.cu src/cuda/boxes.cu
                                src/cuda/registration.cu src/cuda/odometry.cu PROPERTIES COMPILE_OPTIONS --fmad=false)
    target_link_libraries(${PROJECT_NAME} PUBLIC ${PROJECT_NAME}_host CUDA::cudart
                                          PRIVATE ${PROJECT_NAME}_warnings)
    add_library(${PROJECT_NAME}::${PROJECT_NAME} ALIAS ${PROJECT_NAME})
    target_compile_features(${PROJECT_NAME} PUBLIC cuda_std_20)

    if(VR_CUB)
        add_library(${PROJECT_NAME}_cub STATIC src/cub/cub_reference.cu)
        target_include_directories(${PROJECT_NAME}_cub PUBLIC src/cub)
        target_link_libraries(${PROJECT_NAME}_cub PUBLIC ${PROJECT_NAME} PRIVATE ${PROJECT_NAME}_warnings)
    endif()
endif()

if(VR_INSTALL)
    include(CMakePackageConfigHelpers)
    set(package lib/cmake/${PROJECT_NAME})
    set(targets ${PROJECT_NAME}_host ${PROJECT_NAME}_warnings)
    if(VR_CUDA)
        list(APPEND targets ${PROJECT_NAME})
    endif()
    # A project without CUDA gets only the CPU reference and its headers.
    install(DIRECTORY include/ DESTINATION include)
    install(TARGETS ${targets} EXPORT ${PROJECT_NAME}-targets ARCHIVE DESTINATION lib)
    install(EXPORT ${PROJECT_NAME}-targets NAMESPACE ${PROJECT_NAME}:: DESTINATION ${package})
    file(CONFIGURE OUTPUT ${PROJECT_NAME}-config.cmake @ONLY CONTENT [[
include(CMakeFindDependencyMacro)
if(@VR_CUDA@)
    find_dependency(CUDAToolkit)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/@PROJECT_NAME@-targets.cmake)
]])
    write_basic_package_version_file(${PROJECT_NAME}-config-version.cmake
                                     COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}-config.cmake
                  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}-config-version.cmake
            DESTINATION ${package})
endif()

if(VR_TESTS)
    enable_testing()
    find_package(Catch2 3 REQUIRED)
    add_subdirectory(tests)
endif()
if(VR_TOOLS AND VR_CUDA)
    add_subdirectory(bench)
    add_subdirectory(demo)
endif()
if(VR_PYTHON)
    if(NOT VR_CUDA)
        message(FATAL_ERROR "VR_PYTHON needs VR_CUDA=ON")
    endif()
    add_subdirectory(python)
endif()
