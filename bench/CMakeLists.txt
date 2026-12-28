add_executable(bench main.cpp machine.cpp operations.cpp)
target_link_libraries(bench PRIVATE ${PROJECT_NAME} ${PROJECT_NAME}_io CUDA::nvml ${PROJECT_NAME}_warnings)
# A list separator would split the definition.
string(REPLACE ";" "," architectures "${CMAKE_CUDA_ARCHITECTURES}")
target_compile_definitions(bench PRIVATE NVCC_VERSION="${CMAKE_CUDA_COMPILER_VERSION}"
                                         GPU_ARCHITECTURES="${architectures}")
if(TARGET ${PROJECT_NAME}_cub)
    target_link_libraries(bench PRIVATE ${PROJECT_NAME}_cub)
    target_compile_definitions(bench PRIVATE HAVE_CUB_REFERENCE)
endif()

add_executable(stall_probe stall_probe.cpp)
target_link_libraries(stall_probe PRIVATE ${PROJECT_NAME} ${PROJECT_NAME}_warnings)
