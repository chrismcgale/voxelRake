include(Catch)

add_executable(host_tests host/test_voxel_key.cpp host/test_cpu_voxel_filter.cpp host/test_readers.cpp
                          host/test_cpu_ground.cpp host/test_cpu_clusters.cpp
                          host/test_cpu_boxes.cpp)
target_include_directories(host_tests PRIVATE .)
target_link_libraries(host_tests PRIVATE ${PROJECT_NAME}_io host_warnings Catch2::Catch2WithMain)
catch_discover_tests(host_tests PROPERTIES LABELS host)

if(VR_CUDA)
    add_executable(gpu_tests gpu/test_primitives.cpp gpu/test_voxel_filter.cpp gpu/test_ground.cpp
                             gpu/test_clusters.cpp gpu/test_boxes.cpp
                             gpu/test_object_detector.cpp)
    target_include_directories(gpu_tests PRIVATE .)
    target_link_libraries(gpu_tests PRIVATE ${PROJECT_NAME} ${PROJECT_NAME}_io host_warnings
                                            Catch2::Catch2WithMain)
    if(TARGET ${PROJECT_NAME}_cub)
        target_link_libraries(gpu_tests PRIVATE ${PROJECT_NAME}_cub)
        target_compile_definitions(gpu_tests PRIVATE HAVE_CUB_REFERENCE)
    endif()
    # The compile-only CI job has no GPU, so test discovery must not run at build time.
    catch_discover_tests(gpu_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu RUN_SERIAL TRUE)
endif()
