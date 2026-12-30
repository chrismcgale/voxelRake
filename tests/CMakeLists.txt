include(Catch)

add_executable(host_tests host/test_voxel_key.cpp host/test_cpu_voxel_filter.cpp host/test_readers.cpp
                          host/test_cpu_ground.cpp host/test_cpu_clusters.cpp
                          host/test_cpu_boxes.cpp host/test_cpu_registration.cpp
                          host/test_cpu_odometry.cpp host/test_pose_graph.cpp
                          host/test_mapper.cpp host/test_cloud_reader.cpp)
target_include_directories(host_tests PRIVATE . ../ros/voxelrake_ros/include)
target_link_libraries(host_tests PRIVATE ${PROJECT_NAME}_io ${PROJECT_NAME}_warnings Catch2::Catch2WithMain)
catch_discover_tests(host_tests PROPERTIES LABELS host)

# Another project can use the library, also without Catch2.
add_test(NAME "another project can use add_subdirectory"
         COMMAND ${CMAKE_CTEST_COMMAND} --build-and-test
                 ${CMAKE_CURRENT_SOURCE_DIR}/consumer ${CMAKE_CURRENT_BINARY_DIR}/consumer
                 --build-generator ${CMAKE_GENERATOR}
                 --build-options -DLIBRARY=${PROJECT_SOURCE_DIR} -DVR_CUDA=OFF
                                 -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                                 -DCMAKE_DISABLE_FIND_PACKAGE_Catch2=ON
                 --test-command consumer)
set_tests_properties("another project can use add_subdirectory" PROPERTIES LABELS host)

# The installed library works with find_package.
if(VR_INSTALL)
    set(prefix ${CMAKE_CURRENT_BINARY_DIR}/prefix)
    add_test(NAME "install the library" COMMAND ${CMAKE_COMMAND} --install ${PROJECT_BINARY_DIR}
                                                                 --prefix ${prefix})
    add_test(NAME "another project can use find_package"
             COMMAND ${CMAKE_CTEST_COMMAND} --build-and-test
                     ${CMAKE_CURRENT_SOURCE_DIR}/installed ${CMAKE_CURRENT_BINARY_DIR}/installed
                     --build-generator ${CMAKE_GENERATOR}
                     --build-options -DCMAKE_PREFIX_PATH=${prefix}
                                     -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                                     -DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}
                     --test-command on_the_cpu)
    set_tests_properties("install the library" PROPERTIES LABELS host FIXTURES_SETUP installed)
    set_tests_properties("another project can use find_package" PROPERTIES
                         LABELS host FIXTURES_REQUIRED installed)
endif()

if(VR_CUDA)
    add_executable(gpu_tests gpu/test_primitives.cpp gpu/test_voxel_filter.cpp gpu/test_ground.cpp
                             gpu/test_clusters.cpp gpu/test_boxes.cpp
                             gpu/test_object_detector.cpp gpu/test_errors.cpp gpu/test_registration.cpp
                             gpu/test_odometry.cpp gpu/test_device_aligner.cpp)
    target_include_directories(gpu_tests PRIVATE .)
    target_link_libraries(gpu_tests PRIVATE ${PROJECT_NAME} ${PROJECT_NAME}_io ${PROJECT_NAME}_warnings
                                            Catch2::Catch2WithMain)
    if(TARGET ${PROJECT_NAME}_cub)
        target_link_libraries(gpu_tests PRIVATE ${PROJECT_NAME}_cub)
        target_compile_definitions(gpu_tests PRIVATE HAVE_CUB_REFERENCE)
    endif()
    # The compile-only CI job has no GPU, so test discovery must not run at build time.
    catch_discover_tests(gpu_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu RUN_SERIAL TRUE)
endif()
