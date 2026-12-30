# The python3 of the shell. Without this, CMake can take another version from the PATH.
if(NOT DEFINED Python_EXECUTABLE AND NOT SKBUILD)
    find_program(Python_EXECUTABLE python3 REQUIRED)
endif()
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(${PROJECT_NAME}_python NB_STATIC bindings.cpp)
target_link_libraries(${PROJECT_NAME}_python PRIVATE ${PROJECT_NAME})
# The build tree has the same layout as the installed package, so the tests need no installation.
set_target_properties(${PROJECT_NAME}_python PROPERTIES
                      OUTPUT_NAME _core
                      LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/voxelrake)
configure_file(voxelrake/__init__.py ${CMAKE_CURRENT_BINARY_DIR}/voxelrake/__init__.py COPYONLY)
if(SKBUILD)
    install(TARGETS ${PROJECT_NAME}_python LIBRARY DESTINATION voxelrake)
endif()

if(VR_TESTS)
    add_test(NAME "the Python module" COMMAND ${Python_EXECUTABLE} -B
                                              ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_voxelrake.py)
    set_tests_properties("the Python module" PROPERTIES LABELS gpu RUN_SERIAL TRUE
                         ENVIRONMENT PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR})
endif()
