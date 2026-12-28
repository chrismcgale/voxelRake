add_executable(demo main.cpp ply.cpp)
target_link_libraries(demo PRIVATE ${PROJECT_NAME} ${PROJECT_NAME}_io host_warnings)

add_executable(detect detect.cpp ply.cpp)
target_link_libraries(detect PRIVATE ${PROJECT_NAME} ${PROJECT_NAME}_io host_warnings)
