add_executable(demo main.cpp ply.cpp)
target_link_libraries(demo PRIVATE ${PROJECT_NAME} ${PROJECT_NAME}_io ${PROJECT_NAME}_warnings)

add_executable(detect detect.cpp ply.cpp)
target_link_libraries(detect PRIVATE ${PROJECT_NAME} ${PROJECT_NAME}_io ${PROJECT_NAME}_warnings)

add_executable(odometry odometry.cpp ply.cpp)
target_link_libraries(odometry PRIVATE ${PROJECT_NAME} ${PROJECT_NAME}_io ${PROJECT_NAME}_warnings)

add_executable(slam slam.cpp ply.cpp)
target_link_libraries(slam PRIVATE ${PROJECT_NAME} ${PROJECT_NAME}_io ${PROJECT_NAME}_warnings)
