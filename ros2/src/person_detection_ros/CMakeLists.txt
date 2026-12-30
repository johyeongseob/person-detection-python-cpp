cmake_minimum_required(VERSION 3.16)

project(person_detection_ros LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core videoio imgproc dnn)
# The same OpenVINO as the Phase 1 and 2 programs (and the OEP YOLOv8 node).
find_package(OpenVINO REQUIRED COMPONENTS Runtime HINTS /opt/intel/openvino/runtime/cmake)

# This repository's detector (cpp/openvino), compiled into this package.
set(REPOSITORY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
add_library(openvino_person_detector STATIC
    "${REPOSITORY_ROOT}/cpp/openvino/src/openvino_person_detector.cpp"
)
target_include_directories(openvino_person_detector PUBLIC
    "${REPOSITORY_ROOT}/cpp/openvino/include"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(openvino_person_detector PUBLIC openvino::runtime ${OpenCV_LIBS})

add_executable(person_detector src/person_detector_node.cpp)
target_link_libraries(
    person_detector
    openvino_person_detector
    rclcpp::rclcpp
    ${sensor_msgs_TARGETS}
    ${vision_msgs_TARGETS}
)
target_compile_options(person_detector PRIVATE -Wall -Wextra)

add_executable(video_publisher src/video_publisher.cpp)
target_include_directories(video_publisher PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(
    video_publisher
    rclcpp::rclcpp
    ${sensor_msgs_TARGETS}
    ${OpenCV_LIBS}
)
target_compile_options(video_publisher PRIVATE -Wall -Wextra)

add_executable(latency_monitor src/latency_monitor.cpp)
target_link_libraries(latency_monitor rclcpp::rclcpp)
target_compile_options(latency_monitor PRIVATE -Wall -Wextra)

install(TARGETS video_publisher latency_monitor person_detector DESTINATION lib/${PROJECT_NAME})

ament_package()
