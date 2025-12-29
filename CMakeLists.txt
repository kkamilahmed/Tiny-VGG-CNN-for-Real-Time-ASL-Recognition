cmake_minimum_required(VERSION 3.10)
project(opencv_test)

set(CMAKE_CXX_STANDARD 17)

set(OpenCV_DIR "C:/opencv/build")
find_package(OpenCV REQUIRED)

add_executable(opencv_test Webcam.cpp)
target_link_libraries(opencv_test ${OpenCV_LIBS})
