cmake_minimum_required(VERSION 3.15)
project(yolo_infer_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0)
find_package(yaml-cpp REQUIRED)

set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "ONNX Runtime install dir")

include_directories(
    ${ONNXRUNTIME_ROOT}/include
    ${OpenCV_INCLUDE_DIRS}
    ${GST_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/include
)

link_directories(
    ${ONNXRUNTIME_ROOT}/lib
    ${GST_LIBRARY_DIRS}
)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/src/*.cpp"
)

add_executable(yolo_infer ${SOURCES})

target_compile_options(yolo_infer PRIVATE ${GST_CFLAGS_OTHER})

target_link_libraries(yolo_infer
    ${OpenCV_LIBS}
    ${GST_LIBRARIES}
    onnxruntime
    pthread
    yaml-cpp::yaml-cpp
)

set_target_properties(yolo_infer PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
)