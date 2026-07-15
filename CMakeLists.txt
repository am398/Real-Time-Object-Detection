cmake_minimum_required(VERSION 3.15)
project(yolo_infer_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "ONNX Runtime install dir")

include_directories(
    ${ONNXRUNTIME_ROOT}/include
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/include
)

link_directories(${ONNXRUNTIME_ROOT}/lib)

add_executable(yolo_infer
    src/main.cpp
    src/YoloInfer.cpp
)

target_link_libraries(yolo_infer
    ${OpenCV_LIBS}
    onnxruntime
)

set_target_properties(yolo_infer PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
)