#include "YoloInfer.h"
#include <iostream>
#include <chrono>

// Fill in the full 80 COCO class names — this is just enough to compile
static const std::vector<std::string> COCO_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light" /* ...rest of the 80 */
};

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image_path>\n";
        return 1;
    }

    cv::Mat frame = cv::imread(argv[1]);
    if (frame.empty()) {
        std::cerr << "Failed to load image: " << argv[1] << "\n";
        return 1;
    }

    YoloInfer detector("models/yolov8n.onnx");

    auto start = std::chrono::high_resolution_clock::now();
    auto detections = detector.infer(frame);
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "Inference took " << ms << " ms, "
              << detections.size() << " detections\n";

    for (const auto& d : detections) {
        cv::rectangle(frame, d.box, cv::Scalar(0, 255, 0), 2);
        std::string label = (d.class_id < static_cast<int>(COCO_CLASSES.size()))
            ? COCO_CLASSES[d.class_id] : std::to_string(d.class_id);
        cv::putText(frame, label + " " + std::to_string(d.confidence).substr(0, 4),
                    cv::Point(d.box.x, d.box.y - 8),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
    }

    cv::imwrite("output_cpp.jpg", frame);
    std::cout << "Saved output_cpp.jpg\n";
    return 0;
}