#pragma once
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <memory>

struct Detection {
    cv::Rect2f box;
    float confidence;
    int class_id;
};

class YoloInfer {
public:
    YoloInfer(const std::string& model_path, int input_size = 640,
               float conf_thresh = 0.25f, float iou_thresh = 0.45f);

    std::vector<Detection> infer(const cv::Mat& frame);

private:
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;

    Ort::AllocatorWithDefaultOptions allocator_;
    std::string input_name_;
    std::string output_name_;

    int input_size_;
    float conf_thresh_;
    float iou_thresh_;

    // letterbox params from the most recent preprocess() call,
    // needed to reverse-map boxes back to original frame size
    float scale_ = 1.0f;
    float pad_x_ = 0.0f;
    float pad_y_ = 0.0f;

    std::vector<float> preprocess(const cv::Mat& frame);
    std::vector<Detection> postprocess(const float* output_data,
                                        const std::vector<int64_t>& output_shape);
    std::vector<int> nms(const std::vector<cv::Rect2f>& boxes,
                          const std::vector<float>& scores);
};