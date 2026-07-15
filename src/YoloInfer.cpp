#include "YoloInfer.h"
#include <algorithm>
#include <numeric>

YoloInfer::YoloInfer(const std::string& model_path, int input_size,
                       float conf_thresh, float iou_thresh)
    : env_(ORT_LOGGING_LEVEL_WARNING, "yolo_infer"),
      input_size_(input_size),
      conf_thresh_(conf_thresh),
      iou_thresh_(iou_thresh)
{
    session_options_.SetIntraOpNumThreads(1);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);

    // Grab input/output names once so we're not re-querying per frame
    auto input_name_ptr = session_->GetInputNameAllocated(0, allocator_);
    auto output_name_ptr = session_->GetOutputNameAllocated(0, allocator_);
    input_name_ = input_name_ptr.get();
    output_name_ = output_name_ptr.get();
}

std::vector<float> YoloInfer::preprocess(const cv::Mat& frame)
{
    int h = frame.rows, w = frame.cols;
    scale_ = std::min(static_cast<float>(input_size_) / h,
                       static_cast<float>(input_size_) / w);

    int nh = static_cast<int>(std::round(h * scale_));
    int nw = static_cast<int>(std::round(w * scale_));

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(nw, nh));

    int pad_h = input_size_ - nh;
    int pad_w = input_size_ - nw;
    int top = pad_h / 2, bottom = pad_h - pad_h / 2;
    int left = pad_w / 2, right = pad_w - pad_w / 2;
    pad_x_ = static_cast<float>(left);
    pad_y_ = static_cast<float>(top);

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right,
                        cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

    // HWC -> CHW
    std::vector<float> chw(3 * input_size_ * input_size_);
    std::vector<cv::Mat> channels(3);
    for (int c = 0; c < 3; ++c) {
        channels[c] = cv::Mat(input_size_, input_size_, CV_32F,
                               chw.data() + c * input_size_ * input_size_);
    }
    cv::split(rgb, channels);

    return chw;
}

std::vector<int> YoloInfer::nms(const std::vector<cv::Rect2f>& boxes,
                                  const std::vector<float>& scores)
{
    std::vector<int> idxs(boxes.size());
    std::iota(idxs.begin(), idxs.end(), 0);
    std::sort(idxs.begin(), idxs.end(),
              [&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<int> keep;
    std::vector<bool> suppressed(boxes.size(), false);

    for (size_t i = 0; i < idxs.size(); ++i) {
        int idx_i = idxs[i];
        if (suppressed[idx_i]) continue;
        keep.push_back(idx_i);

        for (size_t j = i + 1; j < idxs.size(); ++j) {
            int idx_j = idxs[j];
            if (suppressed[idx_j]) continue;

            float inter = (boxes[idx_i] & boxes[idx_j]).area();
            float uni = boxes[idx_i].area() + boxes[idx_j].area() - inter;
            float iou = uni > 0 ? inter / uni : 0.0f;

            if (iou > iou_thresh_) suppressed[idx_j] = true;
        }
    }
    return keep;
}

std::vector<Detection> YoloInfer::postprocess(const float* output_data,
                                                const std::vector<int64_t>& output_shape)
{
    // output_shape: [1, 84, 8400] -> 4 box coords + 80 class scores, per anchor
    int64_t num_attrs = output_shape[1];   // 84
    int64_t num_anchors = output_shape[2]; // 8400
    int64_t num_classes = num_attrs - 4;   // 80

    std::vector<cv::Rect2f> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    for (int64_t a = 0; a < num_anchors; ++a) {
        // data is laid out [attr][anchor], so stride between attrs is num_anchors
        float cx = output_data[0 * num_anchors + a];
        float cy = output_data[1 * num_anchors + a];
        float w  = output_data[2 * num_anchors + a];
        float h  = output_data[3 * num_anchors + a];

        float best_score = 0.0f;
        int best_class = -1;
        for (int64_t c = 0; c < num_classes; ++c) {
            float score = output_data[(4 + c) * num_anchors + a];
            if (score > best_score) {
                best_score = score;
                best_class = static_cast<int>(c);
            }
        }

        if (best_score < conf_thresh_) continue;

        float x1 = cx - w / 2.0f;
        float y1 = cy - h / 2.0f;

        // reverse letterbox: subtract padding, divide by scale
        x1 = (x1 - pad_x_) / scale_;
        y1 = (y1 - pad_y_) / scale_;
        float bw = w / scale_;
        float bh = h / scale_;

        boxes.emplace_back(x1, y1, bw, bh);
        scores.push_back(best_score);
        class_ids.push_back(best_class);
    }

    auto keep = nms(boxes, scores);

    std::vector<Detection> detections;
    detections.reserve(keep.size());
    for (int idx : keep) {
        detections.push_back({boxes[idx], scores[idx], class_ids[idx]});
    }
    return detections;
}

std::vector<Detection> YoloInfer::infer(const cv::Mat& frame)
{
    std::vector<float> input_tensor_values = preprocess(frame);

    std::array<int64_t, 4> input_shape{1, 3, input_size_, input_size_};

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_tensor_values.data(), input_tensor_values.size(),
        input_shape.data(), input_shape.size());

    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};

    auto output_tensors = session_->Run(
        Ort::RunOptions{nullptr},
        input_names, &input_tensor, 1,
        output_names, 1);

    float* output_data = output_tensors[0].GetTensorMutableData<float>();
    auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();

    return postprocess(output_data, output_shape);
}