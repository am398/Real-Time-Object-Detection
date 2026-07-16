#pragma once
#include <opencv2/opencv.hpp>
#include <gst/gst.h>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <optional>

struct QueuedFrame {
    cv::Mat frame;
    GstClockTime pts;
    GstClockTime duration;
};

// Bounded queue between the capture thread and the inference thread.
// When full, the OLDEST frame is dropped — we always want the freshest
// frame available to the inference stage, never a backlog of stale ones.
class FrameQueue {
public:
    explicit FrameQueue(size_t max_size = 2) : max_size_(max_size) {}

    void push(QueuedFrame&& item) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (queue_.size() >= max_size_) {
            queue_.pop_front();
            ++dropped_count_;
        }
        queue_.push_back(std::move(item));
        cv_.notify_one();
    }

    // Blocks until a frame is available or stop() is called (returns nullopt).
    std::optional<QueuedFrame> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return !queue_.empty() || stopped_; });
        if (queue_.empty()) return std::nullopt;
        QueuedFrame item = std::move(queue_.front());
        queue_.pop_front();
        return item;
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
        cv_.notify_all();
    }

    size_t dropped_count() const { return dropped_count_; }

private:
    std::deque<QueuedFrame> queue_;
    size_t max_size_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stopped_ = false;
    size_t dropped_count_ = 0;
};