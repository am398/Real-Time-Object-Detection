#include "YoloInfer.h"
#include "FrameQueue.h"
#include "utils/LoadClassNames.h"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/video/video.h>

#include <iostream>
#include <thread>
#include <atomic>
#include <csignal>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <chrono>


std::vector<std::string> class_names;

static std::atomic<bool> g_running{true};

void signal_handler(int) { g_running = false; }

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <v4l2 device | video file | rtsp:// url> [width] [height] [fps]\n"
                   << "  e.g. " << argv[0] << " /dev/video0 640 480 30\n"
                   << "  e.g. " << argv[0] << " test.mp4 640 480 30\n"
                   << "  e.g. " << argv[0] << " rtsp://user:pass@192.168.1.10:554/stream1 640 480 30\n";
        return 1;
    }

    std::string source = argv[1];
    int width  = (argc > 2) ? std::atoi(argv[2]) : 640;
    int height = (argc > 3) ? std::atoi(argv[3]) : 480;
    int fps    = (argc > 4) ? std::atoi(argv[4]) : 30;
    bool is_device = source.rfind("/dev/video", 0) == 0;
    bool is_rtsp   = source.rfind("rtsp://", 0) == 0;

    gst_init(&argc, &argv);

    // Load class names from the YAML file
    try
    {
        class_names = loadClassNames("models/coco.yaml");
    }
    catch(const std::exception& e)
    {
        std::cerr << "Failed to load class names: "
                << e.what() << std::endl;
        return 1;
    }

    // Both source types funnel into the SAME locked-down output format
    // (videoscale forces it), so nothing downstream needs to care whether
    // input was a webcam or a file.
    std::string locked_caps = "video/x-raw,format=BGR,width=" + std::to_string(width) +
                               ",height=" + std::to_string(height);

    std::string capture_branch;
    if (is_device) {
        capture_branch =
            "v4l2src device=" + source + " ! "
            "video/x-raw,width=" + std::to_string(width) + ",height=" + std::to_string(height) +
            ",framerate=" + std::to_string(fps) + "/1 ! "
            "videoconvert ! videoscale ! " + locked_caps + " ! "
            "appsink name=sink emit-signals=false sync=true max-buffers=1 drop=true";
    } else if (is_rtsp) {
        // latency=200 buffers a bit of jitter before it starts delivering;
        // protocols=tcp avoids the UDP port-per-stream/firewall issues that
        // are a common reason an otherwise-correct RTSP pipeline never
        // produces a single buffer. rtph264depay/h264parse/avdec_h264 are
        // named explicitly rather than left to decodebin's autoplugger,
        // which throws a generic "Internal data stream error" on some
        // RTP payloadings (this exact chain is what gst-launch-1.0 proved
        // works against this camera). Assumes an H.264 RTSP source; a
        // camera streaming H.265/MJPEG would need rtph265depay/h265parse
        // or rtpjpegdepay/jpegdec instead.
        capture_branch =
            "rtspsrc location=" + source + " latency=200 protocols=tcp ! "
            "rtph264depay ! h264parse ! avdec_h264 ! "
            "videoconvert ! videoscale ! " + locked_caps + " ! "
            "appsink name=sink emit-signals=false sync=true max-buffers=1 drop=true";
    } else {
        capture_branch =
            "filesrc location=" + source + " ! decodebin ! "
            "videoconvert ! videoscale ! " + locked_caps + " ! "
            "appsink name=sink emit-signals=false sync=true max-buffers=1 drop=true";
    }

    // appsink and appsrc are bridged ourselves (pull, infer, push) in
    // application code, not linked in any GStreamer graph. Deliberately TWO
    // separate GstPipeline objects, not one pipeline with two disjoint
    // branches: appsrc's downstream sink can't preroll until we push our
    // first buffer into it, and if it shared a pipeline with the capture
    // branch, that unmet preroll would stall the WHOLE pipeline's state
    // change — including the capture side, which has nothing to do with it.
    std::string display_branch =
        "appsrc name=src is-live=true format=time block=false ! "
        "videoconvert ! autovideosink sync=false";

    GError* error = nullptr;
    GstElement* capture_pipeline = gst_parse_launch(capture_branch.c_str(), &error);
    if (!capture_pipeline || error) {
        std::cerr << "Capture pipeline construction failed: "
                  << (error ? error->message : "unknown error") << "\n";
        if (error) g_error_free(error);
        return 1;
    }

    error = nullptr;
    GstElement* display_pipeline = gst_parse_launch(display_branch.c_str(), &error);
    if (!display_pipeline || error) {
        std::cerr << "Display pipeline construction failed: "
                  << (error ? error->message : "unknown error") << "\n";
        if (error) g_error_free(error);
        return 1;
    }

    GstElement* appsink = gst_bin_get_by_name(GST_BIN(capture_pipeline), "sink");
    GstElement* appsrc  = gst_bin_get_by_name(GST_BIN(display_pipeline), "src");

    // Authoritative video geometry, used to map GstBuffers <-> cv::Mat using
    // the ACTUAL negotiated stride (GST_VIDEO_FRAME_PLANE_STRIDE), never an
    // assumed width*3 — some formats/alignments pad rows and that silently
    // shears every row after the first if you get it wrong.
    GstVideoInfo video_info;
    gst_video_info_set_format(&video_info, GST_VIDEO_FORMAT_BGR, width, height);
    video_info.fps_n = fps;
    video_info.fps_d = 1;

    GstCaps* appsrc_caps = gst_video_info_to_caps(&video_info);
    g_object_set(appsrc, "caps", appsrc_caps, nullptr);
    gst_caps_unref(appsrc_caps);

    const GstClockTime frame_duration = gst_util_uint64_scale_int(GST_SECOND, 1, fps);

    std::signal(SIGINT, signal_handler);
    gst_element_set_state(capture_pipeline, GST_STATE_PLAYING);
    gst_element_set_state(display_pipeline, GST_STATE_PLAYING);
    // display_pipeline will sit in PAUSED (ASYNC) until the inference thread
    // pushes its first buffer into appsrc below — that's expected, not an
    // error, and does not block capture_pipeline in any way now.

    FrameQueue queue(/*max_size=*/2);
    std::unique_ptr<YoloInfer> detector;
    try {
        detector = std::make_unique<YoloInfer>("models/yolov8n.onnx");
    } catch (const std::exception& e) {
        std::cerr << "Failed to load models/yolov8n.onnx: " << e.what() << "\n"
                  << "Export it first: yolo export model=yolov8n.pt format=onnx opset=12\n";
        gst_object_unref(appsink);
        gst_object_unref(appsrc);
        gst_element_set_state(capture_pipeline, GST_STATE_NULL);
        gst_element_set_state(display_pipeline, GST_STATE_NULL);
        gst_object_unref(capture_pipeline);
        gst_object_unref(display_pipeline);
        return 1;
    }

    // --- Capture thread: pull_sample in a loop, enqueue, no heavy work here ---
    std::thread capture_thread([&]() {
        GstAppSink* sink = GST_APP_SINK(appsink);
        while (g_running) {
            GstSample* sample = gst_app_sink_try_pull_sample(sink, 100 * GST_MSECOND);
            if (!sample) {
                if (gst_app_sink_is_eos(sink)) break;
                continue; // timeout, loop again and re-check g_running
            }

            GstBuffer* buf = gst_sample_get_buffer(sample);
            GstVideoFrame vframe;
            if (gst_video_frame_map(&vframe, &video_info, buf, GST_MAP_READ)) {
                auto* plane_data = static_cast<uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&vframe, 0));
                int in_stride = GST_VIDEO_FRAME_PLANE_STRIDE(&vframe, 0);

                cv::Mat mapped(height, width, CV_8UC3, plane_data, in_stride);

                QueuedFrame qf;
                qf.frame = mapped.clone(); // tightly-packed copy, safe past unmap
                qf.pts = GST_BUFFER_PTS(buf);
                qf.duration = (GST_BUFFER_DURATION(buf) != GST_CLOCK_TIME_NONE)
                                  ? GST_BUFFER_DURATION(buf) : frame_duration;

                gst_video_frame_unmap(&vframe);
                queue.push(std::move(qf));
            }
            gst_sample_unref(sample);
        }
        queue.stop();
        std::cout << "[capture] thread exiting\n";
    });

    // --- Inference thread: pop, infer, draw, push into appsrc ---
    std::thread inference_thread([&]() {
        GstAppSrc* src = GST_APP_SRC(appsrc);
        int frame_count = 0;
        auto fps_timer_start = std::chrono::steady_clock::now();

        while (true) {
            auto item = queue.pop();
            if (!item) break; // queue was stopped

            auto detections = detector->infer(item->frame);
            for (const auto& d : detections) {
                cv::rectangle(item->frame, d.box, cv::Scalar(0, 255, 0), 2);
                std::string label =
                    (d.class_id >= 0 &&
                    d.class_id < static_cast<int>(class_names.size()))
                        ? class_names[d.class_id] : std::to_string(d.class_id);
                cv::putText(item->frame, label + " " + std::to_string(d.confidence).substr(0, 4),
                            cv::Point(d.box.x, d.box.y - 8),
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
            }

            GstBuffer* out_buf = gst_buffer_new_allocate(nullptr, GST_VIDEO_INFO_SIZE(&video_info), nullptr);
            GstVideoFrame out_vframe;
            if (gst_video_frame_map(&out_vframe, &video_info, out_buf, GST_MAP_WRITE)) {
                auto* out_plane = static_cast<uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&out_vframe, 0));
                int out_stride = GST_VIDEO_FRAME_PLANE_STRIDE(&out_vframe, 0);
                // Row-by-row copy: item->frame is tightly packed (OpenCV's
                // own layout), but the output buffer's stride may include
                // alignment padding, so the two can legitimately differ.
                for (int y = 0; y < height; ++y) {
                    std::memcpy(out_plane + y * out_stride, item->frame.ptr(y), width * 3);
                }
                gst_video_frame_unmap(&out_vframe);
            }

            GST_BUFFER_PTS(out_buf) = item->pts;
            GST_BUFFER_DURATION(out_buf) = item->duration;

            if (gst_app_src_push_buffer(src, out_buf) != GST_FLOW_OK) {
                // push_buffer takes ownership of out_buf even on failure —
                // do not unref it ourselves.
                std::cerr << "[inference] push_buffer failed\n";
                break;
            }

            if (++frame_count % 30 == 0) {
                auto now = std::chrono::steady_clock::now();
                double elapsed = std::chrono::duration<double>(now - fps_timer_start).count();
                std::cout << "[inference] ~" << (30.0 / elapsed) << " FPS (last 30 frames)\n";
                fps_timer_start = now;
            }
        }
        gst_app_src_end_of_stream(src);
        std::cout << "[inference] thread exiting, dropped " << queue.dropped_count()
                  << " frames total\n";
    });

    // --- Bus watching on the main thread: catch errors/EOS on EITHER pipeline ---
    GstBus* capture_bus = gst_element_get_bus(capture_pipeline);
    GstBus* display_bus = gst_element_get_bus(display_pipeline);

    auto check_bus = [](GstBus* bus, const char* label) -> bool {
        GstMessage* msg = gst_bus_timed_pop_filtered(bus, 50 * GST_MSECOND,
            (GstMessageType)(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
        if (!msg) return true; // no message, keep running

        bool keep_running = true;
        if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR) {
            GError* err; gchar* debug;
            gst_message_parse_error(msg, &err, &debug);
            std::cerr << "[" << label << "] Pipeline error: " << err->message << "\n";
            g_error_free(err); g_free(debug);
            keep_running = false;
        } else if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_EOS) {
            std::cout << "[" << label << "] End of stream\n";
            keep_running = false;
        }
        gst_message_unref(msg);
        return keep_running;
    };

    while (g_running) {
        if (!check_bus(capture_bus, "capture")) g_running = false;
        if (!check_bus(display_bus, "display")) g_running = false;
    }

    // --- Clean shutdown ---
    g_running = false;
    queue.stop();
    capture_thread.join();
    inference_thread.join();

    gst_object_unref(capture_bus);
    gst_object_unref(display_bus);
    gst_element_set_state(capture_pipeline, GST_STATE_NULL);
    gst_element_set_state(display_pipeline, GST_STATE_NULL);
    gst_object_unref(appsink);
    gst_object_unref(appsrc);
    gst_object_unref(capture_pipeline);
    gst_object_unref(display_pipeline);
    return 0;
}