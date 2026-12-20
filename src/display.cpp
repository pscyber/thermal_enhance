#include "thermal_enhance/display.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace thermal_enhance {
namespace {

// 窗口名保持固定：imshow 用不同名字等于不断新建窗口。
// 帧号叠加在图像左上角，不写进窗口名。
constexpr const char* kBaseWindow = "[1] base";
constexpr const char* kDetailWindow = "[2] detail";
constexpr const char* kFusedWindow = "[3] fused";
constexpr const char* kFpnWindow = "[4] fpn";
constexpr const char* kBaseScaledWindow = "[5] base_scaled";
constexpr const char* kDetailScaledWindow = "[6] detail_scaled";
constexpr const char* kGainWindow = "[7] gain mask";
constexpr const char* kEntropyWindow = "[8] entropy";

}  // namespace

bool PreviewDisplay::has_display() {
  const char* display = std::getenv("DISPLAY");
  const char* wayland = std::getenv("WAYLAND_DISPLAY");
  return (display != nullptr && display[0] != '\0') ||
         (wayland != nullptr && wayland[0] != '\0');
}

PreviewDisplay::PreviewDisplay(const Config& config) : config_(config) {
  if (!has_display()) {
    std::cerr << "[预览] 未检测到显示环境（DISPLAY / WAYLAND_DISPLAY 为空），"
                 "已跳过在线显示（可用 --no-show 关闭本提示）\n";
    return;
  }
  try {
    // 探测 highgui 后端是否真的可用（无后端时这里会抛异常）。
    cv::namedWindow(kFusedWindow, cv::WINDOW_NORMAL);
    cv::destroyWindow(kFusedWindow);
    enabled_ = true;
  } catch (const cv::Exception& error) {
    std::cerr << "[预览] highgui 不可用，已跳过在线显示: " << error.what() << "\n";
    enabled_ = false;
  }
}

PreviewDisplay::~PreviewDisplay() { close(); }

void PreviewDisplay::close() {
  if (!enabled_) {
    return;
  }
  try {
    cv::destroyAllWindows();
    cv::waitKey(1);
  } catch (const cv::Exception&) {
    // 关闭阶段的异常无需处理
  }
  enabled_ = false;
}

void PreviewDisplay::create_window(const std::string& title, const cv::Mat& reference,
                                   int width) {
  cv::namedWindow(title, cv::WINDOW_NORMAL);
  const double ratio = static_cast<double>(reference.rows) /
                       static_cast<double>(std::max(1, reference.cols));
  const int height = std::max(90, static_cast<int>(std::lround(width * ratio)));
  cv::resizeWindow(title, width, height);
}

void PreviewDisplay::ensure_window(const std::string& title, const cv::Mat& reference) {
  bool need_create = false;
  try {
    // 窗口不存在（或用户手动关掉）时重建，避免 imshow 用默认尺寸新建。
    need_create = cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) < 1;
  } catch (const cv::Exception&) {
    need_create = true;
  }
  if (need_create) {
    create_window(title, reference, std::max(120, config_.window_width));
  }
}

void PreviewDisplay::show_in_window(const std::string& title, const cv::Mat& image,
                                    const std::string& label, int frame_index) {
  if (image.empty() || image.type() != CV_8UC1) {
    return;
  }

  // 叠标签 + 帧号，方便肉眼确认每个窗口是哪一级输出。
  cv::Mat canvas;
  cv::cvtColor(image, canvas, cv::COLOR_GRAY2BGR);
  const std::string text = label + "  #" + std::to_string(frame_index);
  cv::putText(canvas, text, cv::Point(8, 24), cv::FONT_HERSHEY_SIMPLEX, 0.6,
              cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
  cv::imshow(title, canvas);
}

int PreviewDisplay::show(const FrameDebug& debug, const cv::Mat& fused, int frame_index,
                         int delay_ms) {
  if (!enabled_) {
    return -1;
  }

  try {
    // 融合用的基底层：base_scaled 经 CLAHE 后的 0–255 结果
    if (config_.show_base && !debug.base_final.empty()) {
      ensure_window(kBaseWindow, debug.base_final);
      show_in_window(kBaseWindow, debug.base_final, "base (CLAHE)", frame_index);
    }
    // 融合用的细节层：扣 FPN + 增益补偿 + 引导滤波后的 0–255 结果
    if (config_.show_detail && !debug.detail_guided.empty()) {
      ensure_window(kDetailWindow, debug.detail_guided);
      show_in_window(kDetailWindow, debug.detail_guided, "detail (guided)", frame_index);
    }
    // 融合结果
    if (config_.show_fused && !fused.empty()) {
      ensure_window(kFusedWindow, fused);
      show_in_window(kFusedWindow, fused, "fused", frame_index);
    }
    // 细节层 FPN 估计（仅 --detail-fpn 开启时存在）
    if (config_.show_fpn && !debug.fpn.empty()) {
      ensure_window(kFpnWindow, debug.fpn);
      show_in_window(kFpnWindow, debug.fpn, "fpn", frame_index);
    }
    // 可选：两个尚未做后处理的缩放中间量
    if (config_.show_intermediate) {
      if (!debug.base_scaled.empty()) {
        ensure_window(kBaseScaledWindow, debug.base_scaled);
        show_in_window(kBaseScaledWindow, debug.base_scaled, "base_scaled (0-153)",
                       frame_index);
      }
      if (!debug.detail_scaled.empty()) {
        ensure_window(kDetailScaledWindow, debug.detail_scaled);
        show_in_window(kDetailScaledWindow, debug.detail_scaled, "detail_scaled (pre-FPN)",
                       frame_index);
      }
      if (!debug.entropy.empty()) {
        cv::Mat entropy_u8;
        debug.entropy.convertTo(entropy_u8, CV_8U, 255.0);
        ensure_window(kEntropyWindow, entropy_u8);
        show_in_window(kEntropyWindow, entropy_u8, "local entropy (10th stage)", frame_index);
      }
      if (!debug.gain_u8.empty()) {
        ensure_window(kGainWindow, debug.gain_u8);
        show_in_window(kGainWindow, debug.gain_u8, "gain mask (x70)", frame_index);
      }
    }

    return cv::waitKey(std::max(1, delay_ms));
  } catch (const cv::Exception& error) {
    std::cerr << "[预览] 显示失败，已关闭在线显示: " << error.what() << "\n";
    close();
    return -1;
  }
}

}  // namespace thermal_enhance
