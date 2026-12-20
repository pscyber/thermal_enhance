// 在线预览：把每一级结果实时显示出来（highgui）。
//
// 默认显示三张图（窗口名固定，帧号叠加在图像左上角）：
//   [1] base    融合用的基底层（缩放后经 CLAHE，0–255）
//   [2] detail  融合用的细节层（缩放 → 扣 FPN → 增益补偿 → 引导滤波，0–255）
//   [3] fused   融合结果 = base×1.1 + detail×0.4
// 可选再显示两个中间量（--show-all-stages）：
//   [5] base_scaled    仅 σ 剔除 + 滑窗缩放、尚未 CLAHE（0–153）
//   [6] detail_scaled  仅 σ 剔除 + 滑窗缩放
//
// 无显示环境（DISPLAY / WAYLAND_DISPLAY 为空）或 highgui 后端不可用时会自动禁用，
// 不会影响正常处理与落盘。
#pragma once

#include <opencv2/core.hpp>

#include <string>

#include "thermal_enhance/pipeline.hpp"

namespace thermal_enhance {

/// 实时预览窗口管理器。
class PreviewDisplay {
 public:
  struct Config {
    bool show_base = true;          ///< [1] 融合用的基底层（0–255）
    bool show_detail = true;        ///< [2] 融合用的细节层（0–255）
    bool show_fused = true;         ///< [3] 融合结果
    bool show_fpn = true;           ///< [4] 当前 FPN 估计
    bool show_intermediate = false; ///< 额外显示 [5] base_scaled / [6] detail_scaled
    int window_width = 480;         ///< 窗口宽度（按图像宽高比自动算高度）
  };

  explicit PreviewDisplay(const Config& config);
  ~PreviewDisplay();

  PreviewDisplay(const PreviewDisplay&) = delete;
  PreviewDisplay& operator=(const PreviewDisplay&) = delete;

  /// 显示一帧。
  /// @param debug       本帧的中间结果
  /// @param fused       本帧融合输出（CV_8UC1）
  /// @param frame_index 帧序号，叠加在图像左上角
  /// @param delay_ms    waitKey 等待时间（毫秒），越大播放越慢
  /// @return waitKey 返回的按键值；未启用显示时返回 -1
  int show(const FrameDebug& debug, const cv::Mat& fused, int frame_index, int delay_ms);

  /// 当前是否真的能显示（无显示环境时为 false）。
  bool enabled() const { return enabled_; }
  /// 关闭并销毁所有窗口。
  void close();

 private:
  /// 是否检测到显示环境。
  static bool has_display();
  /// 创建（或重建）一个窗口，尺寸按参考图像宽高比确定。
  static void create_window(const std::string& title, const cv::Mat& reference, int width);
  /// 若窗口不存在或被用户关掉则重建，保证后续 imshow 落在正确尺寸的窗口中。
  void ensure_window(const std::string& title, const cv::Mat& reference);
  /// 叠加标签与帧号后显示。
  static void show_in_window(const std::string& title, const cv::Mat& image,
                             const std::string& label, int frame_index);

  Config config_;
  bool enabled_ = false;
};

}  // namespace thermal_enhance
