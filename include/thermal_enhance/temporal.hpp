// 时序统计与固定图案噪声（FPN）估计。
//
// 红外图像里有两类噪声/伪影：
//   1) 固定图案噪声：机芯非均匀性、镜头渐晕等随时间几乎不变的成分，
//      静态场景下会在细节层形成“贴图”，必须扣除；
//   2) 随机噪声：逐帧变化，用引导滤波在保边前提下去除。
// 本文件负责 (1) 以及动态范围统计的时序平滑。
#pragma once

#include <opencv2/core.hpp>

#include <deque>
#include <utility>

namespace thermal_enhance {

/// σ 剔除后统计区间：先用整帧 mean ± clip_sigma*std 剔除离群点，
/// 再在剩余像素上求最小值与最大值。
/// @param frame      单通道图像（CV_32FC1 或任意整数类型，内部转为 float）
/// @param clip_sigma 剔除系数
/// @param mask       可选 CV_8UC1 屏蔽掩膜：0 的像素不参与 min/max 统计
///                   （用于排除异常热源/冷源；整帧 mean/σ 仍按全图算，与原实现一致）
/// @return {min, max}
std::pair<double, double> robust_range(const cv::Mat& frame, double clip_sigma,
                                       const cv::Mat& mask = cv::Mat());

/// 滑窗范围估计器：每帧算出 σ 剔除后的 (min, max)，再在最近 N 帧上取均值。
///
/// 作用是抑制帧间缩放系数的抖动（闪烁）。基础层与细节层各持有一个实例。
class TemporalRangeEstimator {
 public:
  /// @param window_length 滑窗帧数（第一版为 16）
  /// @param clip_sigma    σ 剔除系数
  TemporalRangeEstimator(int window_length, double clip_sigma);

  /// 输入当前帧，返回本帧用于缩放的下界与上界（滑窗均值）。
  /// @param mask 可选屏蔽掩膜（CV_8UC1，0=不参与统计）
  std::pair<double, double> update(const cv::Mat& frame, const cv::Mat& mask = cv::Mat());

  void reset();

  int window_length() const { return window_length_; }
  size_t filled() const { return lower_history_.size(); }

 private:
  int window_length_;
  double clip_sigma_;
  std::deque<double> lower_history_;
  std::deque<double> upper_history_;
};

/// 滑窗极值估计器：每帧取整帧 (min, max)，再在最近 N 帧上取均值。
///
/// 与 TemporalRangeEstimator 的区别是**不做 σ 剔除**：这里要的是和逐帧 min-max 相同的
/// 观感（宽区间、低对比度），但缩放系数在时间上被 16 帧平均掉，避免逐帧 min-max 带来的
/// 亮度跳动（实测细节层均值帧间跳动 9.1 → 0.6 灰阶）。
class TemporalMinMaxEstimator {
 public:
  explicit TemporalMinMaxEstimator(int window_length);

  /// 输入当前帧，返回本帧用于归一化的 (下界, 上界)（滑窗均值）。
  std::pair<double, double> update(const cv::Mat& frame);

  void reset();

 private:
  int window_length_;
  std::deque<double> lower_history_;
  std::deque<double> upper_history_;
};

/// 固定图案噪声（FPN）估计器：隔若干帧取时间最小值 + 指数滑动平均（逐步跟踪）。
///
/// **作用在“有符号、零均值”的细节层上**（`detail = raw − base` 的浮点残差，量纲 counts），
/// 也就是 ⑤ 缩放之前，与第一段 SBNUC 同一个域。
///
/// 为什么必须在有符号域：设 detail = FPN + D（D 为场景细节），则
///     static = min(detail_t, detail_{t-lag}) = FPN + min(D_t, D_{t-lag})
///     E[static] = mean(detail) − E|Δ|/2
/// 若 detail **非负**（例如缩放后的 8 位域，直流 ≈117），则 min(D_t, D_{t-lag}) ≥ 0 恒成立，
/// 估计值会被系统性抬到“直流 − E|Δ|/2”（实测 104.6），学到的主要是直流而不是图案，
/// 扣掉它就把细节层的静态纹理与亮度一起吃掉了。放在有符号域后该偏差项只剩 −E|Δ|/2
/// 这个可测的小常数（几个 counts），且第一段 SBNUC 的 n 与本段估计同量纲，交接无需换算。
///
/// `frame_lag` 是取最小值的帧间隔：1 = 相邻帧，5 = 往前数第 5 帧。间隔越大，`min` 里
/// “两帧共有的场景细节”越少（但传感器坐标下静止的那部分纹理无论如何都会混进来）。
///
/// 初值由外部用 seed() 灌入（当前是 SBNUC 前 50 帧的估计），之后每接受一个样本就按
/// fpn = fpn × (1 - w) + sample × w 更新；只有当画面变化能量足够大时才允许更新。
class FixedPatternNoiseEstimator {
 public:
  /// @param ema_weight         指数滑动平均系数（新样本权重，当前默认 0.005）
  /// @param min_change_energy  变化能量门限（量纲 = counts × 像素数）
  /// @param frame_lag          取时间最小值的帧间隔（1 = 相邻帧，5 = 往前数第 5 帧）
  FixedPatternNoiseEstimator(double ema_weight, double min_change_energy,
                             int frame_lag = 1);

  /// 用外部给定的初始 FPN（CV_32FC1，量纲与 process() 的输入一致）做种子。
  /// 之后 EMA 从这张图继续跟踪。必须在第一次 process() 之前调用。
  void seed(const cv::Mat& fpn_f32);

  /// 输入当前帧细节层（CV_32FC1，有符号，可零均值），返回扣除 FPN 后的细节层（CV_32FC1）。
  /// @param detail_f     当前帧细节层（缩放之前的浮点残差）
  /// @param change_energy 输出参数：本帧帧间变化能量（用于日志/门限）
  cv::Mat process(const cv::Mat& detail_f, double* change_energy);

  /// 当前 FPN 估计值（CV_32FC1）。
  const cv::Mat& estimate() const { return fpn_; }
  /// 本帧送进 EMA 的原始静态样本（min(detail_t, detail_{t-lag})，CV_32FC1）。
  const cv::Mat& last_static() const { return last_static_; }
  /// 是否已经有 FPN 估计（被 seed() 灌过，或已经接受过第一个样本）。
  bool has_estimate() const { return has_estimate_; }

  void reset();

 private:
  double ema_weight_;
  double min_change_energy_;
  int frame_lag_;

  /// 最近 frame_lag 帧的细节层（front() 就是往前数第 frame_lag 帧），用于求时间最小值。
  std::deque<cv::Mat> history_;
  cv::Mat fpn_;          ///< FPN 估计（CV_32FC1，float 域累加，避免量化截断）
  cv::Mat last_static_;  ///< 本帧的原始静态估计（调试/可视化用）
  bool has_estimate_ = false;
};

}  // namespace thermal_enhance
