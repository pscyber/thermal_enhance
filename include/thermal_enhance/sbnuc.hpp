// 基于「相邻像素差分时间统计」的 FPN 估计与去除（Liu et al. 2019 的 SBNUC）。
//
// 参考论文：C. Liu, X. Sui, Y. Liu, X. Kuang, G. Gu, Q. Chen,
//   "FPN estimation based nonuniformity correction for infrared imaging system",
//   Infrared Physics & Technology 96 (2019) 22-29.
//
// 思路：像元响应 U = G*V + O，FPN 就是偏置 O。同一帧内相邻像元之差
//     D^h_{i,j}(f) = U_{i,j} - U_{i,j-1} = (场景项) + (n_{i,j} - n_{i,j-1})
// 场景项随视场移动而变、FPN 的相邻差在时间上恒定，所以对 D^h、D^v 做时间统计就能
// 抠出 FPN 的相邻差。每帧按位置维护 N(接受样本数)、L(一阶滞后滤波)、Dhat(时域均值)：
//     |D(f) - Dhat(f-1)| <= T(N) 才接受（超阈值 = 场景细节/静止画面，直接丢弃）
//     L <- (1-lambda(N))*L + lambda(N)*D ;  Dhat <- [N_eff*Dhat + L]/(N_eff+1) ;  N <- N+1
// 再由相邻差递归积分回 FPN 本值（设 (0,0) 像元无噪声），最后 输入 - n。
//
// 本实现放在**细节层缩放之前**：细节层是 raw - base 的残差（有符号浮点），
// 里面同样混有固定在传感器坐标的图案，用同一套方法去掉。
#pragma once

#include <opencv2/core.hpp>

namespace thermal_enhance {

struct SbnucConfig {
  /// 阈值上限 T_max：接受样本的条件是 |D(f) - Dhat(f-1)| <= T(N)。
  /// 单位跟随输入（细节层量纲比原始计数小约 10 倍，所以默认值也小 10 倍）。
  double t_max = 50.0;
  /// 阈值下限 T_min。
  double t_min = 5.0;
  /// 阈值 / 一阶滞后系数随样本数 N 分段：N <= n1 用大阈值、lambda=1；
  /// n1 < N < n2 线性过渡；N >= n2 保持 t_min / lambda0。
  int n1 = 10;
  int n2 = 50;
  /// 一阶滞后滤波系数下限 lambda0。
  double lambda0 = 0.2;

  /// 只扣 n 的高频部分：实际扣除 n - GaussianBlur(n, lp_sigma)。
  /// <= 0 表示整张 n 都扣（论文原样）。
  double lp_sigma = 8.0;

  /// 前多少帧只估计不校正：第 0 帧的 Dhat 就是当帧相邻差，直接扣会把场景高频一起扣掉。
  int warmup_frames = 30;

  /// 累积均值的样本数上限：论文的 Dhat 是全历史均值（第 N 帧权重 1/(N+1)），
  /// 收敛后基本冻结；封顶后权重固定 1/(max_samples+1)，等价滑动窗，可以持续跟踪。
  /// <= 0 表示不封顶。
  int max_samples = 200;

  /// 直接用一阶滞后滤波值 L 作为估计（跟得更快、也更吵）。默认关。
  bool use_lag_only = false;

  /// 是否启用（关闭时 process 原样返回输入，便于对照）。
  bool enabled = true;
};

/// SBNUC FPN 估计器。必须按时间顺序逐帧调用 process()。
class SbnucFpnEstimator {
 public:
  explicit SbnucFpnEstimator(const SbnucConfig& config = SbnucConfig());

  /// 输入单通道浮点图（CV_32FC1，可有符号），返回扣除 FPN 后的图（CV_32FC1）。
  /// @param fpn_out 可选输出：本帧实际扣除的 FPN（CV_32FC1）
  cv::Mat process(const cv::Mat& input_f32, cv::Mat* fpn_out = nullptr);

  const cv::Mat& fpn() const { return fpn_; }
  const cv::Mat& integrated_fpn() const { return integrated_; }
  int frame_count() const { return frame_count_; }
  void reset();

 private:
  static void update_difference_state(const cv::Mat& u, int dy, int dx, cv::Mat& counts,
                                      cv::Mat& lag, cv::Mat& estimate,
                                      const SbnucConfig& config);
  void integrate(cv::Mat& fpn) const;
  static double threshold_of(double count, const SbnucConfig& config);
  static double lag_of(double count, const SbnucConfig& config);

  SbnucConfig config_;
  cv::Mat count_h_, lag_h_, estimate_h_;  // 与左邻之差
  cv::Mat count_v_, lag_v_, estimate_v_;  // 与上邻之差
  cv::Mat integrated_;                    // 递归积分出来的 n
  cv::Mat fpn_;                           // 实际扣除的 FPN
  int frame_count_ = 0;
};

}  // namespace thermal_enhance
