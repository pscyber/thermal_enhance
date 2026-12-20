// 红外图像增强主管线。
//
// 处理流程（Liu & Zhao 2014：全靠**引导滤波**，不再有双边滤波）：
//   ①' 增益掩膜             → 由引导滤波的核权重量纲构造 W（论文 Eq.8），细节层增益 = a·W + b
//   ② 基底层                → 自引导滤波（guide = src = 原始图）
//   ③ 分层                  → 细节层 detail = 原始 - base（16 bit 原始域）
//   ④ 基底层缩放            → 异常热源/冷源掩膜 → σ 剔除 + 16 帧滑窗均值定标，压到 [0, 153]
//   ④' 细节层 FPN 第一段    → 前 50 帧：相邻像素差分时间统计（Liu 2019 SBNUC），缩放之前
//   ⑤ 细节层 FPN 第二段     → 第 50 帧起：时间最小值(lag 5 帧) + EMA(0.995/0.005)，有符号浮点域
//   ⑥ 细节层缩放            → σ 剔除 + 16 帧滑窗均值定标，压到 [0, 97.5] 再放大 2.4
//   ⑦ 细节层增益 + 引导滤波 → 乘增益掩膜（自适应放大/压制）+ 引导滤波去随机噪声
//   ⑧ 基底层 CLAHE          → 融合前提局部对比（--no-base-clahe 关闭）
//   ⑨ 融合                  → base × 0.6 + detail × 0.4
//   ⑩ 空间熵增强            → σ剔除+滑窗定标到 0~255，再熵门控的局部对比增强
#pragma once

#include <opencv2/core.hpp>

#include "thermal_enhance/config.hpp"
#include "thermal_enhance/outlier_mask.hpp"
#include "thermal_enhance/sbnuc.hpp"
#include "thermal_enhance/temporal.hpp"

namespace thermal_enhance {

/// 单帧的中间结果，仅用于调试与可视化，不参与计算。
struct FrameDebug {
  cv::Mat fpn;                  ///< CV_8UC1 细节层 FPN 估计（前 50 帧=SBNUC，之后=相邻帧 EMA）
  cv::Mat gain_mask;            ///< CV_32FC1 增益掩膜 W（论文 Eq.8，引导滤波核权重量纲）
  cv::Mat gain;                 ///< CV_32FC1 细节层实际增益 = a·clip(W,0,W_max)+b
  cv::Mat gain_u8;              ///< CV_8UC1 增益的显示版（×70，0.2→14、3.4→238）
  cv::Mat base_u16;             ///< CV_16UC1 基底层
  cv::Mat detail_signed;        ///< CV_16SC1 细节层（原始域）
  cv::Mat base_scaled;          ///< CV_8UC1 缩放后的基底层
  cv::Mat detail_fpn;           ///< CV_32FC1 细节层 FPN 估计（缩放前扣掉的那张）
  cv::Mat detail_clean;         ///< CV_32FC1 扣掉 FPN 后的细节层（进缩放的）
  cv::Mat detail_scaled;        ///< CV_8UC1 缩放并放大后的细节层
  cv::Mat detail_denoised;      ///< CV_8UC1 扣除 FPN 后的细节层
  cv::Mat detail_guided;        ///< CV_8UC1 增益补偿 + 引导滤波后的细节层
  cv::Mat base_mask;            ///< CV_8UC1 基底层异常热源/冷源屏蔽掩膜（255=保留，0=屏蔽）
  cv::Mat base_final;           ///< CV_8UC1 进融合的基底层（缩放后；不再做 CLAHE）
  cv::Mat entropy;              ///< CV_32FC1 局部熵图（⑩ 的门控，∈[0,1]）
  cv::Mat final_image;          ///< CV_8UC1 ⑩ 空间熵增强后的最终输出
  double final_lower = 0.0;     ///< ⑩ 定标下界（σ 剔除 + 滑窗均值）
  double final_upper = 0.0;     ///< ⑩ 定标上界
  double base_lower = 0.0;      ///< 基底层缩放下界（滑窗均值）
  double base_upper = 0.0;      ///< 基底层缩放上界（滑窗均值）
  double detail_lower = 0.0;    ///< 细节层缩放下界（滑窗均值）
  double detail_upper = 0.0;    ///< 细节层缩放上界（滑窗均值）
  double guided_lower = 0.0;    ///< ⑦ 增益后细节层的归一化下界（σ 剔除 + 滑窗均值）
  double guided_upper = 0.0;    ///< ⑦ 增益后细节层的归一化上界
  double change_energy = 0.0;   ///< 帧间变化能量（FPN 更新门限）
};

/// 帧间状态机 + 处理管线。必须按时间顺序逐帧调用 process()。
class ThermalEnhancer {
 public:
  explicit ThermalEnhancer(const PipelineConfig& config = PipelineConfig());

  /// 处理一帧 16 位单通道原始图像，返回 8 位增强结果。
  cv::Mat process(const cv::Mat& raw_u16);

  const FrameDebug& debug() const { return debug_; }
  const PipelineConfig& config() const { return config_; }
  /// 初始 FPN 是否已经建立并交接给「相邻帧 EMA」跟踪（SBNUC 阶段结束时置真）。
  bool fpn_initialized() const { return fpn_initialized_; }
  int frame_count() const { return frame_count_; }

  /// 清空所有帧间状态（换场景/重新开始一段序列时调用）。
  void reset();

 private:
  /// 线性映射到 [0, output_max] 并饱和裁剪，输出 CV_8UC1。
  static cv::Mat scale_to_range(const cv::Mat& source, double lower, double upper,
                                double output_max);
  /// 同上，但输出 CV_32FC1 的 [0, 1]（细节层在引导滤波前用，保持浮点精度）。
  static cv::Mat scale_to_unit(const cv::Mat& source, double lower, double upper);

  PipelineConfig config_;
  SbnucFpnEstimator detail_sbnuc_;
  TemporalRangeEstimator base_range_;
  TemporalRangeEstimator detail_range_;
  /// ⑦ 增益后细节层的归一化区间（16 帧滑窗平均的 min/max）：观感与逐帧 min-max 一致，
  /// 但缩放系数不再随单帧极值跳动。
  TemporalMinMaxEstimator detail_guided_range_;
  /// ⑩ 融合结果的定标区间（σ 剔除 + 16 帧滑窗均值）。
  TemporalRangeEstimator final_range_;
  FixedPatternNoiseEstimator fixed_pattern_noise_;
  FrameDebug debug_;
  /// SBNUC 最后一帧估出来的 n（有符号浮点、counts），交给第二段 EMA 当初值。
  cv::Mat pending_fpn_;
  int frame_count_ = 0;
  bool fpn_seeded_ = false;
  bool fpn_initialized_ = false;
};

}  // namespace thermal_enhance
