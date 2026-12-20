#include "thermal_enhance/pipeline.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "thermal_enhance/filters.hpp"

namespace thermal_enhance {

ThermalEnhancer::ThermalEnhancer(const PipelineConfig& config)
    : config_(config),
      detail_sbnuc_(config.detail_sbnuc),
      base_range_(config.base_window_length, config.base_clip_sigma),
      detail_range_(config.detail_window_length, config.detail_clip_sigma),
      detail_guided_range_(config.detail_guided_window_length),
      final_range_(config.final_window_length, config.final_clip_sigma),
      fixed_pattern_noise_(config.fpn_ema_weight, config.fpn_min_change_energy,
                           config.fpn_frame_lag) {}

void ThermalEnhancer::reset() {
  detail_sbnuc_.reset();
  base_range_.reset();
  detail_range_.reset();
  final_range_.reset();
  detail_guided_range_.reset();
  fixed_pattern_noise_.reset();
  debug_ = FrameDebug();
  pending_fpn_.release();
  frame_count_ = 0;
  fpn_seeded_ = false;
  fpn_initialized_ = false;
}

cv::Mat ThermalEnhancer::scale_to_range(const cv::Mat& source, double lower, double upper,
                                        double output_max) {
  CV_Assert(source.channels() == 1);

  cv::Mat source_f;
  if (source.depth() == CV_32F) {
    source_f = source;
  } else {
    source.convertTo(source_f, CV_32F);
  }

  const double span = upper - lower;
  const double gain = (span > 1e-6) ? (output_max / span) : 0.0;

  cv::Mat output(source_f.size(), CV_8UC1);
  for (int y = 0; y < source_f.rows; ++y) {
    const float* source_row = source_f.ptr<float>(y);
    uint8_t* out_row = output.ptr<uint8_t>(y);
    for (int x = 0; x < source_f.cols; ++x) {
      // 线性映射后裁剪到 [0, output_max]：σ 剔除之外的离群点被压到端点。
      const double value = (static_cast<double>(source_row[x]) - lower) * gain;
      out_row[x] = cv::saturate_cast<uint8_t>(std::min(std::max(value, 0.0), output_max));
    }
  }
  return output;
}

cv::Mat ThermalEnhancer::scale_to_unit(const cv::Mat& source, double lower, double upper) {
  CV_Assert(source.channels() == 1);

  cv::Mat source_f;
  if (source.depth() == CV_32F) {
    source_f = source;
  } else {
    source.convertTo(source_f, CV_32F);
  }

  const double span = upper - lower;
  const double gain = (span > 1e-6) ? (1.0 / span) : 0.0;

  cv::Mat output(source_f.size(), CV_32FC1);
  for (int y = 0; y < source_f.rows; ++y) {
    const float* source_row = source_f.ptr<float>(y);
    float* out_row = output.ptr<float>(y);
    for (int x = 0; x < source_f.cols; ++x) {
      const double value = (static_cast<double>(source_row[x]) - lower) * gain;
      out_row[x] = static_cast<float>(std::min(std::max(value, 0.0), 1.0));
    }
  }
  return output;
}

cv::Mat ThermalEnhancer::process(const cv::Mat& raw_u16) {
  CV_Assert(raw_u16.type() == CV_16UC1);

  // ---------------- ①' 增益掩膜（论文 Eq.8，来自引导滤波核权重量纲）----------------
  // 不再做双边滤波：W 直接由引导滤波的 (I−mu)²/(σ²+eps') 给出，
  // 平坦区 ≈0（增益 → b，压制背景噪声），高反差结构大（增益 → a·W_max+b，放大细节）。
  cv::Scalar raw_mean_s, raw_std_s;
  cv::meanStdDev(raw_u16, raw_mean_s, raw_std_s);
  const double frame_variance = raw_std_s[0] * raw_std_s[0];

  cv::Mat raw_f;
  raw_u16.convertTo(raw_f, CV_32F);
  const cv::Mat gain_mask = guided_gain_mask(
      raw_f, config_.gain_mask_radius, config_.gain_mask_eps_ratio * frame_variance);

  cv::Mat gain = cv::min(gain_mask, config_.gain_mask_max) * config_.gain_mask_a;
  gain += config_.gain_mask_b;

  // ---------------- ② 基底层：自引导滤波（guide = src = 原始图）----------------
  // eps 随整帧方差自适应；先减整帧均值再滤波，避免 float32 下 corr - mean² 的相消误差
  // （原始计数有几千）。
  cv::Mat raw_centered;
  raw_u16.convertTo(raw_centered, CV_32F, 1.0, -raw_mean_s[0]);
  const cv::Mat base_centered = guided_filter(
      raw_centered, raw_centered, config_.base_guided_radius,
      config_.base_guided_eps_ratio * frame_variance);
  cv::Mat base_f = base_centered + raw_mean_s[0];
  cv::Mat base_u16;
  base_f.convertTo(base_u16, CV_16U);

  // ---------------- ③ 分层：细节层 = 原始 - 基底层 ----------------
  cv::Mat raw_s16, base_s16;
  raw_u16.convertTo(raw_s16, CV_16S);
  base_u16.convertTo(base_s16, CV_16S);
  const cv::Mat detail_s16 = raw_s16 - base_s16;
  cv::Mat detail_f;
  detail_s16.convertTo(detail_f, CV_32F);

  // ---------------- ④ 基底层缩放：σ 剔除 + 滑窗均值（先屏蔽异常热源/冷源）----------------
  // 掩膜只影响缩放区间的统计，不改像素本身。
  cv::Mat base_mask;
  if (config_.outlier_mask.enabled) {
    base_mask = build_outlier_mask(base_u16, config_.outlier_mask);
  }
  const std::pair<double, double> base_bounds = base_range_.update(base_u16, base_mask);
  const cv::Mat base_scaled =
      scale_to_range(base_u16, base_bounds.first, base_bounds.second, config_.base_output_max);

  // ---------------- ④' 细节层 FPN 第一段（前 N 帧）：SBNUC，缩放之前 ----------------
  // 前 config_.detail_fpn_sbnuc_frames 帧用论文的相邻差分时间统计建立初始 FPN（有符号浮点域）。
  const bool sbnuc_phase =
      config_.detail_sbnuc.enabled && frame_count_ < config_.detail_fpn_sbnuc_frames;

  cv::Mat detail_fpn;    // 当前帧扣掉的 FPN（有符号浮点、counts；调试用）
  cv::Mat detail_clean;  // 进入缩放的细节层（有符号浮点）
  if (sbnuc_phase) {
    detail_clean = detail_sbnuc_.process(detail_f, &detail_fpn);
  } else {
    detail_clean = detail_f;
  }

  // ---------------- ⑤ 细节层 FPN 第二段（第 N 帧起）：时间最小值 + EMA ----------------
  // 也作用在有符号浮点域（缩放之前），因此：
  //   ① min(cur, ref) = FPN + min(D_cur, D_ref)，在零均值信号上没有“非负性”带来的直流偏差
  //      （在 8 位非负域里这个偏差会把估计抬到 ≈105，学到的主要是直流而不是图案）；
  //   ② 与第一段 SBNUC 的 n 同量纲，交接直接 seed，不需要量纲换算；
  //   ③ 扣完不做 max(0,·)：保留符号，避免 “detail≈FPN” 等值线变成一圈硬边。
  double change_energy = 0.0;
  if (config_.detail_fpn_tracking && !sbnuc_phase) {
    if (!fpn_seeded_) {
      if (!pending_fpn_.empty()) {
        // 用第一段（SBNUC）最后一帧估出来的 n 当初值：同量纲，直接 seed，不用换算。
        fixed_pattern_noise_.seed(pending_fpn_);
      }
      fpn_seeded_ = true;
    }
    detail_clean = fixed_pattern_noise_.process(detail_clean, &change_energy);
    fpn_initialized_ = true;
    detail_fpn = fixed_pattern_noise_.estimate();
  } else if (sbnuc_phase && !detail_fpn.empty()) {
    pending_fpn_ = detail_fpn;  // 留给第二段 seed
  }

  // ---------------- ⑥ 细节层缩放：σ 剔除 + 滑窗均值 ----------------
  const std::pair<double, double> detail_bounds = detail_range_.update(detail_clean);
  cv::Mat detail_scaled = scale_to_range(detail_clean, detail_bounds.first, detail_bounds.second,
                                         config_.detail_output_max);
  detail_scaled.convertTo(detail_scaled, CV_8U, config_.detail_boost);  // 缩放后放大
  const cv::Mat detail_denoised = detail_scaled;

  // ---------------- ⑦ 细节层增益掩膜 + 引导滤波去随机噪声 ----------------
  cv::Mat detail_f2;
  detail_denoised.convertTo(detail_f2, CV_32F);
  // 增益 = a·clip(W, 0, W_max) + b：平坦区压到 b（压噪声），强结构放大到 a·W_max+b。
  cv::Mat boosted;
  if (config_.gain_mask_keep_dc) {
    // 只乘交流分量（细节层带正直流，整张乘会把平均亮度压掉）：dc + gain·(detail − dc)。
    const double dc = cv::mean(detail_f2)[0];
    const cv::Mat ac = detail_f2 - cv::Scalar::all(dc);
    boosted = ac.mul(gain) + dc;
  } else {
    boosted = detail_f2.mul(gain);
  }

  // 归一化定标：min/max 在时间上做 16 帧滑窗平均（与 ④⑤ 同一套“滑窗稳定缩放值”思路）。
  // 不能再用逐帧 min-max：掩膜把 85% 像素压到直流附近后，上下界几乎完全由最强的那 1%
  // 边缘像素决定，每帧缩放系数随边缘抖动 → 细节层亮度帧间跳动 mean|Δ| 达 9 灰阶。
  // 也不用 σ 剔除区间：本序列细节层是“零点被截断的正偏分布”，±3σ 会把整体亮度抬到 105
  // 并让融合图梯度飙到 25（旧链是 66 / 9.9），观感对不上。
  const std::pair<double, double> guided_bounds = detail_guided_range_.update(boosted);
  const cv::Mat normalized = scale_to_unit(boosted, guided_bounds.first, guided_bounds.second);
  // eps 相对化：eps = ratio × 归一化后方差（与 ② 基底层同构）。增益掩膜会改写直方图
  // （90% 像素被压到 0），固定 eps 会让引导滤波把细节层整体抹平。
  cv::Scalar normalized_mean_s, normalized_std_s;
  cv::meanStdDev(normalized, normalized_mean_s, normalized_std_s);
  const double guided_eps =
      config_.detail_guided_eps_ratio * normalized_std_s[0] * normalized_std_s[0];
  const cv::Mat guided = guided_filter(normalized, normalized, config_.detail_guided_radius,
                                       guided_eps);
  cv::Mat detail_guided;
  guided.convertTo(detail_guided, CV_8U, 255.0);

  // ---------------- ⑧ 基底层 CLAHE（融合前）----------------
  const cv::Mat base_final =
      config_.base_clahe
          ? apply_clahe(base_scaled, config_.clahe_clip_limit, config_.clahe_tile_grid)
          : base_scaled;

  // ---------------- ⑨ 融合：base × 0.6 + detail × 0.4 ----------------
  cv::Mat base_final_f, detail_guided_f;
  base_final.convertTo(base_final_f, CV_32F, config_.fusion_base_gain);
  detail_guided.convertTo(detail_guided_f, CV_32F, config_.fusion_detail_gain);
  cv::Mat fused_f = base_final_f + detail_guided_f;

  // ---------------- ⑩ 空间熵增强（融合之后）----------------
  // ① 定标：σ 剔除 + 16 帧滑窗均值，把融合结果线性映射到 0~255
  //    （线性拉伸不改变信噪比，且滑窗保证增益不逐帧抖）
  // ② 局部熵图 E：窗内灰度分布的归一化熵，平坦区 ≈0、有结构处大
  // ③ 熵门控的引导滤波局部对比：out = s + λ·clip(E/ref,0,1)·(s − guidedFilter(s))
  cv::Mat final_image;
  double final_bounds_lo_ = 0.0;
  double final_bounds_hi_ = 0.0;
  if (config_.final_enhance) {
    // 定标区间同样排除异常热源/冷源（复用 ④ 的 base_mask），否则极值会把正常场景压扁
    const std::pair<double, double> final_bounds = final_range_.update(fused_f, base_mask);
    const cv::Mat stretched = scale_to_range(fused_f, final_bounds.first, final_bounds.second,
                                          config_.final_output_max);
    const cv::Mat entropy =
        local_entropy(stretched, config_.final_entropy_radius, config_.final_entropy_bins);
    // 熵门控局部对比：被屏蔽的区域不做增强（mask 传入）
    final_image = apply_entropy_enhance(stretched, entropy, config_.final_local_contrast,
                                        config_.final_entropy_ref, config_.final_guided_radius,
                                        config_.final_guided_eps, base_mask);
    debug_.entropy = entropy;
    final_bounds_lo_ = final_bounds.first;
    final_bounds_hi_ = final_bounds.second;
  } else {
    fused_f.convertTo(final_image, CV_8U);
  }
  const cv::Mat fused = final_image;

  // ---------------- 调试信息 ----------------
  if (!detail_fpn.empty()) {
    // FPN 现在是有符号浮点（counts）图：每帧单独 min-max 归一化到 8 位便于显示
    //（两段同量纲，显示方式一致；缺点是看不出绝对幅度）。
    double lo = 0.0, hi = 0.0;
    cv::minMaxLoc(detail_fpn, &lo, &hi);
    const double span = std::max(hi - lo, 1e-6);
    detail_fpn.convertTo(debug_.fpn, CV_8U, 255.0 / span, -lo * 255.0 / span);
  }
  debug_.gain_mask = gain_mask;
  debug_.gain = gain;
  gain.convertTo(debug_.gain_u8, CV_8U, 70.0);  // 显示用：0.2→14，3.4→238
  debug_.base_u16 = base_u16;
  debug_.detail_signed = detail_s16;
  debug_.base_scaled = base_scaled;
  debug_.detail_fpn = detail_fpn;
  debug_.detail_clean = detail_clean;
  debug_.detail_scaled = detail_scaled;
  debug_.detail_denoised = detail_denoised;
  debug_.detail_guided = detail_guided;
  debug_.final_image = final_image;
  debug_.base_final = base_final;
  debug_.base_mask = base_mask;
  debug_.final_lower = final_bounds_lo_;
  debug_.final_upper = final_bounds_hi_;
  debug_.base_lower = base_bounds.first;
  debug_.base_upper = base_bounds.second;
  debug_.detail_lower = detail_bounds.first;
  debug_.detail_upper = detail_bounds.second;
  debug_.guided_lower = guided_bounds.first;
  debug_.guided_upper = guided_bounds.second;
  debug_.change_energy = change_energy;

  ++frame_count_;
  return fused;
}

}  // namespace thermal_enhance
