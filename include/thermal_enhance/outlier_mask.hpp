// 基底层异常热源 / 冷源屏蔽（移植自 T_mask 的 liner_correction1）。
//
// 目的：在计算基底层缩放区间（σ 剔除 + 16 帧滑窗的 min/max）之前，把"异常热源/冷源"
// 所在区域（热水杯、太阳、天空……）从统计里排除，避免这些极值把整帧的动态范围拉开，
// 让正常场景被压扁。
//
// 算法（与原实现一致）：
//   ① 整帧划成 grid_width×grid_height 个格子（默认 cv::Size(20,30) → 20 列 × 30 行），
//      每格取 max 与 min，得到 max_grid / min_grid（CV_16U）；
//   ② 判据：max_grid 的极差 `max(max_grid) − mean(max_grid) > hot_threshold`（默认 800）
//      → 认为存在异常热源；min_grid 的极差 `mean(min_grid) − min(min_grid) > cold_threshold`
//      → 认为存在异常冷源；
//   ③ 触发后把该网格图放到 20×30 的格子上做 `message_passing` 若干次（increase 对热源、
//      decrease 对冷源：每格取 3×3 邻域均值与自己比较，热源向外"扩散" / 冷源向内"收缩"），
//      再 INTER_LINEAR 放大回整幅尺寸，得到 field；
//   ④ 二值化（相对极值判据）：只屏蔽"离均值超过 ratio×(极值−均值)"的那一小块
//      （ratio 默认 0.75 → 只取最极端的 1/4；越小屏蔽面积越大）：
//          热源：field > mean + hot_ratio  · (max − mean)      （默认 hot_ratio  = 0.75）
//          冷源：field < mean − cold_ratio · (mean − min)      （默认 cold_ratio = 0.75）
//      mean/max/min 都在 message_passing + 放大后的 field 上取；两张掩膜相与，
//      255=保留，0=屏蔽。
//
// 掩膜只影响"缩放区间怎么统计"，不改像素本身（画面里被屏蔽的区域仍然照常显示）。
#pragma once

#include <opencv2/core.hpp>

namespace thermal_enhance {

struct OutlierMaskConfig {
  /// 网格列数 / 行数（对应原代码 cv::Size(20, 30)：宽 20、高 30）。
  int grid_width = 20;
  int grid_height = 30;
  /// 热源 / 冷源判据：网格极差超过该值才生成对应掩膜（原始 16 位计数单位）。
  double hot_range_threshold = 800.0;
  double cold_range_threshold = 800.0;
  /// message_passing 迭代次数（原实现为 7）。
  int message_passing_iterations = 7;
  /// 相对极值判据：只屏蔽"从均值往极端走了这么多比例"的区域（0.75 = 只取最极端的 1/4）。
  /// 越小 → 屏蔽面积越大；1.0 → 只剩真正达到极值的那几格。
  double hot_ratio = 0.75;
  double cold_ratio = 0.75;
  bool enabled = true;
};

/// 生成异常热源/冷源屏蔽掩膜（CV_8UC1：255=保留，0=屏蔽）。
/// @param image 基底层（CV_16UC1；也接受其它单通道整型/浮点，内部按 double 处理）
cv::Mat build_outlier_mask(const cv::Mat& image, const OutlierMaskConfig& config);

}  // namespace thermal_enhance
