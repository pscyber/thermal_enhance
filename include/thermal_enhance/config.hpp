// 红外图像增强流水线的全部可调参数。
//
// 参数默认值即第一版（v1）算法参数，与 ros_img_process1/image_subscriber.cpp
// 中的硬编码数值保持一致，便于结果复现与对照。后续增强版本只需在这里增删参数。
#pragma once

#include "thermal_enhance/outlier_mask.hpp"
#include "thermal_enhance/sbnuc.hpp"

namespace thermal_enhance {

struct PipelineConfig {
  // ---------------------------------------------------------------- 输出
  /// 处理帧数到达该值时打印一次 FPN 收敛信息（0 表示不打印）。
  int log_every_n_frames = 50;

  /// 细节层 FPN 去噪（缩放之前）：Liu et al. 2019 的相邻差分时间统计（SBNUC）。
  /// 细节层是 raw − base 的残差，量纲只有原始计数的 ~1/10，所以阈值默认也小 10 倍
  /// （t_max=50, t_min=5）。
  SbnucConfig detail_sbnuc;

  /// 细节层 FPN 的两段式策略（两段都在缩放之前/之后各管一段，见 pipeline.cpp）：
  ///   第一段 帧 0 .. detail_fpn_sbnuc_frames-1：论文 SBNUC（相邻差分时间统计）
  ///          在缩放之前的浮点细节层上建立初始 FPN；
  ///   第二段 从 detail_fpn_sbnuc_frames 帧起：改用「相邻帧时间最小值 + EMA」逐步更新，
  ///          EMA 初值就是第一段交接过来的那张 FPN（因此不再需要攒样本求平均的初始化）。
  /// 0 表示不做 SBNUC 阶段，全程只用相邻帧 EMA。
  int detail_fpn_sbnuc_frames = 50;

  /// 第二段「相邻帧 EMA 跟踪」是否启用（默认启用）。
  bool detail_fpn_tracking = true;

  // ------------------------------------------------------ ② 基底层
  /// 自引导滤波半径与 eps 比例：eps = ratio × 整帧方差。
  /// 局部方差远大于 eps → 保边；远小于 eps → 抹平。
  /// r=2 → 5x5 窗口；eps=ratio×整帧方差，实际起作用的是 eps，r 在 2~8 之间影响很小。
  int base_guided_radius = 2;
  double base_guided_eps_ratio = 0.05;

  // ------------------------------------------- ①' 细节层增益掩膜（引导滤波核）
  /// 增益掩膜 W 的窗口半径（论文 Eq.8 取 1 → 3x3）与判据 eps'：
  ///     W(i,j) = mean_{w_ij} [ (I(i,j) − mu)² / (σ² + eps') ]
  /// eps' = ratio × 整帧方差（与 ② 的 eps 相互独立：它决定"哪些算细节"）。
  /// 平坦区 W≈0（增益 ≈ b，压制背景噪声）；强结构区 W 大（→ a·W_max + b，放大细节）。
  ///
  /// 默认值偏离论文（eps'=0.05、a=2.5、b=0.2），原因见 README ⑦ 的实测：
  /// 论文那组参数增益是 0.2~3.2（16 倍跨度），而本序列 82% 是平坦区、13.5% 是中等纹理，
  /// 会把中等纹理压掉 2.4 倍、平坦区压掉 8 倍，细节层变成"灰底 + 边缘亮带"，
  /// 边缘附近看着像反转/描边伪影。取 eps'=0.5、a=1.5、b=0.5（增益 0.5~2.3）后
  /// 纹理与旧链持平、背景更干净、边缘更强。
  int gain_mask_radius = 1;
  double gain_mask_eps_ratio = 0.5;
  /// 细节层增益 = a · clip(W, 0, W_max) + b（论文 a=2.5, b=0.2, W_max=1.2）。
  double gain_mask_a = 1.5;
  double gain_mask_b = 0.35;
  double gain_mask_max = 1.2;

  /// 增益掩膜的施加方式：
  ///   true （默认）只乘**交流分量**：boosted = dc + gain·(detail − dc)，dc = 本帧细节层均值。
  ///        论文的 I_D 是零均值信号，乘掩膜不影响直流；而这里的细节层经过 σ 剔除缩放
  ///        （下界映射到 0）和 FPN 扣除后带着一个正的直流，直接乘掩膜会把这部分平均亮度
  ///        一起压掉 —— 实测融合图均值 65.9 → 59.1（就是“整体亮度被压低”）。
  ///   false 按论文原样整张乘：boosted = gain·detail（更暗，背景压制也更狠）。
  bool gain_mask_keep_dc = true;

  /// ④ 基底层缩放之前的异常热源/冷源屏蔽（见 outlier_mask.hpp）：
  /// 网格 max/min + 消息传递 + 阈值二值化生成掩膜，被屏蔽的像素不参与下面的缩放区间统计。
  OutlierMaskConfig outlier_mask;

  // ------------------------------------------------------ ③ 基底层缩放
  /// 滑窗帧数。
  int base_window_length = 16;
  /// sigma 剔除系数：先用 mean ± k*std 剔除离群点再统计区间。
  double base_clip_sigma = 3.0;
  /// 缩放输出上限（255 * 0.6，给细节层留出动态范围）。
  float base_output_max = 153.0f;

  // ------------------------------------------------------ ④ 细节层缩放
  int detail_window_length = 16;
  double detail_clip_sigma = 3.0;
  /// 缩放输出上限（250 * 0.39）。
  float detail_output_max = 97.5f;
  /// 缩放后的额外放大系数（原实现 new_detaily = new_detail * 2.4）。
  float detail_boost = 2.4f;

  // ------------------------------------------- ⑤ 固定图案噪声（FPN）估计
  /// FPN 第二段「时间最小值」取样的帧间隔（1 = 相邻帧，5 = 当前帧与往前第 5 帧）。
  /// 相邻帧离得太近时场景几乎没动，`min(两帧)` 会把刚出现的场景内容也当成静态写进 FPN，
  /// 下一帧再把这块场景内容扣掉 —— 细节层在运动结构上就出现正负成对的残影（看着像
  /// 梯度反转）。间隔拉到 5 帧（≈0.17 s @30fps）后场景已移开，FPN 更接近真正的固定图案。
  int fpn_frame_lag = 5;

  /// 指数滑动平均系数（新样本权重）：fpn = fpn × 0.995 + sample × 0.005。
  /// 第二段（SBNUC 交接之后）每来一帧「相邻帧时间最小值」样本就按这个权重更新一次，
  /// 时间常数 ≈ 1/0.005 = 200 帧（30 fps 下约 6.7 s），因此是“逐步收敛”。
  double fpn_ema_weight = 0.005;
  /// 帧间变化能量门限：画面运动量不足时禁止更新 FPN，避免把静态场景内容学成噪声。
  /// 量纲 = 细节层 counts × 像素数（估计器现在作用在**有符号浮点**的细节层上）：
  /// 实测本序列 lag=5 时每帧 energy ≈ 0.9e6~1.2e6，门限取 1e5（≈10 倍余量）。
  /// （原实现在 8 位缩放域，门限是 5e5；浮点域与 8 位域的换算系数约 4~5。）
  double fpn_min_change_energy = 100000.0;

  // --------------------------------------------- ⑥ 细节层增益与引导滤波
  /// 细节层引导滤波（去随机噪声、保边）：半径 + 正则项比例。
  /// eps = ratio × 归一化后细节层的方差（与 ② 基底层 eps = ratio × 整帧方差 同构）。
  /// 必须相对化：增益掩膜会把 90% 的像素压到 0，归一化后方差从 0.0086 掉到 0.0010，
  /// 固定 eps=0.04 就变成方差的 40 倍、mean_a 只有 0.015，细节层被抹平
  /// （实测 detail 边缘梯度 55 → 17、融合图梯度 10.4 → 5.9）。取 1.0 时与掩膜前的
  /// 平滑强度相当（边缘梯度 55~61），平坦区 σ 从 7.9 降到 1.5。
  int detail_guided_radius = 4;      // 9×9（原 3 → 7×7）
  double detail_guided_eps_ratio = 1.0;
  /// 增益后细节层的归一化（进引导滤波之前）：每帧取 min/max，再在最近 N 帧上取平均。
  /// **不能再用逐帧 min-max**：掩膜把 85% 像素压到直流附近后，min-max 的上下界几乎完全
  /// 由最强的那 1% 边缘像素决定，每帧缩放系数随边缘抖动 —— 实测细节层亮度帧间跳动
  /// mean|Δ| = 9.1 灰阶（滑窗平均后 0.6）。也不用 σ 剔除区间：本序列细节层是“零点被
  /// 截断的正偏分布”，±3σ 会把细节层均值抬到 105、融合图梯度飙到 25（旧链 66 / 9.9）。
  int detail_guided_window_length = 16;

  // ---------------------------------------------------- ⑧ 基底层 CLAHE（融合前）
  /// 基底层缩放后、进融合前做一次 CLAHE 提局部对比（`--no-base-clahe` 关闭）。
  bool base_clahe = true;
  /// CLAHE 限制对比度与网格尺寸（与原实现一致：1.2 / 3×3）。
  double clahe_clip_limit = 1.2;
  int clahe_tile_grid = 3;

  // --------------------------------------------- ⑩ 融合后的空间熵增强
  /// 融合之后：σ 剔除 + 滑窗定标到 [0, final_output_max]，再做"局部熵门控"的引导滤波
  /// 局部对比（只提有结构处的对比，平坦区不动）。
  bool final_enhance = true;
  /// 定标区间（与 ④⑤ 同一套机制）：σ 剔除 + 16 帧滑窗均值，避免逐帧增益抖动。
  int final_window_length = 16;
  double final_clip_sigma = 3.0;
  /// 定标后的输出上限（255 = 用满动态范围；想压回原来的亮度就调小，例如 200）。
  double final_output_max = 255.0;
  /// 局部熵图：窗口半径（3 → 7×7）、灰度量化级数。
  int final_entropy_radius = 3;
  int final_entropy_bins = 16;
  /// 熵门控门限：E ≥ entropy_ref 的位置视为"有结构"（g=1），E≈0 的平坦区完全不动。
  double final_entropy_ref = 0.15;
  /// 局部对比增益强度 λ：out = s + λ·g·(s − guidedFilter(s))。
  double final_local_contrast = 1.2;
  /// 局部对比用的引导滤波：半径与 eps（0–255 量纲）。
  int final_guided_radius = 4;
  double final_guided_eps = 15.0;

  // ------------------------------------------------------------ ⑨ 融合
  /// 基础层与细节层的线性加权相加：out = base × base_gain + detail × detail_gain。
  /// 0.6 / 0.4 对应原实现里的 `dde = liner_base*0.6 + new_detaily*0.4`。
  float fusion_base_gain = 0.6f;
  float fusion_detail_gain = 0.4f;
};

}  // namespace thermal_enhance
