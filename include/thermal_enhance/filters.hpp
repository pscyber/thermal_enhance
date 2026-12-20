// 空间域滤波算子：引导滤波（分解 + 增益掩膜）、CLAHE。
//
// 参考：N. Liu, D. Zhao, "Detail enhancement for high-dynamic-range infrared images
// based on guided image filter", Infrared Physics & Technology 67 (2014) 138-147。
// 该文用引导滤波同时干两件事：
//   1) 保边分解出 base / detail（替代双边滤波，且没有梯度翻转伪影）；
//   2) 用引导滤波的核权重量纲构造**增益掩膜** W，替代 BF&DDE 里"双边滤波归一化权重"
//      充当的自适应增益 mask —— 于是整条链路不再需要双边滤波。
#pragma once

#include <opencv2/core.hpp>

namespace thermal_enhance {

/// 单通道引导滤波（He et al. 2010），输入输出均为 CV_32FC1。
///
/// 以自身为引导图时等价于保边平滑：平坦区按方差自适应平均（去随机噪声），
/// 边缘处保持梯度不变。
/// @param guide  引导图 CV_32FC1
/// @param src    待滤波图 CV_32FC1
/// @param radius 窗口半径
/// @param eps    正则项，越大越平滑
cv::Mat guided_filter(const cv::Mat& guide, const cv::Mat& src, int radius, double eps);

/// 增益掩膜 W（论文 Eq.8），输入输出均为 CV_32FC1：
///
///     W(i,j) = (1/|w|) * Σ_{(m,n)∈w_ij} (I(i,j) - mu_{m,n})² / (σ²_{m,n} + eps)
///
/// 其中 w_ij 是以 (i,j) 为中心的窗口（半径 radius，论文取 1 → 3x3），mu/σ² 是
/// 以 (m,n) 为中心的窗口内引导图的均值/方差。它由引导滤波的核权重（Eq.4）化简而来：
/// 平坦区 W≈0（背景/噪声，应压制），高反差结构 W 大（细节，应放大）。
/// eps 与分解时用的 eps 相互独立：它是"哪些算细节"的判据，越小判为细节的区域越大。
///
/// 内部先把引导图减整帧均值再算（方差对平移不变），避免 float32 下 corr − mean² 的
/// 相消误差——原始计数在几千量级，平坦区方差只有 ~100 counts²。
cv::Mat guided_gain_mask(const cv::Mat& guide_f32, int radius, double eps);

/// 局部（空间）熵图：以 (x,y) 为中心的 (2r+1)² 窗内灰度分布的归一化熵，∈[0,1]。
///
///     E(x,y) = −Σ_k p_k·log₂ p_k / log₂(bins)，  p_k = 窗内第 k 个量化灰级所占比例
///
/// 纹理/结构多的位置 E 大，平坦位置 E≈0（红外图 85% 是平坦区，E 中位数接近 0）。
/// 它作为"该处有没有信息"的判据，用来门控后续的局部对比增强，避免把平坦区噪声也放大。
cv::Mat local_entropy(const cv::Mat& gray_u8, int radius, int bins);

/// 空间熵增强（融合之后的最后一步）：熵门控的引导滤波局部对比。
///
///     s   = clip((fused − lo)/(hi − lo))·255            // 线性定标（不改信噪比）
///     g   = clip(E / entropy_ref, 0, 1)                 // 熵门控：平坦区 g≈0
///     out = s + strength · g · (s − guidedFilter(s))    // 只提"有结构处"的局部对比
///
/// 相比全局直方图均衡/LEWHE：后者按灰度投票，平坦区的灰度级也被纹理区共用，
/// 实测会把平坦区噪声拉高 2~4 倍；这里用局部熵门控，平坦区基本不动
/// （实测梯度 +55%、平坦区噪声 +2%、亮边过冲 3.2%→4.1%）。
///
/// @param mask 可选屏蔽掩膜（CV_8UC1，0=屏蔽）：被屏蔽的像素（异常热源/冷源）不做局部
///             对比增强（门控直接置 0，只保留定标后的原样像素）。
cv::Mat apply_entropy_enhance(const cv::Mat& src_u8, const cv::Mat& entropy, double strength,
                              double entropy_ref, int guided_radius, double guided_eps,
                              const cv::Mat& mask = cv::Mat());

/// 限制对比度的自适应直方图均衡（CLAHE），输入输出均为 CV_8UC1。
/// ⑧ 基底层在融合前做一次（`--no-base-clahe` 可关）。
cv::Mat apply_clahe(const cv::Mat& src_u8, double clip_limit, int tile_grid);

}  // namespace thermal_enhance
