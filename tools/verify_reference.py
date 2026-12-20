#!/usr/bin/env python3
"""与 C++ 实现逐式复刻的参考实现（对齐验证用）。

用途：把 C++ 版第 0 帧的中间结果与按同一套公式复刻的 Python 参考实现做逐像素比对，
确认每一步算子的实现与文档一致。

只比对序列第 0 帧：这一帧所有时序状态（滑窗均值、FPN）都退化成单帧值，
因此无需复刻跨帧逻辑即可完整校验每一级算子。

用法：
  python3 tools/verify_reference.py --times <times.txt> --images <dir> \
      --debug-dir <中间结果目录> --output-dir <输出目录>

其中中间结果目录由 `thermal_enhance --debug-dir ... --max-frames 1` 生成。
"""
import argparse
import sys

import cv2
import numpy as np


def gain_mask(img_f, radius=1, eps=None):
    """①' 增益掩膜 W（论文 Liu & Zhao 2014 Eq.8，对应 filters.cpp: guided_gain_mask）。

        W(i,j) = mean over the (2r+1)^2 windows covering (i,j) of (I - mu)^2 / (var + eps)
    """
    img = np.asarray(img_f, dtype=np.float64)
    if eps is None:
        eps = 0.05 * img.std() ** 2
    centered = img - img.mean()
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean = cv2.boxFilter(centered, cv2.CV_64F, ksize, anchor=(-1, -1), normalize=True,
                         borderType=cv2.BORDER_REFLECT)
    corr = cv2.boxFilter(centered * centered, cv2.CV_64F, ksize, anchor=(-1, -1), normalize=True,
                         borderType=cv2.BORDER_REFLECT)
    var = corr - mean * mean

    height, width = img.shape
    ys_base = np.arange(height)[:, None]
    xs_base = np.arange(width)[None, :]
    acc = np.zeros_like(centered)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            # C++ 里边界直接把窗口中心钳位到图内
            cy = np.clip(ys_base + dy, 0, height - 1)
            cx = np.clip(xs_base + dx, 0, width - 1)
            acc += (centered - mean[cy, cx]) ** 2 / (var[cy, cx] + eps)
    return acc / ksize[0] / ksize[1]


def local_entropy(img_u8, radius=3, bins=16):
    """局部熵图（对应 filters.cpp: local_entropy）。

    C++ 侧先把灰度 convertTo(CV_8U, bins/256)（四舍五入，再钳到 bins-1），
    再把窗内概率换算成 0..window 的整数计数查表求 log2 —— 这里逐式复刻（含取整），
    否则熵图的取整差异会被 ⑩ 的门控放大成 ±9 灰阶。
    """
    window = (2 * radius + 1) ** 2
    q = np.clip(np.floor(img_u8.astype(np.float32) * bins / 256.0 + 0.5).astype(np.int32),
                0, bins - 1)
    log_table = np.zeros(window + 1, np.float64)
    for n in range(1, window + 1):
        p_n = n / window
        log_table[n] = -p_n * np.log2(p_n)
    e = np.zeros(img_u8.shape, np.float32)
    for b in range(bins):
        p = box((q == b).astype(np.float32), radius)
        counts = np.clip(np.floor(p * window + 0.5).astype(np.int32), 0, window)
        e -= log_table[counts].astype(np.float32)
    return e / np.log2(bins)


def robust_range(frame, clip_sigma=3.0, mask=None):
    """σ 剔除后取 min/max（对应 temporal.cpp: robust_range）。

    mask: 可选 CV_8UC1，0 的像素不参与 min/max（异常热源/冷源屏蔽）。
    整帧 mean/σ 仍按全图算（与 C++ 实现一致）。
    """
    mean, std = frame.mean(), frame.std()
    lower, upper = mean - clip_sigma * std, mean + clip_sigma * std
    keep = (frame >= lower) & (frame <= upper)
    if mask is not None:
        keep &= (mask != 0)
    valid = frame[keep]
    return float(valid.min()), float(valid.max())


def _gridwise(img, grid_width, grid_height, take_max):
    """逐格 min/max（对应 outlier_mask.cpp: gridwise）。"""
    patch_h = img.shape[0] // grid_height
    patch_w = img.shape[1] // grid_width
    out = np.zeros((grid_height, grid_width), np.float64)
    for i in range(grid_height):
        for j in range(grid_width):
            block = img[i * patch_h:(i + 1) * patch_h, j * patch_w:(j + 1) * patch_w]
            out[i, j] = block.max() if take_max else block.min()
    return out


def _message_passing(grid, increase, iterations):
    """网格消息传递（对应 outlier_mask.cpp: message_passing）。"""
    cur = grid.copy()
    for _ in range(iterations):
        nxt = np.zeros_like(cur)
        h, w = cur.shape
        for i in range(h):
            for j in range(w):
                y0, y1 = max(0, i - 1), min(h - 1, i + 1)
                x0, x1 = max(0, j - 1), min(w - 1, j + 1)
                m = cur[y0:y1 + 1, x0:x1 + 1].mean()
                nxt[i, j] = max(m, cur[i, j]) if increase else min(m, cur[i, j])
        cur = nxt
    return cur


def _threshold_field(field, ratio, keep_low):
    """相对极值判据二值化（对应 outlier_mask.cpp: threshold_field）。

    热源(keep_low=False)：field > mean + ratio·(max−mean) → 屏蔽(0)
    冷源(keep_low=True) ：field < mean − ratio·(mean−min) → 屏蔽(0)
    """
    lo, hi = float(field.min()), float(field.max())
    mean = float(field.mean())
    thr = (mean - ratio * (mean - lo)) if keep_low else (mean + ratio * (hi - mean))
    masked = (field < thr) if keep_low else (field > thr)
    return np.where(masked, 0, 255).astype(np.uint8)


def build_outlier_mask(image_u16, grid_width=20, grid_height=30, hot_threshold=800.0,
                       cold_threshold=800.0, iterations=7, hot_ratio=0.75, cold_ratio=0.75):
    """异常热源/冷源屏蔽掩膜（对应 outlier_mask.cpp: build_outlier_mask）。"""
    mask = np.full(image_u16.shape, 255, np.uint8)
    max_grid = _gridwise(image_u16, grid_width, grid_height, True)
    if max_grid.max() - max_grid.mean() > hot_threshold:
        spread = _message_passing(max_grid, True, iterations)
        field = cv2.resize(spread, (image_u16.shape[1], image_u16.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
        mask = _threshold_field(field, hot_ratio, keep_low=False)
    min_grid = _gridwise(image_u16, grid_width, grid_height, False)
    if min_grid.mean() - min_grid.min() > cold_threshold:
        spread = _message_passing(min_grid, False, iterations)
        field = cv2.resize(spread, (image_u16.shape[1], image_u16.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
        cold = _threshold_field(field, cold_ratio, keep_low=True)
        mask = np.bitwise_and(mask, cold)
    return mask


def scale_to_range(src, lower, upper, output_max):
    """线性映射到 [0, output_max] 并裁剪（对应 pipeline.cpp: scale_to_range）。"""
    gain = output_max / (upper - lower) if upper > lower else 0.0
    return np.round(np.clip((src - lower) * gain, 0.0, output_max)).astype(np.uint8)


def box(src, radius):
    return cv2.boxFilter(src, cv2.CV_32F, (2 * radius + 1, 2 * radius + 1), anchor=(-1, -1),
                         normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_filter_1d(src, radius, eps):
    """自引导滤波（guide = src），对应 filters.cpp: guided_filter。"""
    mean_i = box(src, radius)
    var_i = box(src * src, radius) - mean_i * mean_i
    a = var_i / (var_i + eps)
    b = mean_i - a * mean_i
    return box(a, radius) * src + box(b, radius)


def guided_filter(src, radius=3, eps=0.04):
    """引导滤波（对应 filters.cpp: guided_filter），自引导。"""
    mean_i = box(src, radius)
    corr_i = box(src * src, radius)
    var_i = corr_i - mean_i * mean_i
    a = var_i / (var_i + eps)
    b = mean_i - a * mean_i
    return box(a, radius) * src + box(b, radius)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--times", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--debug-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-guided-radius", type=int, default=2)
    parser.add_argument("--base-guided-eps", type=float, default=0.05)
    parser.add_argument("--gain-radius", type=int, default=1)
    parser.add_argument("--gain-eps", type=float, default=0.5,
                        help="增益掩膜 eps' = 该值 × 整帧方差（对应 C++ --gain-eps）")
    parser.add_argument("--gain-a", type=float, default=1.5)
    parser.add_argument("--gain-b", type=float, default=0.35)
    parser.add_argument("--gain-max", type=float, default=1.2)
    parser.add_argument("--gain-mode", choices=("ac", "full"), default="ac",
                        help="增益掩膜只乘交流分量(ac，默认) 还是整张乘(full)")
    parser.add_argument("--detail-guided-eps", type=float, default=1.0,
                        help="细节层引导滤波 eps = 该值 × 归一化后方差（默认 1.0）")
    parser.add_argument("--detail-guided-radius", type=int, default=4,
                        help="细节层引导滤波半径（默认 4 → 9x9）")
    parser.add_argument("--final-strength", type=float, default=1.2)
    parser.add_argument("--final-entropy-ref", type=float, default=0.15)
    parser.add_argument("--final-entropy-radius", type=int, default=3)
    parser.add_argument("--final-entropy-bins", type=int, default=16)
    parser.add_argument("--final-guided-radius", type=int, default=4)
    parser.add_argument("--final-guided-eps", type=float, default=15.0)
    parser.add_argument("--final-clip-sigma", type=float, default=3.0)
    parser.add_argument("--final-output-max", type=float, default=255.0)
    parser.add_argument("--no-base-clahe", dest="base_clahe", action="store_false", default=True,
                        help="关闭 ⑧ 基底层 CLAHE（默认开启，与 C++ 一致）")
    parser.add_argument("--clahe-clip", type=float, default=1.2)
    parser.add_argument("--clahe-tile", type=int, default=3)
    parser.add_argument("--no-final-enhance", dest="final_enhance", action="store_false",
                        default=True, help="关闭 ⑩ 空间熵增强（默认开启，与 C++ 一致）")
    parser.add_argument("--no-outlier-mask", dest="outlier_mask", action="store_false",
                        default=True, help="关闭基底层异常热源/冷源屏蔽")
    parser.add_argument("--mask-grid-width", type=int, default=20)
    parser.add_argument("--mask-grid-height", type=int, default=30)
    parser.add_argument("--mask-hot", type=float, default=800.0)
    parser.add_argument("--mask-cold", type=float, default=800.0)
    parser.add_argument("--mask-iter", type=int, default=7)
    parser.add_argument("--mask-hot-ratio", type=float, default=0.75)
    parser.add_argument("--mask-cold-ratio", type=float, default=0.75)
    args = parser.parse_args()

    with open(args.times) as stream:
        names = [line.strip() for line in stream if line.strip()]
    stem = names[0]

    raw = cv2.imread("%s/%s.png" % (args.images, stem), cv2.IMREAD_UNCHANGED)
    if raw is None:
        sys.exit("无法读取 %s/%s.png" % (args.images, stem))
    img_f = raw.astype(np.float64)

    # ①' 增益掩膜（论文 Eq.8）：平坦区 ≈0 → 增益 ≈ b；强结构大 → a·min(W, W_max) + b
    mask = gain_mask(img_f, args.gain_radius, args.gain_eps * img_f.std() ** 2)
    gain = np.minimum(mask, args.gain_max) * args.gain_a + args.gain_b
    # ② 基底层：自引导滤波
    eps = args.base_guided_eps * img_f.std() ** 2
    centered = img_f - img_f.mean()
    base = guided_filter_1d(centered, args.base_guided_radius, eps) + img_f.mean()
    base = np.round(base)   # C++ 里基底层存成 CV_16U（四舍五入）
    # ③ 分层
    detail = (raw.astype(np.int32) - base.astype(np.int32)).astype(np.float32)
    # ④ 基底层缩放：异常热源/冷源屏蔽 → σ 剔除 + 线性拉伸
    if args.outlier_mask:
        base_mask = build_outlier_mask(base.astype(np.uint16), args.mask_grid_width,
                                       args.mask_grid_height, args.mask_hot, args.mask_cold,
                                       args.mask_iter, args.mask_hot_ratio, args.mask_cold_ratio)
    else:
        base_mask = None
    base_lower, base_upper = robust_range(base, 3.0, base_mask)
    base_scaled = scale_to_range(base, base_lower, base_upper, 153.0)
    # ⑤ 细节层缩放
    detail_lower, detail_upper = robust_range(detail)
    detail_scaled = scale_to_range(detail, detail_lower, detail_upper, 97.5)
    detail_scaled = np.clip(np.round(detail_scaled * 2.4), 0, 255).astype(np.uint8)
    # ⑥ FPN：第 0 帧为 0（warmup），细节层不变
    # ⑦ 增益掩膜 + 引导滤波
    boosted = detail_scaled.astype(np.float64) * gain
    if args.gain_mode == "ac":   # 只乘交流分量，保留细节层直流（平均亮度）
        boosted = detail_scaled.mean() + gain * (detail_scaled - detail_scaled.mean())
    # 归一化：min/max 的 16 帧滑窗平均（第 0 帧滑窗只有 1 个元素 → 就是本帧 min/max）
    guided_lower, guided_upper = float(boosted.min()), float(boosted.max())
    normalized = np.clip((boosted - guided_lower) / (guided_upper - guided_lower), 0.0,
                         1.0).astype(np.float32)
    # eps = ratio × 归一化后方差（与 ② 基底层同构，必须相对化）
    guided_eps = args.detail_guided_eps * float(normalized.var())
    detail_guided = np.clip(
        np.round(guided_filter(normalized, args.detail_guided_radius,
                               guided_eps).astype(np.float64) * 255.0),
        0, 255).astype(np.uint8)
    # ⑧ 基底层 CLAHE（融合前）
    if args.base_clahe:
        base_final = cv2.createCLAHE(clipLimit=args.clahe_clip,
                                     tileGridSize=(args.clahe_tile, args.clahe_tile)
                                     ).apply(base_scaled)
    else:
        base_final = base_scaled
    # ⑨ 融合
    fused_f = base_final.astype(np.float64) * 0.6 + detail_guided.astype(np.float64) * 0.4
    # ⑩ 空间熵增强（默认关闭；开启时：σ剔除定标 + 熵门控引导滤波局部对比，
    #    定标区间与熵门控同样排除异常热源/冷源，复用 ④ 的 base_mask）
    if args.final_enhance:
        f_lo, f_hi = robust_range(fused_f, args.final_clip_sigma, base_mask)
        stretched = np.clip(np.round((fused_f - f_lo) / (f_hi - f_lo) * args.final_output_max),
                            0, 255).astype(np.uint8)
        entropy = local_entropy(stretched, args.final_entropy_radius, args.final_entropy_bins)
        gate = np.clip(entropy / args.final_entropy_ref, 0.0, 1.0)
        if base_mask is not None:
            gate = np.where(base_mask == 0, 0.0, gate)   # 被屏蔽区域不做局部对比增强
        guided_local = guided_filter(stretched.astype(np.float32), args.final_guided_radius,
                                    args.final_guided_eps)
        fused = np.clip(np.round(stretched.astype(np.float64) + args.final_strength * gate *
                                 (stretched.astype(np.float64) - guided_local)),
                        0, 255).astype(np.uint8)
    else:
        fused = np.clip(np.round(fused_f), 0, 255).astype(np.uint8)
    # 增益的 8 位显示版（C++ 里 ×70 饱和）
    gain_u8 = np.clip(np.round(gain * 70.0), 0, 255).astype(np.uint8)

    # 允许的像素差：C++ 用 float32、参考实现用 float64，滤波级存在 ±1 的舍入漂移；
    # 细节层之后会经历“缩放 → 舍入 → 放大 2.4 倍”的链式放大，±1 漂移会被放大到约 ±10，
    # 融合时再被 0.4 的权重压回 ±4 以内，因此各级容差不同。
    checks = [
        ("增益掩膜", gain_u8, "%s/%s_1_gain.png" % (args.debug_dir, stem), 3),
        ("基底层缩放", base_scaled, "%s/%s_2_base_scaled.png" % (args.debug_dir, stem), 2),
        ("细节层缩放", detail_scaled, "%s/%s_3_detail_scaled.png" % (args.debug_dir, stem), 12),
        ("细节层引导滤波", detail_guided, "%s/%s_6_detail_guided.png" % (args.debug_dir, stem), 8),
        ("⑧ 基底层(融合前)", base_final, "%s/%s_7_base_final.png" % (args.debug_dir, stem), 2),
        ("融合输出", fused, "%s/%s.png" % (args.output_dir, stem), 4),
    ]
    if base_mask is not None:
        checks.append(("热源/冷源屏蔽掩膜", base_mask,
                       "%s/%s_8_base_mask.png" % (args.debug_dir, stem), 0))

    print("基底层缩放区间: [%.1f, %.1f]  细节层缩放区间: [%.1f, %.1f]" %
          (base_lower, base_upper, detail_lower, detail_upper))
    if base_mask is not None:
        print("热源/冷源屏蔽掩膜: 屏蔽像素 %.2f%%" % ((base_mask == 0).mean() * 100.0))
    print("增益掩膜: W mean=%.3f  gain p1/p50/p99 = %.2f / %.2f / %.2f" %
          (mask.mean(), np.percentile(gain, 1), np.percentile(gain, 50), np.percentile(gain, 99)))
    failed = False
    for name, reference, path, tolerance in checks:
        actual = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if actual is None:
            print("!! 缺少 %s" % path)
            failed = True
            continue
        diff = np.abs(reference.astype(np.int32) - actual.astype(np.int32))
        identical = (diff == 0).mean() * 100.0
        status = "OK" if diff.max() <= tolerance and diff.mean() < 0.05 else "FAIL"
        failed = failed or status == "FAIL"
        print("%-16s %s  完全相同=%.3f%%  mean|d|=%.4f  max|d|=%d (容差 %d)" %
              (name, status, identical, diff.mean(), diff.max(), tolerance))

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
