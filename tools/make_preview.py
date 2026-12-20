#!/usr/bin/env python3
"""生成对比视频，用于肉眼检查增强效果。

左侧是 AGC 基线（mean ± 2.5σ 截断线性拉伸），右侧是 thermal_enhance 输出。

用法：
  python3 tools/make_preview.py --times <times.txt> --images <dir> --output-dir <dir> \
      --video preview.mp4 [--fps 20] [--max-frames N] [--scale 1.0]
"""
import argparse
import sys

import cv2
import numpy as np


def agc_baseline(raw_u16):
    """AGC 基线：mean ± 2.5σ 截断后线性拉伸到 0–255（与原实现 liner_nom 一致）。"""
    image = raw_u16.astype(np.float32)
    mean, std = image.mean(), image.std()
    lower, upper = mean - 2.5 * std, mean + 2.5 * std
    span = max(upper - lower, 1e-6)
    return np.clip((image - lower) / span * 255.0, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--times", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--video", required=True, help="输出视频路径（.mp4 / .avi）")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--max-frames", type=int, default=-1)
    parser.add_argument("--scale", type=float, default=1.0, help="缩放比例，0.5 可减半体积")
    args = parser.parse_args()

    with open(args.times) as stream:
        names = [line.strip() for line in stream if line.strip()]
    if args.max_frames > 0:
        names = names[:args.max_frames]

    writer = None
    for index, name in enumerate(names):
        raw = cv2.imread("%s/%s.png" % (args.images, name), cv2.IMREAD_UNCHANGED)
        enhanced = cv2.imread("%s/%s.png" % (args.output_dir, name), cv2.IMREAD_UNCHANGED)
        if raw is None:
            sys.exit("缺少输入帧: %s/%s.png" % (args.images, name))
        if enhanced is None:
            sys.exit("缺少输出帧: %s/%s.png（请先运行 thermal_enhance）" % (args.output_dir, name))

        baseline = agc_baseline(raw)
        width = enhanced.shape[1]
        panel = np.zeros((enhanced.shape[0], width * 2, 3), dtype=np.uint8)
        panel[:, :width] = cv2.cvtColor(baseline, cv2.COLOR_GRAY2BGR)
        panel[:, width:] = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        cv2.putText(panel, "AGC", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(panel, "thermal_enhance (v1)", (width + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        if args.scale != 1.0:
            panel = cv2.resize(panel, None, fx=args.scale, fy=args.scale,
                               interpolation=cv2.INTER_LINEAR)
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(args.video, fourcc, args.fps,
                                     (panel.shape[1], panel.shape[0]))
            if not writer.isOpened():
                sys.exit("无法创建视频: %s" % args.video)
        writer.write(panel)

        if index % 100 == 0:
            print("已处理 %d / %d 帧" % (index + 1, len(names)))

    writer.release()
    print("完成，视频保存至 %s（%d 帧）" % (args.video, len(names)))


if __name__ == "__main__":
    main()
