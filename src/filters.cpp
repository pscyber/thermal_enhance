#include "thermal_enhance/filters.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace thermal_enhance {

cv::Mat guided_filter(const cv::Mat& guide, const cv::Mat& src, int radius, double eps) {
  CV_Assert(guide.type() == CV_32FC1);
  CV_Assert(src.type() == CV_32FC1);
  CV_Assert(guide.size() == src.size());
  CV_Assert(radius >= 1);

  const cv::Size ksize(2 * radius + 1, 2 * radius + 1);
  const cv::Point anchor(-1, -1);
  const int border = cv::BORDER_REFLECT;

  cv::Mat mean_guide, mean_src, corr_guide, corr_cross;
  cv::boxFilter(guide, mean_guide, CV_32F, ksize, anchor, true, border);
  cv::boxFilter(src, mean_src, CV_32F, ksize, anchor, true, border);
  cv::boxFilter(guide.mul(guide), corr_guide, CV_32F, ksize, anchor, true, border);
  cv::boxFilter(guide.mul(src), corr_cross, CV_32F, ksize, anchor, true, border);

  // 线性模型系数 a, b
  const cv::Mat var_guide = corr_guide - mean_guide.mul(mean_guide);
  const cv::Mat cov_cross = corr_cross - mean_guide.mul(mean_src);
  const cv::Mat a = cov_cross / (var_guide + eps);
  const cv::Mat b = mean_src - a.mul(mean_guide);

  cv::Mat mean_a, mean_b;
  cv::boxFilter(a, mean_a, CV_32F, ksize, anchor, true, border);
  cv::boxFilter(b, mean_b, CV_32F, ksize, anchor, true, border);

  return mean_a.mul(guide) + mean_b;
}

cv::Mat guided_gain_mask(const cv::Mat& guide_f32, int radius, double eps) {
  CV_Assert(guide_f32.type() == CV_32FC1);
  CV_Assert(radius >= 1);

  const int rows = guide_f32.rows;
  const int cols = guide_f32.cols;
  const cv::Size ksize(2 * radius + 1, 2 * radius + 1);
  const cv::Point anchor(-1, -1);
  const int border = cv::BORDER_REFLECT;

  // 减整帧均值：方差/偏差都对平移不变，但 float32 下 corr - mean² 在原始计数
  // （几千）量级会有明显的相消误差，必须先中心化。
  const double mean_value = cv::mean(guide_f32)[0];
  cv::Mat centered;
  cv::subtract(guide_f32, cv::Scalar::all(mean_value), centered);

  // 每个窗口的均值与方差（论文里的 mu_{m,n}、σ²_{m,n}）
  cv::Mat mean, corr;
  cv::boxFilter(centered, mean, CV_32F, ksize, anchor, true, border);
  cv::boxFilter(centered.mul(centered), corr, CV_32F, ksize, anchor, true, border);
  const cv::Mat variance = corr - mean.mul(mean);

  // 像素 (i,j) 落在以 (i+dy, j+dx) 为中心的 9 个窗口里，把这 9 个窗口的
  // (I - mu)²/(σ² + eps) 求平均。边界处窗口中心直接钳位到图内（不做 padding 复制）。
  // 并行只能按行分（同一个 mask 行会被 9 个 (dy,dx) 累加，按 (dy,dx) 并行会有写竞争）。
  cv::Mat mask(guide_f32.size(), CV_32F);
  const double inv_window = 1.0 / static_cast<double>(ksize.area());

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int y = 0; y < rows; ++y) {
    const float* guide_row = centered.ptr<float>(y);
    float* mask_row = mask.ptr<float>(y);
    std::vector<double> accum(static_cast<size_t>(cols), 0.0);

    for (int dy = -radius; dy <= radius; ++dy) {
      const int cy = std::min(std::max(y + dy, 0), rows - 1);
      const float* mean_row = mean.ptr<float>(cy);
      const float* variance_row = variance.ptr<float>(cy);
      for (int dx = -radius; dx <= radius; ++dx) {
        for (int x = 0; x < cols; ++x) {
          const int cx = std::min(std::max(x + dx, 0), cols - 1);
          const double deviation = static_cast<double>(guide_row[x]) - mean_row[cx];
          accum[static_cast<size_t>(x)] +=
              deviation * deviation / (static_cast<double>(variance_row[cx]) + eps);
        }
      }
    }

    for (int x = 0; x < cols; ++x) {
      mask_row[x] = static_cast<float>(accum[static_cast<size_t>(x)] * inv_window);
    }
  }

  return mask;
}

namespace {

/// OpenCV 的 BORDER_REFLECT 索引映射（`fedcba|abcdefgh|hgfedcb`）。
inline int reflect_index(int i, int n) {
  if (n <= 1) return 0;
  while (i < 0 || i >= n) {
    if (i < 0) i = -i - 1;
    if (i >= n) i = 2 * n - 1 - i;
  }
  return i;
}

}  // namespace

cv::Mat local_entropy(const cv::Mat& gray_u8, int radius, int bins) {
  CV_Assert(gray_u8.type() == CV_8UC1);
  const int r = std::max(1, radius);
  const int n_bins = std::max(2, bins);
  const int window_size = 2 * r + 1;
  const int window_area = window_size * window_size;
  const int rows = gray_u8.rows;
  const int cols = gray_u8.cols;

  // 灰度量化到 n_bins 级。convertTo 是四舍五入：255·n_bins/256 会四舍五入到 n_bins
  //（越界），必须钳住。
  cv::Mat quantized;
  gray_u8.convertTo(quantized, CV_8UC1, static_cast<double>(n_bins) / 256.0);
  cv::min(quantized, cv::Scalar::all(n_bins - 1), quantized);

  // 窗内出现 n 次的概率是 n/area → 用查表代替 log
  std::vector<float> log_table(static_cast<size_t>(window_area) + 1, 0.0f);
  for (int n = 1; n <= window_area; ++n) {
    const double p = static_cast<double>(n) / window_area;
    log_table[static_cast<size_t>(n)] = static_cast<float>(-p * std::log2(p));
  }
  const float inv_norm = 1.0f / static_cast<float>(std::log2(static_cast<double>(n_bins)));

  // 可分离滑窗直方图（滚动累加，避免对每个量化级各扫全图 5 遍）：
  //   横向：一行内维护 (2r+1) 宽的滑窗直方图（加减各 1 个像素，O(1)/像素）
  //   纵向：把最近 (2r+1) 行的横向直方图累加到 col_hist（加减各 1 行，O(bins)/像素）
  // 列方向分块做并行（块之间读 ±r 的 halo，互不影响）。
  cv::Mat entropy(rows, cols, CV_32F);
  const int block = 64;
  const int blocks = (cols + block - 1) / block;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int bi = 0; bi < blocks; ++bi) {
    const int x0 = bi * block;
    const int x1 = std::min(cols, x0 + block);
    const int w = x1 - x0;

    std::vector<int> column_hist(static_cast<size_t>(w) * n_bins, 0);
    // 环形缓冲：最近 window_size 行的横向直方图（每行 w×n_bins）
    std::vector<uint16_t> ring(static_cast<size_t>(window_size) * w * n_bins, 0);
    std::vector<int> running(static_cast<size_t>(n_bins), 0);

    for (int y = 0; y < rows; ++y) {
      const uint8_t* q_row = quantized.ptr<uint8_t>(y);
      uint16_t* new_row = &ring[(static_cast<size_t>(y % window_size)) * w * n_bins];

      // 该槽位里放的是 window_size 行前的横向直方图 → 先从纵向累加里减掉
      if (y >= window_size) {
        for (int i = 0; i < w * n_bins; ++i) {
          column_hist[static_cast<size_t>(i)] -= new_row[i];
        }
      }

      // 本行的横向滑窗直方图（x 从 x0 开始，窗口覆盖 [x-r, x+r]）
      std::fill(running.begin(), running.end(), 0);
      for (int dx = -r; dx <= r; ++dx) {
        ++running[q_row[reflect_index(x0 + dx, cols)]];
      }
      for (int x = x0; x < x1; ++x) {
        uint16_t* slot = new_row + static_cast<size_t>((x - x0) * n_bins);
        for (int b = 0; b < n_bins; ++b) {
          slot[b] = static_cast<uint16_t>(running[static_cast<size_t>(b)]);
        }
        // 滑到下一个 x：去掉最左边的列，加进最右边的列
        --running[q_row[reflect_index(x - r, cols)]];
        ++running[q_row[reflect_index(x + r + 1, cols)]];
      }

      for (int i = 0; i < w * n_bins; ++i) {
        column_hist[static_cast<size_t>(i)] += new_row[i];
      }

      float* entropy_row = entropy.ptr<float>(y);
      for (int x = x0; x < x1; ++x) {
        const int* hist = &column_hist[static_cast<size_t>((x - x0) * n_bins)];
        float acc = 0.0f;
        for (int b = 0; b < n_bins; ++b) {
          acc -= log_table[static_cast<size_t>(hist[b])];
        }
        entropy_row[x] = acc * inv_norm;
      }
    }
  }
  return entropy;
}

cv::Mat apply_clahe(const cv::Mat& src_u8, double clip_limit, int tile_grid) {
  CV_Assert(src_u8.type() == CV_8UC1);
  cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(clip_limit, cv::Size(tile_grid, tile_grid));
  cv::Mat dst;
  clahe->apply(src_u8, dst);
  return dst;
}

cv::Mat apply_entropy_enhance(const cv::Mat& src_u8, const cv::Mat& entropy, double strength,
                              double entropy_ref, int guided_radius, double guided_eps,
                              const cv::Mat& mask) {
  CV_Assert(src_u8.type() == CV_8UC1);
  CV_Assert(entropy.size() == src_u8.size());
  if (!mask.empty()) {
    CV_Assert(mask.size() == src_u8.size());
    CV_Assert(mask.type() == CV_8UC1);
  }

  cv::Mat src_f;
  src_u8.convertTo(src_f, CV_32F);
  const cv::Mat base = guided_filter(src_f, src_f, guided_radius, guided_eps);
  const cv::Mat detail = src_f - base;             // 局部高频（含噪声，但有熵门控兜着）

  const double ref = std::max(entropy_ref, 1e-6);
  cv::Mat output(src_u8.size(), CV_8UC1);
  const int rows = src_u8.rows;
  const int cols = src_u8.cols;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int y = 0; y < rows; ++y) {
    const float* src_row = src_f.ptr<float>(y);
    const float* detail_row = detail.ptr<float>(y);
    const float* entropy_row = entropy.ptr<float>(y);
    const uint8_t* mask_row = mask.empty() ? nullptr : mask.ptr<uint8_t>(y);
    uint8_t* out_row = output.ptr<uint8_t>(y);
    for (int x = 0; x < cols; ++x) {
      double gate = std::min(std::max(static_cast<double>(entropy_row[x]) / ref, 0.0), 1.0);
      // 被屏蔽的区域（异常热源/冷源）不做局部对比增强
      if (mask_row != nullptr && mask_row[x] == 0) {
        gate = 0.0;
      }
      const double value = static_cast<double>(src_row[x]) +
                           strength * gate * static_cast<double>(detail_row[x]);
      out_row[x] = cv::saturate_cast<uint8_t>(value);
    }
  }
  return output;
}

}  // namespace thermal_enhance
