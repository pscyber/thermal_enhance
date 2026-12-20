#include "thermal_enhance/outlier_mask.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace thermal_enhance {
namespace {

/// 逐格取 min / max：格子大小 = 图像尺寸 / 网格尺寸（余下的边缘列/行不参与，与原实现一致）。
cv::Mat gridwise(const cv::Mat& image, int grid_width, int grid_height, bool take_max) {
  const int patch_height = image.rows / grid_height;
  const int patch_width = image.cols / grid_width;
  cv::Mat output(grid_height, grid_width, CV_16UC1, cv::Scalar(0));
  for (int i = 0; i < grid_height; ++i) {
    for (int j = 0; j < grid_width; ++j) {
      uint16_t value = take_max ? 0 : std::numeric_limits<uint16_t>::max();
      for (int m = i * patch_height; m < (i + 1) * patch_height; ++m) {
        const uint16_t* row = image.ptr<uint16_t>(m);
        for (int n = j * patch_width; n < (j + 1) * patch_width; ++n) {
          if (take_max) {
            value = std::max(value, row[n]);
          } else {
            value = std::min(value, row[n]);
          }
        }
      }
      output.at<uint16_t>(i, j) = value;
    }
  }
  return output;
}

/// 网格上的消息传递：每格与 3×3 邻域（含自身）的均值比较取大/取小。
cv::Mat message_passing(const cv::Mat& grid, bool increase, int iterations) {
  cv::Mat current = grid.clone();
  for (int it = 0; it < iterations; ++it) {
    cv::Mat next = cv::Mat::zeros(current.size(), CV_64F);
    for (int i = 0; i < current.rows; ++i) {
      for (int j = 0; j < current.cols; ++j) {
        double sum = 0.0;
        int count = 0;
        for (int y = std::max(0, i - 1); y <= std::min(current.rows - 1, i + 1); ++y) {
          for (int x = std::max(0, j - 1); x <= std::min(current.cols - 1, j + 1); ++x) {
            sum += current.at<double>(y, x);
            ++count;
          }
        }
        const double mean = sum / static_cast<double>(count);
        const double value = current.at<double>(i, j);
        next.at<double>(i, j) = increase ? std::max(mean, value) : std::min(mean, value);
      }
    }
    current = next;
  }
  return current;
}

/// 相对极值判据的二值化：只屏蔽"离均值超过 ratio×(极值−均值)"的那一块。
///   热源（keep_low=false）：field > mean + ratio·(max−mean) → 屏蔽
///   冷源（keep_low=true） ：field < mean − ratio·(mean−min) → 屏蔽
cv::Mat threshold_field(const cv::Mat& field, double ratio, bool keep_low) {
  double min_val = 0.0;
  double max_val = 0.0;
  cv::minMaxLoc(field, &min_val, &max_val);
  const double mean = cv::mean(field)[0];

  const double threshold =
      keep_low ? (mean - ratio * (mean - min_val)) : (mean + ratio * (max_val - mean));

  cv::Mat binary(field.size(), CV_8UC1);
  for (int y = 0; y < field.rows; ++y) {
    const double* row = field.ptr<double>(y);
    uint8_t* out_row = binary.ptr<uint8_t>(y);
    for (int x = 0; x < field.cols; ++x) {
      const bool masked = keep_low ? (row[x] < threshold) : (row[x] > threshold);
      out_row[x] = masked ? static_cast<uint8_t>(0) : static_cast<uint8_t>(255);
    }
  }
  return binary;
}

}  // namespace

cv::Mat build_outlier_mask(const cv::Mat& image, const OutlierMaskConfig& config) {
  CV_Assert(image.channels() == 1);

  cv::Mat image_u16;
  if (image.type() == CV_16UC1) {
    image_u16 = image;
  } else {
    image.convertTo(image_u16, CV_16UC1);
  }
  cv::Mat mask(image_u16.size(), CV_8UC1, cv::Scalar(255));
  const int gw = std::max(1, config.grid_width);
  const int gh = std::max(1, config.grid_height);

  // ---- 热源 ----
  cv::Mat max_grid = gridwise(image_u16, gw, gh, true);
  {
    double grid_min = 0.0;
    double grid_max = 0.0;
    cv::minMaxLoc(max_grid, &grid_min, &grid_max);
    const double grid_mean = cv::mean(max_grid)[0];
    if (grid_max - grid_mean > config.hot_range_threshold) {
      cv::Mat grid64;
      max_grid.convertTo(grid64, CV_64F);
      const cv::Mat spread = message_passing(grid64, true, config.message_passing_iterations);
      cv::Mat field;
      cv::resize(spread, field, cv::Size(image_u16.cols, image_u16.rows), 0, 0, cv::INTER_LINEAR);
      mask = threshold_field(field, config.hot_ratio, /*keep_low=*/false);
    }
  }

  // ---- 冷源 ----
  cv::Mat min_grid = gridwise(image_u16, gw, gh, false);
  {
    double grid_min = 0.0;
    double grid_max = 0.0;
    cv::minMaxLoc(min_grid, &grid_min, &grid_max);
    const double grid_mean = cv::mean(min_grid)[0];
    if (grid_mean - grid_min > config.cold_range_threshold) {
      cv::Mat grid64;
      min_grid.convertTo(grid64, CV_64F);
      const cv::Mat spread = message_passing(grid64, false, config.message_passing_iterations);
      cv::Mat field;
      cv::resize(spread, field, cv::Size(image_u16.cols, image_u16.rows), 0, 0, cv::INTER_LINEAR);
      const cv::Mat cold_mask = threshold_field(field, config.cold_ratio, /*keep_low=*/true);
      cv::bitwise_and(mask, cold_mask, mask);
    }
  }
  return mask;
}

}  // namespace thermal_enhance
