#include "thermal_enhance/temporal.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace thermal_enhance {
namespace {

/// fpn = fpn * (1 - weight) + sample * weight，在 float 域累加。
///
/// 注意必须在 float 域保存累加结果：若每帧都转回 8 位，权重很小时一个像素要变化
/// 1 个灰度级需要 |sample - fpn| >= 0.5/weight（权重 0.005 时是 100 个灰度级），
/// EMA 实际上不工作，而且会系统性地漂移。
cv::Mat exponential_moving_average(const cv::Mat& fpn_f, const cv::Mat& sample_f,
                                   double weight) {
  return fpn_f * (1.0 - weight) + sample_f * weight;
}

}  // namespace

std::pair<double, double> robust_range(const cv::Mat& frame, double clip_sigma,
                                      const cv::Mat& mask) {
  CV_Assert(frame.channels() == 1);
  if (!mask.empty()) {
    CV_Assert(mask.size() == frame.size());
    CV_Assert(mask.type() == CV_8UC1);
  }

  cv::Mat frame_f;
  if (frame.depth() == CV_32F) {
    frame_f = frame;
  } else {
    frame.convertTo(frame_f, CV_32F);
  }

  cv::Scalar mean_s, std_s;
  cv::meanStdDev(frame_f, mean_s, std_s);
  const double lower_limit = mean_s[0] - clip_sigma * std_s[0];
  const double upper_limit = mean_s[0] + clip_sigma * std_s[0];

  double minimum = std::numeric_limits<double>::max();
  double maximum = -std::numeric_limits<double>::max();

  for (int y = 0; y < frame_f.rows; ++y) {
    const float* row = frame_f.ptr<float>(y);
    const uint8_t* mask_row = mask.empty() ? nullptr : mask.ptr<uint8_t>(y);
    for (int x = 0; x < frame_f.cols; ++x) {
      if (mask_row != nullptr && mask_row[x] == 0) {
        continue;  // 被屏蔽的像素（异常热源/冷源）不参与统计
      }
      const double value = static_cast<double>(row[x]);
      if (value < lower_limit || value > upper_limit) {
        continue;  // σ 剔除
      }
      if (value > maximum) maximum = value;
      if (value < minimum) minimum = value;
    }
  }

  if (maximum < minimum) {  // 极端情况：全部像素被剔除
    minimum = mean_s[0];
    maximum = mean_s[0] + 1.0;
  }
  return {minimum, maximum};
}

TemporalRangeEstimator::TemporalRangeEstimator(int window_length, double clip_sigma)
    : window_length_(std::max(1, window_length)), clip_sigma_(clip_sigma) {}

std::pair<double, double> TemporalRangeEstimator::update(const cv::Mat& frame,
                                                         const cv::Mat& mask) {
  const std::pair<double, double> current = robust_range(frame, clip_sigma_, mask);
  lower_history_.push_back(current.first);
  upper_history_.push_back(current.second);
  while (static_cast<int>(lower_history_.size()) > window_length_) {
    lower_history_.pop_front();
    upper_history_.pop_front();
  }

  double lower_sum = 0.0;
  double upper_sum = 0.0;
  for (size_t i = 0; i < lower_history_.size(); ++i) {
    lower_sum += lower_history_[i];
    upper_sum += upper_history_[i];
  }
  const double n = static_cast<double>(lower_history_.size());
  return {lower_sum / n, upper_sum / n};
}

void TemporalRangeEstimator::reset() {
  lower_history_.clear();
  upper_history_.clear();
}

TemporalMinMaxEstimator::TemporalMinMaxEstimator(int window_length)
    : window_length_(std::max(1, window_length)) {}

std::pair<double, double> TemporalMinMaxEstimator::update(const cv::Mat& frame) {
  CV_Assert(frame.channels() == 1);
  double minimum = 0.0;
  double maximum = 0.0;
  cv::minMaxLoc(frame, &minimum, &maximum);

  lower_history_.push_back(minimum);
  upper_history_.push_back(maximum);
  while (static_cast<int>(lower_history_.size()) > window_length_) {
    lower_history_.pop_front();
    upper_history_.pop_front();
  }

  double lower_sum = 0.0;
  double upper_sum = 0.0;
  for (size_t i = 0; i < lower_history_.size(); ++i) {
    lower_sum += lower_history_[i];
    upper_sum += upper_history_[i];
  }
  const double n = static_cast<double>(lower_history_.size());
  return {lower_sum / n, upper_sum / n};
}

void TemporalMinMaxEstimator::reset() {
  lower_history_.clear();
  upper_history_.clear();
}

FixedPatternNoiseEstimator::FixedPatternNoiseEstimator(double ema_weight,
                                                       double min_change_energy,
                                                       int frame_lag)
    : ema_weight_(ema_weight),
      min_change_energy_(min_change_energy),
      frame_lag_(std::max(1, frame_lag)) {}

void FixedPatternNoiseEstimator::seed(const cv::Mat& fpn_f32) {
  CV_Assert(fpn_f32.channels() == 1);
  if (fpn_f32.depth() == CV_32F) {
    fpn_ = fpn_f32.clone();
  } else {
    fpn_f32.convertTo(fpn_, CV_32F);
  }
  has_estimate_ = true;
}

cv::Mat FixedPatternNoiseEstimator::process(const cv::Mat& detail_f, double* change_energy) {
  CV_Assert(detail_f.type() == CV_32FC1);

  if (fpn_.empty()) {
    fpn_ = cv::Mat::zeros(detail_f.size(), CV_32F);
  }

  // 历史还没攒够 frame_lag 帧：没有“往前数第 frame_lag 帧”的伙伴，无法估计静态成分，
  // 只按当前 FPN（可能来自 seed）扣一遍就返回。
  const bool has_partner = static_cast<int>(history_.size()) >= frame_lag_;
  if (!has_partner) {
    last_static_ = cv::Mat::zeros(detail_f.size(), CV_32F);
    if (change_energy != nullptr) *change_energy = 0.0;
  } else {
    // 逐像素：变化量 = 正向增量（新出现的热细节），
    // 静态量 = 时间最小值 = min(当前帧, 往前数第 frame_lag 帧)。
    const cv::Mat& reference = history_.front();
    cv::Mat static_map(detail_f.size(), CV_32F);
    double energy = 0.0;
    for (int y = 0; y < detail_f.rows; ++y) {
      const float* current_row = detail_f.ptr<float>(y);
      const float* reference_row = reference.ptr<float>(y);
      float* static_row = static_map.ptr<float>(y);
      for (int x = 0; x < detail_f.cols; ++x) {
        const float current = current_row[x];
        const float previous = reference_row[x];
        const float change = (current > previous) ? (current - previous) : 0.0f;
        static_row[x] = current - change;  // == min(current, previous)
        energy += static_cast<double>(change);
      }
    }
    if (change_energy != nullptr) *change_energy = energy;
    last_static_ = static_map;  // 本帧的原始静态估计，供可视化/调试

    // 只有画面变化足够剧烈才更新 FPN，否则会把静态场景内容学成噪声。
    if (energy > min_change_energy_) {
      if (!has_estimate_) {
        // 没有外部初值（未 seed()）：第一个样本直接当初始 FPN。
        fpn_ = static_map.clone();
        has_estimate_ = true;
      } else {
        // fpn = fpn × (1 - w) + sample × w，逐步跟踪收敛。
        fpn_ = exponential_moving_average(fpn_, static_map, ema_weight_);
      }
    }
  }

  // 扣除 FPN：保留符号（不做 max(0,·) 截断）—— 非负性会把“零点等值线”变成一圈硬边，
  // 也会让下一步 ⑤ 的 σ 剔除区间偏向一侧。
  cv::Mat cleaned;
  cv::subtract(detail_f, fpn_, cleaned);

  history_.push_back(detail_f.clone());
  while (static_cast<int>(history_.size()) > frame_lag_) {
    history_.pop_front();
  }
  return cleaned;
}

void FixedPatternNoiseEstimator::reset() {
  history_.clear();
  fpn_.release();
  last_static_.release();
  has_estimate_ = false;
}

}  // namespace thermal_enhance
