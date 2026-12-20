#include "thermal_enhance/sbnuc.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace thermal_enhance {

SbnucFpnEstimator::SbnucFpnEstimator(const SbnucConfig& config) : config_(config) {}

void SbnucFpnEstimator::reset() {
  count_h_.release();
  lag_h_.release();
  estimate_h_.release();
  count_v_.release();
  lag_v_.release();
  estimate_v_.release();
  integrated_.release();
  fpn_.release();
  frame_count_ = 0;
}

double SbnucFpnEstimator::threshold_of(double count, const SbnucConfig& config) {
  if (count <= config.n1) return config.t_max;
  if (count >= config.n2) return config.t_min;
  const double span = static_cast<double>(config.n2 - config.n1);
  return config.t_max - (config.t_max - config.t_min) * (count - config.n1) / span;
}

double SbnucFpnEstimator::lag_of(double count, const SbnucConfig& config) {
  if (count <= config.n1) return 1.0;
  if (count >= config.n2) return config.lambda0;
  const double span = static_cast<double>(config.n2 - config.n1);
  return 1.0 - (1.0 - config.lambda0) * (count - config.n1) / span;
}

void SbnucFpnEstimator::update_difference_state(const cv::Mat& u, int dy, int dx,
                                                cv::Mat& counts, cv::Mat& lag,
                                                cv::Mat& estimate,
                                                const SbnucConfig& config) {
  // 相邻差 D(i,j) = U(i,j) - U(i-dy, j-dx)；越界的首行/首列不更新（D 视为 0）
  const int rows = u.rows;
  const int cols = u.cols;
  for (int y = 0; y < rows; ++y) {
    const int py = y - dy;
    if (py < 0) continue;
    const float* current_row = u.ptr<float>(y);
    const float* previous_row = u.ptr<float>(py);
    float* count_row = counts.ptr<float>(y);
    float* lag_row = lag.ptr<float>(y);
    float* estimate_row = estimate.ptr<float>(y);
    for (int x = 0; x < cols; ++x) {
      const int px = x - dx;
      if (px < 0) continue;
      const double difference =
          static_cast<double>(current_row[x]) - static_cast<double>(previous_row[px]);
      const double previous_estimate = static_cast<double>(estimate_row[x]);
      // 阈值约束：波动超过 T(N) 的样本直接丢弃（场景细节 / 暂时静止画面）
      if (std::fabs(difference - previous_estimate) > threshold_of(count_row[x], config)) {
        continue;
      }
      // 一阶滞后滤波 L(f) = (1-lambda)L(f-1) + lambda D(f)
      const double lambda = lag_of(count_row[x], config);
      const double filtered =
          (1.0 - lambda) * static_cast<double>(lag_row[x]) + lambda * difference;
      lag_row[x] = static_cast<float>(filtered);
      // 时域均值 Dhat(f) = [N_eff*Dhat(f-1) + L(f)] / (N_eff+1)
      // N 可封顶（max_samples）：封顶后权重固定 1/(max_samples+1)，等价滑动窗，
      // 这样估计才能持续跟踪 FPN 的慢漂移，而不是收敛后冻结。
      const double count = static_cast<double>(count_row[x]);
      double effective = count;
      if (config.max_samples > 0) {
        effective = std::min(count, static_cast<double>(config.max_samples));
      }
      if (config.use_lag_only) {
        estimate_row[x] = static_cast<float>(filtered);
      } else {
        estimate_row[x] =
            static_cast<float>((effective * previous_estimate + filtered) / (effective + 1.0));
      }
      count_row[x] = static_cast<float>(count + 1.0);
    }
  }
}

void SbnucFpnEstimator::integrate(cv::Mat& fpn) const {
  // 由相邻差递归积分回 FPN 本值（设 (0,0) 像元无噪声，n(0,0)=0）：
  //   首行 n(0,j) = n(0,j-1) + Dhat_h(0,j)
  //   首列 n(i,0) = n(i-1,0) + Dhat_v(i,0)
  //   内部 n(i,j) = 0.5*( n(i-1,j) + Dhat_v(i,j) + n(i,j-1) + Dhat_h(i,j) )
  const int rows = estimate_h_.rows;
  const int cols = estimate_h_.cols;
  fpn.create(rows, cols, CV_32F);
  fpn.setTo(0.0f);
  for (int y = 0; y < rows; ++y) {
    const float* dv = estimate_v_.ptr<float>(y);
    const float* dh = estimate_h_.ptr<float>(y);
    const float* upper = (y > 0) ? fpn.ptr<float>(y - 1) : nullptr;
    float* row = fpn.ptr<float>(y);
    for (int x = 0; x < cols; ++x) {
      if (y == 0 && x == 0) {
        row[0] = 0.0f;
      } else if (y == 0) {
        row[x] = row[x - 1] + dh[x];
      } else if (x == 0) {
        row[0] = upper[0] + dv[0];
      } else {
        row[x] = 0.5f * (upper[x] + dv[x] + row[x - 1] + dh[x]);
      }
    }
  }
}

cv::Mat SbnucFpnEstimator::process(const cv::Mat& input_f32, cv::Mat* fpn_out) {
  CV_Assert(input_f32.type() == CV_32FC1);

  if (!config_.enabled) {
    if (fpn_out != nullptr) *fpn_out = cv::Mat::zeros(input_f32.size(), CV_32F);
    return input_f32.clone();
  }

  if (count_h_.empty()) {
    count_h_ = cv::Mat::zeros(input_f32.size(), CV_32F);
    lag_h_ = cv::Mat::zeros(input_f32.size(), CV_32F);
    estimate_h_ = cv::Mat::zeros(input_f32.size(), CV_32F);
    count_v_ = cv::Mat::zeros(input_f32.size(), CV_32F);
    lag_v_ = cv::Mat::zeros(input_f32.size(), CV_32F);
    estimate_v_ = cv::Mat::zeros(input_f32.size(), CV_32F);
  }

  // ① 相邻差的时间统计（横向用左邻、纵向用上邻）
  update_difference_state(input_f32, 0, 1, count_h_, lag_h_, estimate_h_, config_);
  update_difference_state(input_f32, 1, 0, count_v_, lag_v_, estimate_v_, config_);

  // ② 递归积分出 n
  integrate(integrated_);

  // ③ 截掉低频（低频谱被「时间平均的场景」污染，见 README）
  if (config_.lp_sigma > 0.0) {
    cv::Mat low;
    cv::GaussianBlur(integrated_, low, cv::Size(0, 0), config_.lp_sigma);
    cv::subtract(integrated_, low, fpn_);
  } else {
    fpn_ = integrated_.clone();
  }

  // ④ 校正：输入 - n（warm-up 期内只估计不校正）
  if (frame_count_ < config_.warmup_frames) {
    if (fpn_out != nullptr) *fpn_out = cv::Mat::zeros(input_f32.size(), CV_32F);
    ++frame_count_;
    return input_f32.clone();
  }
  cv::Mat corrected;
  cv::subtract(input_f32, fpn_, corrected);
  if (fpn_out != nullptr) *fpn_out = fpn_.clone();
  ++frame_count_;
  return corrected;
}

}  // namespace thermal_enhance
