#include "thermal_enhance/io.hpp"

#include <opencv2/imgcodecs.hpp>

#include <fstream>
#include <stdexcept>

namespace thermal_enhance {

std::vector<std::filesystem::path> load_frame_sequence(
    const std::filesystem::path& times_file, const std::filesystem::path& image_dir,
    const std::string& suffix) {
  std::ifstream stream(times_file);
  if (!stream.is_open()) {
    throw std::runtime_error("无法打开时间戳文件: " + times_file.string());
  }

  std::vector<std::filesystem::path> frames;
  std::string line;
  size_t line_no = 0;
  while (std::getline(stream, line)) {
    ++line_no;
    // 去掉行首尾空白/回车
    const size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
      continue;  // 空行
    }
    const size_t last = line.find_last_not_of(" \t\r\n");
    const std::string name = line.substr(first, last - first + 1);

    std::filesystem::path frame_path = image_dir / (name + suffix);
    if (!std::filesystem::exists(frame_path)) {
      throw std::runtime_error("第 " + std::to_string(line_no) + " 行对应的图像不存在: " +
                               frame_path.string());
    }
    frames.push_back(std::move(frame_path));
  }

  if (frames.empty()) {
    throw std::runtime_error("时间戳文件为空: " + times_file.string());
  }
  return frames;
}

cv::Mat read_image_u16(const std::filesystem::path& path) {
  cv::Mat image = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
  if (image.empty()) {
    throw std::runtime_error("无法读取图像: " + path.string());
  }
  if (image.channels() != 1) {
    throw std::runtime_error("需要单通道图像: " + path.string());
  }
  if (image.depth() != CV_16U) {
    throw std::runtime_error("需要 16 位图像: " + path.string());
  }
  return image;
}

bool write_image_u8(const std::filesystem::path& path, const cv::Mat& image) {
  if (image.empty() || image.type() != CV_8UC1) {
    return false;
  }
  return cv::imwrite(path.string(), image);
}

bool write_image_u16(const std::filesystem::path& path, const cv::Mat& image) {
  if (image.empty() || image.type() != CV_16UC1) {
    return false;
  }
  return cv::imwrite(path.string(), image);
}

}  // namespace thermal_enhance
