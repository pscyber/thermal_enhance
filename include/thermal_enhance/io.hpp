// 输入输出：按时间戳列表读取 16 位图像序列，写出 8 位增强结果。
#pragma once

#include <opencv2/core.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace thermal_enhance {

/// 按 times.txt 中的时间戳顺序构造图像路径列表。
///
/// 必须按该顺序逐帧处理：滑窗范围估计与固定图案噪声估计都依赖帧间时序。
///
/// @param times_file 每行一个时间戳（纳秒字符串）
/// @param image_dir  图像目录
/// @param suffix     文件后缀（默认 ".png"）
/// @return 与 times.txt 顺序一致的路径列表；文件缺失时抛 std::runtime_error
std::vector<std::filesystem::path> load_frame_sequence(
    const std::filesystem::path& times_file, const std::filesystem::path& image_dir,
    const std::string& suffix = ".png");

/// 读取单通道 16 位图像。若文件不是 16 位单通道，会抛出 std::runtime_error。
cv::Mat read_image_u16(const std::filesystem::path& path);

/// 写出单通道 8 位图像（PNG）。
bool write_image_u8(const std::filesystem::path& path, const cv::Mat& image);

/// 写出单通道 16 位图像（PNG），用于保存中间结果。
bool write_image_u16(const std::filesystem::path& path, const cv::Mat& image);

}  // namespace thermal_enhance
