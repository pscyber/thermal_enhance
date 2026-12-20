// 离线批处理入口：按 times.txt 的时间顺序读入 16 位红外序列，输出 8 位增强结果。
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "thermal_enhance/config.hpp"
#include "thermal_enhance/display.hpp"
#include "thermal_enhance/io.hpp"
#include "thermal_enhance/pipeline.hpp"

namespace fs = std::filesystem;

namespace {

struct Options {
  fs::path times_file = "/home/ps/thermal_slam/indoor2/times.txt";
  fs::path image_dir = "/home/ps/thermal_slam/indoor2/cam0/data";
  fs::path output_dir = "output";
  fs::path debug_dir;                 ///< 非空时保存中间结果
  std::string suffix = ".png";
  int max_frames = -1;                ///< <0 表示处理全部
  int debug_every = 100;              ///< 每隔多少帧保存一次中间结果
  bool save = true;


  bool detail_fpn = true;             ///< 细节层 FPN 总开关（前 50 帧 SBNUC + 之后相邻帧 EMA）
  bool detail_sbnuc_enabled = true;   ///< SBNUC 初始化阶段（默认开）
  int detail_fpn_sbnuc_frames = 50;   ///< 前多少帧用 SBNUC，之后交给相邻帧 EMA
  bool detail_fpn_tracking = true;    ///< 交接之后是否用相邻帧 EMA 继续跟踪
  double fpn_ema_weight = 0.005;      ///< EMA 新样本权重（fpn×0.995 + sample×0.005）
  int fpn_frame_lag = 5;              ///< FPN 时间最小值的帧间隔（1=相邻帧，5=往前第 5 帧）
  double dsbnuc_tmax = 50.0;
  double dsbnuc_tmin = 5.0;
  double dsbnuc_lp_sigma = 8.0;
  int dsbnuc_warmup = 30;
  int dsbnuc_max_samples = 200;

  // 基底层：自引导滤波
  int base_guided_radius = 2;
  double base_guided_eps_ratio = 0.05;

  // 细节层增益掩膜（论文 Eq.8）
  int gain_mask_radius = 1;
  double gain_mask_eps_ratio = 0.5;
  double gain_mask_a = 1.5;
  double gain_mask_b = 0.35;
  double gain_mask_max = 1.2;
  bool gain_mask_keep_dc = true;

  // 基底层异常热源/冷源屏蔽（在缩放区间统计之前）
  bool outlier_mask = true;
  double mask_hot = 800.0;
  double mask_cold = 800.0;
  double mask_hot_ratio = 0.75;
  double mask_cold_ratio = 0.75;
  int mask_iter = 7;

  // ⑦ 细节层引导滤波
  int detail_guided_radius = 4;
  double detail_guided_eps_ratio = 1.0;

  // ⑧ 基底层 CLAHE（融合前，默认开启）
  bool base_clahe = true;
  double clahe_clip = 1.2;
  int clahe_tile = 3;

  // ⑩ 融合后的空间熵增强（默认开启）
  bool final_enhance = true;
  double final_local_contrast = 1.2;
  double final_entropy_ref = 0.15;
  double final_output_max = 255.0;      ///< 增益掩膜只乘交流分量（保留细节层平均亮度）


  // 在线预览（默认开启）
  bool show = true;                   ///< 是否实时 imshow 各级结果
  int show_delay_ms = 30;             ///< waitKey 延时，越大播放越慢
  bool show_intermediate = false;     ///< 额外显示未后处理的缩放中间量
  int show_window_width = 480;        ///< 预览窗口宽度
};

void print_usage(const char* program) {
  std::cout
      << "用法: " << program << " [选项]\n"
      << "  --times <file>        时间戳列表（每行一个纳秒时间戳），决定处理顺序\n"
      << "  --images <dir>        16 位图像目录\n"
      << "  --output <dir>        输出目录（8 位 PNG）\n"
      << "  --debug-dir <dir>     中间结果输出目录（可选）\n"
      << "  --debug-every <n>     每 n 帧保存一次中间结果（默认 100）\n"
      << "  --suffix <.png>       图像后缀（默认 .png）\n"
      << "  --max-frames <n>      只处理前 n 帧\n"
      << "  --no-save             不写任何图像，仅统计耗时\n"
      << "  --detail-fpn-frames <n>  细节层 FPN 的两段式切换帧数（默认 50）：\n"
      << "                        前 n 帧用论文 SBNUC 建立初始 FPN，第 n 帧起改用\n"
      << "                        「相邻帧时间最小值 + EMA」逐步跟踪（初值就是 SBNUC 那张）\n"
      << "  --no-detail-fpn       关闭细节层 FPN（SBNUC 与相邻帧 EMA 都不做）\n"
      << "  --no-detail-sbnuc     只关掉 SBNUC 初始化阶段（第一帧起就用相邻帧 EMA）\n"
      << "  --no-fpn-track        只保留前 n 帧的 SBNUC，之后不再做细节层 FPN\n"
      << "  --fpn-ema-weight <w>  相邻帧 EMA 新样本权重（默认 0.005 → fpn×0.995+sample×0.005）\n"
      << "  --fpn-lag <n>         时间最小值的帧间隔（默认 5 = 当前帧与往前第 5 帧；1 = 相邻帧）\n"
      << "  --dsbnuc-tmax <v>     细节层 SBNUC 阈值上限 T_max（默认 50）\n"
      << "  --dsbnuc-tmin <v>     细节层 SBNUC 阈值下限 T_min（默认 5）\n"
      << "  --dsbnuc-lp-sigma <s> 只扣 n 的高频：n−Gauss(n,s)（默认 8，0=整张）\n"
      << "  --dsbnuc-warmup <n>   前 n 帧只估计不校正（默认 30）\n"
      << "  --dsbnuc-max-samples <n>  均值样本数封顶（默认 200；0=论文原样不封顶）\n"
      << "  --base-guided-radius <r>  基底层自引导滤波半径（默认 2 → 5x5 窗口）\n"
      << "  --base-guided-eps <k> 基底层 eps = k × 整帧方差（默认 0.05）\n"
      << "  --gain-eps <k>        增益掩膜 eps' = k × 整帧方差（默认 0.5；越小判为细节的面积越大）\n"
      << "  --gain-a <v>          增益 = a·min(W, max) + b（默认 a=1.5；论文值 2.5）\n"
      << "  --gain-b <v>          平坦区增益下限 = 噪声主开关（默认 b=0.35；论文值 0.2）\n"
      << "  --gain-max <v>        W 的截断上限（默认 1.2，论文值）\n"
      << "  --gain-radius <r>     增益掩膜窗口半径（默认 1 → 3x3，论文值）\n"
      << "  --gain-mode <ac|full> 掩膜只乘交流分量(ac，默认，保留平均亮度) / 整张乘(full)\n"
      << "  --no-outlier-mask     关闭基底层异常热源/冷源屏蔽（默认开启）\n"
      << "  --mask-hot <v>        热源判据：max_grid 极差 > v 才屏蔽（默认 800）\n"
      << "  --mask-cold <v>       冷源判据：min_grid 极差 > v 才屏蔽（默认 800）\n"
      << "  --mask-hot-ratio <r>  热源屏蔽比例：field > mean + r·(max−mean)（默认 0.75，越大屏蔽越少）\n"
      << "  --mask-cold-ratio <r> 冷源屏蔽比例：field < mean − r·(mean−min)（默认 0.75）\n"
      << "  --mask-iter <n>       掩膜消息传递迭代次数（默认 7）\n"
      << "  --detail-guided-eps <k>   ⑦ 细节层引导滤波 eps = k × 归一化后方差（默认 1.0，越大越糊但越干净）\n"
      << "  --detail-guided-radius <r> ⑦ 细节层引导滤波半径（默认 4 → 9x9）\n"
      << "  --no-base-clahe       关闭 ⑧ 基底层融合前的 CLAHE（默认开启）\n"
      << "  --clahe-clip <v>      基底层 CLAHE 限制对比度（默认 1.2）\n"
      << "  --clahe-tile <n>      基底层 CLAHE 网格数（默认 3 → 3x3）\n"
      << "  --no-final-enhance    关闭 ⑩ 融合后的空间熵增强（默认开启；关掉=只做 0-255 定标）\n"
      << "  --final-strength <λ>  熵门控局部对比强度（默认 1.2）\n"
      << "  --final-entropy-ref <E0>  局部熵门限（默认 0.15；E≥E0 视为有结构）\n"
      << "  --final-output-max <v>    ⑩ 定标后的输出上限（默认 255；调小=整体压暗/减对比）\n"

      << "  --no-show             关闭在线预览（默认开启；窗口内 ESC / q 停止）\n"
      << "  --show-delay <ms>     预览每帧等待时间（默认 30，越大越慢；最小 1）\n"
      << "  --show-all-stages     预览时额外显示未后处理的中间量\n"
      << "                        [5] base_scaled(0-153) / [6] detail_scaled\n"
      << "  --show-width <px>     预览窗口宽度（默认 480）\n"
      << "  --help                显示本帮助\n"
      << "\n默认预览窗口：\n"
      << "  [1] base     融合用基底层（缩放 + CLAHE，0-255）\n"
      << "  [2] detail   融合用细节层（缩放 + 增益补偿 + 引导滤波，0-255）\n"
      << "  [3] fused    最终输出 = 空间熵增强(融合结果)，0-255\n"
      << "  [4] fpn      细节层 FPN 估计（前 50 帧=SBNUC 结果，之后=相邻帧 EMA 估计）\n"
;
}

/// 解析命令行；返回值 false 表示参数非法（已打印错误原因）。
bool parse_options(int argc, char** argv, Options& options) {
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    auto require_value = [&](std::string& value) -> bool {
      if (i + 1 >= argc) {
        std::cerr << "选项 " << key << " 缺少参数\n";
        return false;
      }
      value = argv[++i];
      return true;
    };

    std::string value;
    if (key == "--help" || key == "-h") {
      print_usage(argv[0]);
      std::exit(EXIT_SUCCESS);
    } else if (key == "--times") {
      if (!require_value(value)) return false;
      options.times_file = value;
    } else if (key == "--images") {
      if (!require_value(value)) return false;
      options.image_dir = value;
    } else if (key == "--output") {
      if (!require_value(value)) return false;
      options.output_dir = value;
    } else if (key == "--debug-dir") {
      if (!require_value(value)) return false;
      options.debug_dir = value;
    } else if (key == "--suffix") {
      if (!require_value(value)) return false;
      options.suffix = value;
    } else if (key == "--debug-every") {
      if (!require_value(value)) return false;
      options.debug_every = std::max(1, std::atoi(value.c_str()));
    } else if (key == "--max-frames") {
      if (!require_value(value)) return false;
      options.max_frames = std::atoi(value.c_str());
    } else if (key == "--show") {
      options.show = true;
    } else if (key == "--no-show") {
      options.show = false;
    } else if (key == "--show-delay") {
      if (!require_value(value)) return false;
      options.show_delay_ms = std::max(1, std::atoi(value.c_str()));
    } else if (key == "--show-all-stages") {
      options.show_intermediate = true;
    } else if (key == "--show-width") {
      if (!require_value(value)) return false;
      options.show_window_width = std::max(120, std::atoi(value.c_str()));
    } else if (key == "--detail-fpn-frames") {
      if (!require_value(value)) return false;
      options.detail_fpn_sbnuc_frames = std::max(0, std::atoi(value.c_str()));
    } else if (key == "--no-detail-fpn") {
      options.detail_fpn = false;
    } else if (key == "--no-fpn-track") {
      options.detail_fpn_tracking = false;
    } else if (key == "--fpn-lag") {
      if (!require_value(value)) return false;
      options.fpn_frame_lag = std::max(1, std::atoi(value.c_str()));
    } else if (key == "--fpn-ema-weight") {
      if (!require_value(value)) return false;
      options.fpn_ema_weight = std::atof(value.c_str());
    } else if (key == "--no-detail-sbnuc") {
      options.detail_sbnuc_enabled = false;
    } else if (key == "--dsbnuc-tmax") {
      if (!require_value(value)) return false;
      options.dsbnuc_tmax = std::atof(value.c_str());
    } else if (key == "--dsbnuc-tmin") {
      if (!require_value(value)) return false;
      options.dsbnuc_tmin = std::atof(value.c_str());
    } else if (key == "--dsbnuc-lp-sigma") {
      if (!require_value(value)) return false;
      options.dsbnuc_lp_sigma = std::atof(value.c_str());
    } else if (key == "--dsbnuc-warmup") {
      if (!require_value(value)) return false;
      options.dsbnuc_warmup = std::max(0, std::atoi(value.c_str()));
    } else if (key == "--dsbnuc-max-samples") {
      if (!require_value(value)) return false;
      options.dsbnuc_max_samples = std::atoi(value.c_str());
    } else if (key == "--base-guided-radius") {
      if (!require_value(value)) return false;
      options.base_guided_radius = std::max(1, std::atoi(value.c_str()));
    } else if (key == "--base-guided-eps") {
      if (!require_value(value)) return false;
      options.base_guided_eps_ratio = std::atof(value.c_str());
    } else if (key == "--gain-eps") {
      if (!require_value(value)) return false;
      options.gain_mask_eps_ratio = std::atof(value.c_str());
    } else if (key == "--gain-a") {
      if (!require_value(value)) return false;
      options.gain_mask_a = std::atof(value.c_str());
    } else if (key == "--gain-b") {
      if (!require_value(value)) return false;
      options.gain_mask_b = std::atof(value.c_str());
    } else if (key == "--gain-max") {
      if (!require_value(value)) return false;
      options.gain_mask_max = std::atof(value.c_str());
    } else if (key == "--gain-radius") {
      if (!require_value(value)) return false;
      options.gain_mask_radius = std::max(1, std::atoi(value.c_str()));
    } else if (key == "--no-outlier-mask") {
      options.outlier_mask = false;
    } else if (key == "--mask-hot") {
      if (!require_value(value)) return false;
      options.mask_hot = std::atof(value.c_str());
    } else if (key == "--mask-cold") {
      if (!require_value(value)) return false;
      options.mask_cold = std::atof(value.c_str());
    } else if (key == "--mask-hot-ratio") {
      if (!require_value(value)) return false;
      options.mask_hot_ratio = std::atof(value.c_str());
    } else if (key == "--mask-cold-ratio") {
      if (!require_value(value)) return false;
      options.mask_cold_ratio = std::atof(value.c_str());
    } else if (key == "--mask-iter") {
      if (!require_value(value)) return false;
      options.mask_iter = std::max(0, std::atoi(value.c_str()));
    } else if (key == "--detail-guided-radius") {
      if (!require_value(value)) return false;
      options.detail_guided_radius = std::max(1, std::atoi(value.c_str()));
    } else if (key == "--detail-guided-eps") {
      if (!require_value(value)) return false;
      options.detail_guided_eps_ratio = std::atof(value.c_str());
    } else if (key == "--final-enhance") {
      options.final_enhance = true;
    } else if (key == "--no-base-clahe") {
      options.base_clahe = false;
    } else if (key == "--clahe-clip") {
      if (!require_value(value)) return false;
      options.clahe_clip = std::atof(value.c_str());
    } else if (key == "--clahe-tile") {
      if (!require_value(value)) return false;
      options.clahe_tile = std::max(1, std::atoi(value.c_str()));
    } else if (key == "--no-final-enhance") {
      options.final_enhance = false;
    } else if (key == "--final-strength") {
      if (!require_value(value)) return false;
      options.final_local_contrast = std::atof(value.c_str());
    } else if (key == "--final-output-max") {
      if (!require_value(value)) return false;
      options.final_output_max = std::atof(value.c_str());
    } else if (key == "--final-entropy-ref") {
      if (!require_value(value)) return false;
      options.final_entropy_ref = std::atof(value.c_str());
    } else if (key == "--gain-mode") {
      if (!require_value(value)) return false;
      if (value == "ac") {
        options.gain_mask_keep_dc = true;
      } else if (value == "full") {
        options.gain_mask_keep_dc = false;
      } else {
        std::cerr << "--gain-mode 只支持 ac 或 full，收到: " << value << "\n";
        return false;
      }
    } else if (key == "--no-save") {
      options.save = false;
    } else {
      std::cerr << "未知选项: " << key << "\n";
      return false;
    }
  }
  return true;
}

/// 保存中间结果，便于排查算法每一步的效果。
void save_debug_frames(const fs::path& debug_dir, const std::string& stem,
                       const thermal_enhance::FrameDebug& debug) {
  thermal_enhance::write_image_u8(debug_dir / (stem + "_1_gain.png"), debug.gain_u8);
  thermal_enhance::write_image_u8(debug_dir / (stem + "_2_base_scaled.png"), debug.base_scaled);
  thermal_enhance::write_image_u8(debug_dir / (stem + "_3_detail_scaled.png"),
                                  debug.detail_scaled);
  thermal_enhance::write_image_u8(debug_dir / (stem + "_4_fpn.png"), debug.fpn);
  thermal_enhance::write_image_u8(debug_dir / (stem + "_5_detail_denoised.png"),
                                  debug.detail_denoised);
  thermal_enhance::write_image_u8(debug_dir / (stem + "_6_detail_guided.png"),
                                  debug.detail_guided);
  thermal_enhance::write_image_u8(debug_dir / (stem + "_7_base_final.png"), debug.base_final);
  thermal_enhance::write_image_u8(debug_dir / (stem + "_8_base_mask.png"), debug.base_mask);
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_options(argc, argv, options)) {
    print_usage(argv[0]);
    return EXIT_FAILURE;
  }

  std::vector<fs::path> frames;
  try {
    frames = thermal_enhance::load_frame_sequence(options.times_file, options.image_dir,
                                                  options.suffix);
  } catch (const std::exception& error) {
    std::cerr << "读取序列失败: " << error.what() << "\n";
    return EXIT_FAILURE;
  }
  if (options.max_frames > 0 && options.max_frames < static_cast<int>(frames.size())) {
    frames.resize(static_cast<size_t>(options.max_frames));
  }

  if (options.save) {
    std::error_code ec;
    fs::create_directories(options.output_dir, ec);
    if (ec) {
      std::cerr << "无法创建输出目录: " << options.output_dir << "\n";
      return EXIT_FAILURE;
    }
    if (!options.debug_dir.empty()) {
      fs::create_directories(options.debug_dir, ec);
      if (ec) {
        std::cerr << "无法创建中间结果目录: " << options.debug_dir << "\n";
        return EXIT_FAILURE;
      }
    }
  }

  thermal_enhance::PipelineConfig config;
  config.detail_fpn_sbnuc_frames = options.detail_fpn ? options.detail_fpn_sbnuc_frames : 0;
  config.detail_fpn_tracking = options.detail_fpn && options.detail_fpn_tracking;
  config.fpn_ema_weight = options.fpn_ema_weight;
  config.fpn_frame_lag = options.fpn_frame_lag;
  config.detail_sbnuc.enabled = options.detail_sbnuc_enabled;
  config.detail_sbnuc.t_max = options.dsbnuc_tmax;
  config.detail_sbnuc.t_min = options.dsbnuc_tmin;
  config.detail_sbnuc.lp_sigma = options.dsbnuc_lp_sigma;
  config.detail_sbnuc.warmup_frames = options.dsbnuc_warmup;
  config.detail_sbnuc.max_samples = options.dsbnuc_max_samples;
  config.base_guided_radius = options.base_guided_radius;
  config.base_guided_eps_ratio = options.base_guided_eps_ratio;
  config.gain_mask_radius = options.gain_mask_radius;
  config.gain_mask_eps_ratio = options.gain_mask_eps_ratio;
  config.gain_mask_a = options.gain_mask_a;
  config.gain_mask_b = options.gain_mask_b;
  config.gain_mask_max = options.gain_mask_max;
  config.gain_mask_keep_dc = options.gain_mask_keep_dc;
  config.outlier_mask.enabled = options.outlier_mask;
  config.outlier_mask.hot_range_threshold = options.mask_hot;
  config.outlier_mask.cold_range_threshold = options.mask_cold;
  config.outlier_mask.hot_ratio = options.mask_hot_ratio;
  config.outlier_mask.cold_ratio = options.mask_cold_ratio;
  config.outlier_mask.message_passing_iterations = options.mask_iter;
  config.detail_guided_radius = options.detail_guided_radius;
  config.detail_guided_eps_ratio = options.detail_guided_eps_ratio;
  config.base_clahe = options.base_clahe;
  config.clahe_clip_limit = options.clahe_clip;
  config.clahe_tile_grid = options.clahe_tile;
  config.final_enhance = options.final_enhance;
  config.final_local_contrast = options.final_local_contrast;
  config.final_entropy_ref = options.final_entropy_ref;
  config.final_output_max = options.final_output_max;
  thermal_enhance::ThermalEnhancer enhancer(config);

  // 在线预览（默认开启；无显示环境时自动降级）
  thermal_enhance::PreviewDisplay::Config display_config;
  display_config.show_intermediate = options.show_intermediate;
  display_config.window_width = options.show_window_width;
  std::unique_ptr<thermal_enhance::PreviewDisplay> display;
  if (options.show) {
    display = std::make_unique<thermal_enhance::PreviewDisplay>(display_config);
    if (!display->enabled()) {
      display.reset();
    }
  }

  char fusion_buffer[96];
  std::snprintf(fusion_buffer, sizeof(fusion_buffer),
                "线性加权相加 base×%.2f + detail×%.2f", config.fusion_base_gain,
                config.fusion_detail_gain);
  const std::string fusion_text = fusion_buffer;

  std::cout << "帧数: " << frames.size() << "\n"
            << "时间戳列表: " << options.times_file << "\n"
            << "图像目录:   " << options.image_dir << "\n"
            << "输出目录:   " << options.output_dir << "\n"
            << "在线预览:   " << (display ? "开启（ESC / q 停止）" : "关闭") << "\n"
            << "融合方式:   " << fusion_text << "\n";

  double total_ms = 0.0;
  int convergence_frame = -1;
  size_t processed = 0;

  for (size_t index = 0; index < frames.size(); ++index) {
    const fs::path& frame_path = frames[index];
    const std::string stem = frame_path.stem().string();

    const cv::Mat raw = thermal_enhance::read_image_u16(frame_path);

    const auto start = std::chrono::steady_clock::now();
    const cv::Mat enhanced = enhancer.process(raw);
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(stop - start).count();
    total_ms += elapsed_ms;
    ++processed;

    if (convergence_frame < 0 && enhancer.fpn_initialized()) {
      convergence_frame = static_cast<int>(index) + 1;
      if (config.detail_fpn_sbnuc_frames > 0 && config.detail_sbnuc.enabled) {
        std::cout << "[FPN] 第 " << config.detail_fpn_sbnuc_frames
                  << " 帧 SBNUC 初始化结束，从第 " << convergence_frame
                  << " 帧起由相邻帧 EMA(" << std::fixed << std::setprecision(3)
                  << (1.0 - config.fpn_ema_weight) << "/" << config.fpn_ema_weight
                  << ") 接管跟踪\n";
      } else {
        std::cout << "[FPN] 无 SBNUC 初始化阶段，第 " << convergence_frame
                  << " 帧起直接用相邻帧 EMA(" << std::fixed << std::setprecision(3)
                  << (1.0 - config.fpn_ema_weight) << "/" << config.fpn_ema_weight
                  << ") 跟踪\n";
      }
    }

    if (options.save) {
      thermal_enhance::write_image_u8(options.output_dir / (stem + ".png"), enhanced);
      if (!options.debug_dir.empty() && options.debug_every > 0 &&
          static_cast<int>(index) % options.debug_every == 0) {
        save_debug_frames(options.debug_dir, stem, enhancer.debug());
      }
    }

    if (config.log_every_n_frames > 0 &&
        static_cast<int>(index) % config.log_every_n_frames == 0) {
      const thermal_enhance::FrameDebug& debug = enhancer.debug();
      double fpn_mean = 0.0;
      double fpn_std = 0.0;
      if (!debug.detail_fpn.empty()) {
        cv::Scalar fpn_mean_s, fpn_std_s;
        cv::meanStdDev(debug.detail_fpn, fpn_mean_s, fpn_std_s);
        fpn_mean = fpn_mean_s[0];
        fpn_std = fpn_std_s[0];
      }
      std::cout << std::setw(5) << index << " | " << std::fixed << std::setprecision(1)
                << std::setw(6) << elapsed_ms << " ms"
                << " | base[" << debug.base_lower << ", " << debug.base_upper << "]"
                << " detail[" << debug.detail_lower << ", " << debug.detail_upper << "]"
                << " guided[" << debug.guided_lower << ", " << debug.guided_upper << "]"
                << " fpn[" << std::setprecision(2) << fpn_mean << ", " << fpn_std << "]"
                << std::setprecision(1)
                << " energy=" << std::setprecision(0) << debug.change_energy << "\n";
    }

    if (display) {
      const int key = display->show(enhancer.debug(), enhanced, static_cast<int>(index),
                                    options.show_delay_ms);
      if (key == 27 || key == 'q' || key == 'Q') {
        std::cout << "收到退出按键，在第 " << index << " 帧停止\n";
        break;
      }
      if (!display->enabled()) {
        display.reset();  // 显示后端异常，后续帧自动降级为不显示
      }
    }
  }

  const double average_ms = processed == 0 ? 0.0 : total_ms / processed;
  std::cout << "完成 " << processed << " 帧，平均 " << std::fixed << std::setprecision(2)
            << average_ms << " ms/帧（约 "
            << (average_ms > 0.0 ? 1000.0 / average_ms : 0.0) << " FPS）\n";
  return EXIT_SUCCESS;
}
