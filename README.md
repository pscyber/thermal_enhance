# thermal_enhance

红外（16 bit 原始热像）图像增强 —— 独立 C++ 实现，**不含 ROS 依赖**。

输入按时间顺序排列的 16 位原始帧（640×512、30 fps 序列），逐帧输出 8 位增强灰度 PNG。
只做图像处理：引导滤波分层 + 细节层固定图案噪声抑制 + 局部对比增强，全部 CPU 实时
（约 23 ms/帧，≈43 FPS，8 核 OpenMP）。

依赖 OpenCV 4 主模块（core / imgproc / imgcodecs / highgui），**不需要 contrib**。

---

## 效果

### 与 AGC 基线对比（同帧对照）

![indoor2](docs/indoor2_compare.png)

![outdoor4](docs/outdoor4_compare.png)

左：AGC 基线（`mean ± 2.5σ` 截断线性拉伸）。右：本方法输出。

| 数据集（帧） |  | 灰度熵 (bit) | 梯度 | 均值 | 平坦区 σ |
|---|---|---|---|---|---|
| indoor2（帧 600） | AGC | 7.07 | 12.61 | 127.5 | — |
| | **本方法** | **7.20** | **20.28** | 129.8 | 37.27 |
| outdoor4（帧 300） | AGC | 6.04 | 5.29 | 130.5 | — |
| | **本方法** | **6.41** | **14.08** | 127.3 | 38.48 |

（梯度 = `|Sobel_x|` 均值；平坦区 σ = 原始图 5×5 局部 σ < 20 counts 的区域内的标准差。）

### 定量指标（indoor2，1281 帧）

| 指标 | 数值 |
|---|---|
| 处理速度 | **23.5 ms/帧**（≈43 FPS，640×512，8 核 OpenMP，含落盘） |
| 输出灰度熵 | 6.6 ~ 7.2 bit（上限 8） |
| 输出灰度利用 | 256 级全占满（AGC 基线约 174 级） |
| 亮度稳定性 | 帧间均值跳动 `mean|Δ|` = **0.65**（输出均值 117~140） |
| 饱和像素 | < 1% |
| 细节层噪声（⑦ 前 → ⑦ 后） | 平坦区 σ 17.5 → 4.7；纹理区 σ 24.5 → 14.8 |

### 在线预览

默认开启 4 个窗口（`--no-show` 关闭，`--show-all-stages` 再多 4 个）：

| 窗口 | 内容 |
|---|---|
| `[1] base` | 融合用基底层（缩放 + CLAHE，0–255） |
| `[2] detail` | 融合用细节层（缩放 + 扣 FPN + 增益掩膜 + 引导滤波，0–255） |
| `[3] fused` | 最终输出 |
| `[4] fpn` | 细节层固定图案噪声估计 |
| `[5] base_scaled` / `[6] detail_scaled` / `[7] gain mask` / `[8] entropy` | `--show-all-stages` 时的中间量 |

---

## 方法

### 流程总览

```
             16 bit 原始帧
                   │
    ┌──────────────┼────────────────────────────────────────┐
    ▼              ▼                                        ▼
 ①' 增益掩膜     ② 基底层（自引导滤波）               ③ 分层 detail = raw − base
   W（论文 Eq.8）   base = guidedFilter(raw, raw)        （16 bit 有符号残差）
   gain = a·W + b                                        │
    │                                                    ▼
    │                                   ④ 异常热源/冷源掩膜 → σ 剔除 + 16 帧滑窗定标
    │                                      base_scaled [0,153]
    │                                                    │
    │                                   ④' 细节层 FPN 第一段（帧 0~49）：SBNUC
    │                                                    ▼
    │                                   ⑤ 细节层 FPN 第二段（第 50 帧起）：
    │                                      时间最小值(lag 5) + EMA(0.995/0.005)
    │                                                    ▼
    │                                   ⑥ 细节层定标：σ 剔除 + 滑窗 → [0,97.5] ×2.4
    │                                                    ▼
    └───────────────────────────────▶   ⑦ 细节层增益掩膜 + 引导滤波 → detail_guided
                                                        │
                                   ⑧ 基底层 CLAHE ──────┘
                                                        ▼
                                   ⑨ 融合：base × 0.6 + detail × 0.4
                                                        ▼
                                   ⑩ 空间熵增强：滑窗定标 → 局部熵门控局部对比 → 8 bit 输出
```

### ①′ 增益掩膜（替代双边滤波权重）

参考 Liu & Zhao, *"Detail enhancement for high-dynamic-range infrared images based on guided
image filter"*, Infrared Phys. Technol. 67 (2014) 138–147：引导滤波的核权重本身反映空间细节，
可以当作细节层的**自适应增益掩膜**（Eq.8）：

```
W(i,j)    = (1/|w|) · Σ_{(m,n)∈w_ij} (I(i,j) − μ_{m,n})² / (σ²_{m,n} + eps′)
gain(i,j) = a · min(W(i,j), W_max) + b
```

`w_ij` 为 3×3 窗口，`μ/σ²` 取以 (m,n) 为中心的窗口统计，`eps′ = 0.5 × 整帧方差`。
默认 `a=1.5, b=0.35, W_max=1.2`（增益 0.35~1.2）：平坦区压噪声、强结构放大细节；
`b` 是噪声主开关，`a` 控边缘增益。实现见 `guided_gain_mask()`（先把引导图减整帧均值再算，
避免 float32 下 `corr − mean²` 的相消误差）。

### ② 基底层

自引导滤波 `base = guidedFilter(guide=raw, src=raw, r=2, eps=0.05×整帧方差)`：
局部方差 ≫ eps 就保边、≪ eps 就抹平。float32 下先减整帧均值再滤波，滤完加回并回 16 bit。

### ③ 分层

`detail = raw − base`（16 bit 有符号残差，std ≈ 8.6 counts）。

### ④ 基底层：异常热源/冷源掩膜 + 定标

**掩膜**（排除热水杯、太阳、天空这类极值，避免它们决定整帧动态范围）：

```
① 划成 20 列 × 30 行网格，逐格取 max / min → max_grid / min_grid
② 触发：max(max_grid) − mean(max_grid) > 800（热源）
        mean(min_grid) − min(min_grid) > 800（冷源）
③ 触发的网格图迭代 7 次 message_passing（每格与 3×3 邻域含自身的均值比较：
   热源取大、冷源取小），再双线性放大回整幅尺寸得 field
④ 只屏蔽"很热/很冷"的一小块：
   热源 field > mean + hot_ratio ·(max−mean)；冷源 field < mean − cold_ratio ·(mean−min)
   （ratio 默认 0.75 → 实测只屏蔽 ~10% 画面）
```

**定标**：`σ 剔除 + 16 帧滑窗均值` —— 整帧 `mean ± 3σ` 剔除离群点，在剩余（且未被掩膜屏蔽的）
像素上取 min/max，压入 16 帧滑窗求均值，线性映射到 `[0, 153]`（=255×0.6）并饱和裁剪。
掩膜只影响区间统计，不改像素本身。

### ④′ / ⑤ 细节层固定图案噪声（FPN）抑制：两段式

固定在传感器坐标的图案（微测辐射热计的非均匀性）没有空间规律可循，只能靠**时间维度**分离。

**第一段（帧 0~49）：SBNUC**（Liu et al., Infrared Phys. Technol. 96 (2019) 22–29）
相邻像素差分的时间统计，作用在**缩放之前的有符号浮点细节层**上：

```
D(f) = U(i,j) − U(i,j−1)  （或纵向）
若 |D(f) − D̂(f−1)| ≤ T(N):
    L ← (1−λ(N))·L + λ(N)·D ;  D̂ ← [N_eff·D̂ + L]/(N_eff+1) ;  N ← N+1
T(N)/λ(N) 随 N 三段收紧（n1=10, n2=50；t_max=50, t_min=5, λ0=0.2）
n = 由 D̂ 递归积分回 FPN 本值（首行/首列累加，内部取四邻平均）
```

`warmup_frames=30` 前 30 帧只估计不校正；`lp_sigma=8` 只扣 `n − Gaussian(n)`（高频部分）；
`max_samples=200` 让均值权重固定 1/201，可长期跟踪。

**第二段（第 50 帧起）：时间最小值 + EMA**（同样在有符号浮点域，与第一段同量纲，初值直接
用第一段的 `n`）：

```
static = min(detail_t, detail_{t−lag})          // lag = 5 帧
fpn   ← fpn × 0.995 + static × 0.005            // 仅在帧间变化能量 > 1e5 时更新
detail_clean = detail − fpn                     // 保留符号，不截断
```

放在有符号（零均值）域的原因：设 `detail = FPN + D`，则
`E[min(detail_t, detail_{t−lag})] = mean(detail) − E|Δ|/2`；若 detail 非负（如缩放后的 8 位域，
直流 ≈117），`min(D_t, D_{t−lag}) ≥ 0` 恒成立，估计值会被系统性抬到"直流 − E|Δ|/2"
（实测 104.6，公式算得 104.6），学到的主要是直流而不是图案，扣掉会把静态纹理和亮度一起吃掉。

### ⑥ 细节层定标

与 ④ 同构（σ 剔除 + 16 帧滑窗均值）：`[lower, upper] → [0, 97.5]`（=250×0.39），再整体
×2.4。细节层没有网格统计，只做全局 σ 剔除。

### ⑦ 细节层增益掩膜 + 引导滤波

```
dc      = mean(detail_scaled)                        // 保住细节层直流（平均亮度）
boost   = dc + gain × (detail_scaled − dc)           // 只乘交流分量
lo, hi  = 16 帧滑窗平均的 (min, max)(boost)
norm    = clip((boost − lo)/(hi − lo), 0, 1)
eps     = 1.0 × var(norm)                            // 相对化正则项
guided  = guidedFilter(norm, norm, r=4, eps)         // 去随机噪声、保边
detail  = guided × 255
```

- 归一化区间用**滑窗平均的 min/max**（不用逐帧 min-max）：增益掩膜把 85% 像素压到直流附近后，
  逐帧 min-max 的上下界几乎完全由最强的那 1% 边缘像素决定，实测细节层亮度帧间跳动
  `mean|Δ|` 达 9 灰阶，滑窗后降到 0.6。
- `eps` 必须相对化（`× var(norm)`），与 ② 的 `eps = ratio × 整帧方差` 同构；固定 eps 在掩膜
  改写直方图后会把细节层整体抹平。

### ⑧ 基底层 CLAHE

`CLAHE(clipLimit=1.2, tileGridSize=3×3)`，输入 ④ 缩放后的基底层（0–153），输出 0–255。

### ⑨ 融合

```
out = base_clahe × 0.6 + detail_guided × 0.4      // float 域相加后统一饱和到 8 bit
```

### ⑩ 空间熵增强（融合之后）

```
(lo,hi) = σ 剔除 + 16 帧滑窗均值(fused，排除掩膜像素)
s       = clip((fused − lo)/(hi − lo)) · 255
E       = 局部熵图：−Σ_k p_k·log₂ p_k / log₂(bins)      // 7×7 窗、16 个量化灰级、∈[0,1]
g       = clip(E / 0.15, 0, 1)，被掩膜屏蔽处 g = 0
out     = s + λ·g·(s − guidedFilter(s, r=4, eps=15))     // λ = 1.2
```

用局部熵门控而不是全局直方图均衡：直方图类映射按灰度级投票，而平坦区的灰度被纹理区共用，
实测全局 HE / 局部熵加权 HE（LEWHE）会把平坦区噪声拉高 2~4 倍（σ 17.5 → 54~70）；
局部熵门控只提"有结构处"的对比，平坦区基本不动（梯度 +55%、平坦区噪声 +2%、
亮边过冲 3.2% → 4.1%）。

局部熵图用可分离滑窗直方图实现（横向滚动 + 纵向累加 + 列方向分块并行），耗时约 5 ms/帧。

### 默认参数

| 阶段 | 参数 | 默认值 |
|---|---|---|
| ①′ 增益掩膜 | `gain_mask_radius` / `gain_mask_eps_ratio` | 1（3×3） / 0.5 |
| | `gain_mask_a` / `b` / `max` / `keep_dc` | 1.5 / 0.35 / 1.2 / true（只乘交流） |
| ② 基底层 | `base_guided_radius` / `base_guided_eps_ratio` | 2（5×5） / 0.05 |
| ④ 掩膜 | `grid` / `hot,cold_range_threshold` / `iter` / `ratio` | 20×30 / 800,800 / 7 / 0.75 |
| ④、⑥、⑩ 定标 | `window_length` / `clip_sigma` | 16 / 3.0 |
| | `base_output_max` / `detail_output_max` / `detail_boost` | 153 / 97.5 / 2.4 |
| ④′ SBNUC | `detail_fpn_sbnuc_frames` / `warmup` / `max_samples` | 50 / 30 / 200 |
| | `t_max` / `t_min` / `n1` / `n2` / `λ0` / `lp_sigma` | 50 / 5 / 10 / 50 / 0.2 / 8 |
| ⑤ EMA | `fpn_ema_weight` / `fpn_frame_lag` / `fpn_min_change_energy` | 0.005 / 5 / 1e5 |
| ⑦ 细节层 | `detail_guided_radius` / `detail_guided_eps_ratio` | 4（9×9） / 1.0 |
| ⑧ CLAHE | `clahe_clip_limit` / `clahe_tile_grid` | 1.2 / 3 |
| ⑨ 融合 | `fusion_base_gain` / `fusion_detail_gain` | 0.6 / 0.4 |
| ⑩ 熵增强 | `final_entropy_radius` / `bins` / `entropy_ref` | 3（7×7） / 16 / 0.15 |
| | `final_local_contrast` / `guided_radius` / `guided_eps` / `output_max` | 1.2 / 4 / 15 / 255 |

所有参数都在 `include/thermal_enhance/config.hpp`，常用项有命令行开关（见下表）。

---

## 安装编译

### 依赖

- C++17 编译器（g++ ≥ 9）
- CMake ≥ 3.10
- OpenCV ≥ 4（只需要 `core` / `imgproc` / `imgcodecs` / `highgui`，**不用 contrib**）
- OpenMP（可选，有则逐像素循环自动并行）

Debian/Ubuntu：

```bash
sudo apt install build-essential cmake libopencv-dev
```

### 编译

```bash
cd thermal_enhance
mkdir -p build && cd build
cmake ..
make -j$(nproc)
```

产物：`build/thermal_enhance`（可执行文件）+ `build/libthermal_enhance_core.a`（静态库，可复用
里面的管线，头文件在 `include/thermal_enhance/`）。

### 运行

```bash
./build/thermal_enhance \
  --times  <数据集>/times.txt \
  --images <数据集>/cam0/data \
  --output output
```

- `times.txt`：每行一个纳秒时间戳，**按它的顺序读图**（滑窗与 FPN 都依赖帧间时序）；
  图像目录里的文件名是 `<时间戳>.png`，图像为 16 位单通道。
- 输出：`output/<时间戳>.png`，8 位灰度。
- 不带参数时默认读 `../indoor2`（`--help` 看全部选项）；**在线预览默认开启**，窗口内 ESC / q
  停止，无显示环境会自动降级为不弹窗。

常用选项：

| 选项 | 说明 |
|---|---|
| `--no-show` | 关闭在线预览（批处理更快） |
| `--max-frames <n>` | 只处理前 n 帧（快速调试） |
| `--no-save` | 只跑不落盘，用于测速 |
| `--debug-dir <dir>` / `--debug-every <n>` | 每隔 n 帧保存中间结果：`_1_gain` `_2_base_scaled` `_3_detail_scaled` `_4_fpn` `_5_detail_denoised` `_6_detail_guided` `_7_base_final` `_8_base_mask` |
| `--no-detail-fpn` / `--detail-fpn-frames <n>` / `--fpn-ema-weight <w>` / `--fpn-lag <n>` | 细节层 FPN 两段式：总开关 / 切换帧数（50）/ EMA 权重（0.005）/ 时间最小值帧间隔（5） |
| `--no-outlier-mask` / `--mask-hot <v>` / `--mask-cold <v>` / `--mask-hot-ratio <r>` / `--mask-cold-ratio <r>` | 异常热源/冷源屏蔽 |
| `--gain-a <v>` / `--gain-b <v>` / `--gain-eps <k>` / `--gain-max <v>` / `--gain-mode <ac\|full>` | 细节层增益掩膜 |
| `--detail-guided-radius <r>` / `--detail-guided-eps <k>` | ⑦ 细节层引导滤波 |
| `--no-base-clahe` / `--clahe-clip <v>` / `--clahe-tile <n>` | ⑧ 基底层 CLAHE |
| `--no-final-enhance` / `--final-strength <λ>` / `--final-entropy-ref <E0>` / `--final-output-max <v>` | ⑩ 空间熵增强（默认开启） |
| `--show-delay <ms>` / `--show-width <px>` / `--show-all-stages` | 预览相关 |

### 参考实现校验（可选）

`tools/verify_reference.py` 用 numpy 逐式复刻了整条链路，与 C++ 第 0 帧的中间结果逐像素比对
（第 0 帧所有时序状态都退化成单帧值，可以逐级校验每个算子）：

```bash
./build/thermal_enhance --no-show --max-frames 1 --output /tmp/out --debug-dir /tmp/dbg --debug-every 1
python3 tools/verify_reference.py \
    --times  <数据集>/times.txt --images <数据集>/cam0/data \
    --debug-dir /tmp/dbg --output-dir /tmp/out
```

```
增益掩膜             OK  完全相同=100.000%  max|d|=0
基底层缩放            OK  完全相同=99.998%   max|d|=1
细节层缩放            OK  完全相同=99.981%   max|d|=5
细节层引导滤波          OK  完全相同=99.968%   max|d|=2
⑧ 基底层(融合前)       OK  完全相同=99.998%   max|d|=2
融合输出             OK  完全相同=99.970%   max|d|=2
热源/冷源屏蔽掩膜        OK  完全相同=100.000%  max|d|=0
```

残余差异全部来自 C++（float32）与参考实现（float64）的舍入漂移。

`tools/make_preview.py` 可以生成 AGC 基线 vs 本方法的对比视频（左右拼接）。

---

## 目录结构

```
thermal_enhance/
├── CMakeLists.txt
├── README.md
├── docs/                    效果对比图（README 引用）
├── include/thermal_enhance/
│   ├── config.hpp           全部可调参数（默认值即当前算法参数）
│   ├── filters.hpp          引导滤波 / 增益掩膜(Eq.8) / 局部熵 / 熵门控增强 / CLAHE
│   ├── outlier_mask.hpp     异常热源/冷源屏蔽（网格 + 消息传递 + 阈值）
│   ├── sbnuc.hpp            相邻差分时间统计的 FPN 估计（细节层第一段）
│   ├── temporal.hpp         σ 剔除 + 滑窗范围估计 + FPN 估计器（第二段）
│   ├── pipeline.hpp         帧间状态机 + 处理管线 + FrameDebug
│   ├── display.hpp          在线预览（highgui）
│   └── io.hpp               序列读取 / 图像写出
├── src/
│   ├── filters.cpp  outlier_mask.cpp  sbnuc.cpp  temporal.cpp
│   ├── pipeline.cpp  display.cpp  io.cpp  main.cpp
└── tools/
    ├── verify_reference.py  numpy 参考实现 + 逐像素校验
    └── make_preview.py      AGC vs 本方法 对比视频
```

## 参考

1. K. He, J. Sun, X. Tang. *Guided Image Filtering.* ECCV 2010.
2. N. Liu, D. Zhao. *Detail enhancement for high-dynamic-range infrared images based on guided
   image filter.* Infrared Physics & Technology 67 (2014) 138–147.
3. C. Liu, X. Sui, Y. Liu, X. Kuang, G. Gu, Q. Chen. *FPN estimation based nonuniformity
   correction for infrared imaging system.* Infrared Physics & Technology 96 (2019) 22–29.
4. J. Chen, P. Hou, H. Zhao, Z. Cao, J. Zhao. *EAMT-SLAM: Edge-Aided Monocular Thermal Sensor
  SLAM in Low-Illumination Environments.* IEEE Sensors Journal, 24(20): 33371–33386, 2024.
  DOI: [10.1109/JSEN.2024.3452557](https://doi.org/10.1109/JSEN.2024.3452557)
