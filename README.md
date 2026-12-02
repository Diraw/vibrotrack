# vibrotrack

Dense particle tracking and dataset archiving for quasi-2D vibrated granular monolayers.

`vibrotrack` turns a directory of high-speed TIFF frames into a self-describing,
hash-checked particle dataset: per-frame centres, radii, orientations, track ids, a
geometry product, and batch-level admission gates. It is deliberately independent of any
lab-specific physics package — the only inputs are frames, a calibration file, and a
boundary mask.

> 中文快速开始见下一节。这个仓库只放**提取与归档工具**，不放原始数据、不放具体课题结论。

## 它做什么

```text
TIFF frames + apparatus.yaml + boundary mask (or `vibrotrack mask`)
        │
        ▼
   detect (v1/v2)  →  link (v1/v2)  →  chunk_*.npz
        │
        ▼
   geometry.json  →  dataset.json  →  index.json / acceptance.json
```

- **检测**：模板匹配 + 固定半径圆心拟合（v2），支持贴壁搜索带和冻结壁盘剔除。
- **链接**：运动预测 + 门内匈牙利分配 + ≤N 帧补链（v2）。
- **几何**：外缘包络圆拟合容器中心，给出壁半径、等 access 半径、`phi`。
  稠密床的包络拟合可能失败；`centre_quality.gate_passed=false` 时壁半径不可信，
  用 `geometry --wall-radius-px`（或 `--container-radius-mm`）显式给出。
- **归档**：每个 case 写 `dataset.json`；每个批次写 `index.json`、`acceptance.json`；
  `verify` 重算产物哈希。`archive` 写入冻结快照和 `FROZEN.json`。复核和归档等级见[数据工作流](docs/DATA_WORKFLOW.md)。

## 安装

```bash
python -m pip install -e .
# 或者从 GitHub 安装
python -m pip install "vibrotrack @ git+https://github.com/Diraw/vibrotrack.git@v0.10.2"
```

依赖：`numpy`、`scipy`、`opencv-python`、`pillow`、`pyyaml`。Linux 服务器如果报
`libGL.so.1`，安装 `libgl1`，或改用 `opencv-python-headless`。

## 快速开始

### 1. 准备三样东西

```text
my_project/
  frames/                  # 8-bit 或 16-bit TIFF（.tiff/.tif），文件名按帧号排序
  apparatus.yaml           # 复制 examples/apparatus.example.yaml 后修改
  masks/                   # 可选：自动生成，确认后再用
```

`apparatus.yaml` 最少要改：

```yaml
fps: 10.0
px_per_mm: 5.1558
particle:
  diameter_mm: 14.0
  nominal_n: 485
boundary:
  mask: masks/case01/interior_mask.png
```

`px_per_mm` 必须来自标尺/CAD/已知尺寸，并在 `calibration.source` 写清来源。**不要**
用检测出的颗粒半径反推 ppm 再声称是计量结果。

### 2. 自动生成边界 mask，先人工确认

```bash
vibrotrack mask \
  --raw frames \
  --out masks/case01 \
  --config apparatus.yaml \
  --frames 12
```

它会从整段录像中抽若干帧，自动寻找容器边界，写出三个文件：

```text
masks/case01/interior_mask.png   白=检测区域，黑=不检测
masks/case01/mask_overlay.png    真图 + 半透明绿色 mask；人工看这张
masks/case01/mask.json           方法、中心/半径、参数、哈希、status=proposed
```

先看 `mask_overlay.png`：绿色区域是否完整覆盖容器内部、是否把边界外区域也包进来。
确认后再把 `interior_mask.png` 传给 `extract --mask`。自动检测不是最终裁决，
`mask.json` 里的 `status` 保持 `proposed`，直到人工确认。圆形容器默认走 Hough，
六角/矩形可以改用 `--shape polygon`，非凸容器用 `--shape irregular`。
旧 mask 仍然可以用，自动生成不是强制的。
详见 [`docs/MASK.md`](docs/MASK.md)。

### 3. 提取一个 case

正式运行前可用同一配置预检前五帧。指定 `--nframes` 可调整帧数。

```bash
vibrotrack preview --raw frames --out preview-case01 \
  --config apparatus.yaml --mask masks/case01/interior_mask.png
```

预检目录须为空或尚未创建。它输出带边界、圆心和方向的 PNG，以及逐帧源文件名、
检出数和方向有效性统计 `preview_summary.json`。预检在链接和轨迹级壁盘清洗之前结束。

```bash
vibrotrack extract \
  --raw frames \
  --out batch \
  --config apparatus.yaml \
  --case-id case01 \
  --mask masks/case01/interior_mask.png
```

v2 默认用最近 5 帧检测结果作 prior，仍采用并行 `warmup` 模式：每个 shard 从空历史重跑前 5 帧，不能保证与连续检测等价。旧版无重叠设定可用 `--prior-frames 1 --shard-overlap 0`。

显式指定 `--prior-mode carry`（或 YAML `run.prior_mode: carry`）才会把实际检测历史按帧序传入下一 shard，空检测帧也占一帧，不重复预热。在该模式中，启用 prior 的单段录像只能顺序检测；仍有 TIFF 读入预取，但 `--workers` 不会增加该段的检测并行度。为避免旧缓存混入，carry 使用独立缓存目录，每次从首帧重算，不跨次续跑缓存。v1 或 YAML `run.prior: false` 不使用检测历史，仍可并行。实际模式写入 `run_config.json` / `dataset.json`。

并行检测中断后可用同一条命令续跑。缓存按有序 TIFF 清单（路径、大小和修改时间）、
mask 及壁盘文件内容、检测参数、分片和实现版本区分。已完整写出的分片可复用，
链接会按帧序重放分片。升级后首次运行会重建缺少身份标记的旧缓存。
检测、壁面抽样和来源记录共用启动时的 TIFF 清单，运行中新增的 TIFF 会在下次提取时纳入。
提取会锁定同一 case。若进程在替换正式产物时退出，
下次提取会在读取 YAML 和预检原始 TIFF 前恢复上一套已发布的文件。

自动化可以在 `extract` 上加 `--jsonl`。stdout 每行是一个
`extract-event/v1` 的 JSON 对象，依次报告 `start`、各阶段的 `progress`，
最后给出 `result` 或 `error`。普通日志和诊断写到 stderr。

5 帧 prior 会把同一个粒子重复喂进径向拟合（检测阶段约 5 倍种子）。`detector.params.prior_dedupe`
（默认 0 = 不去重）可以去掉模板峰若干像素内已覆盖的 prior 种子：300 真实帧配对实测 6 px 时
检测 0.365 → 0.171 s/帧，代价是位置中位偏移 0.009 px、约 2% 帧计数 ±1。是否启用由项目决定，
复核方式见 `tools/benchmark_prior_dedupe.py`，该脚本适用于 `wall_band=0` 的提取结果。

产物在 `batch/sequences/case01/`：

```text
chunk_00000_17999.npz   逐检测数组 + 帧索引 + 轨迹 id
dets_*/                 按输入与检测配置区分的内部检测缓存
run_config.json         这次运行的完整配置 + git commit
full_summary.json       帧数、检出中位数、有效率、链接率
dataset.json            自描述元数据（fps、px/mm、mask 哈希、文件哈希）
```

### 4. 几何产品

```bash
vibrotrack geometry \
  --case-dir batch/sequences/case01 \
  --config apparatus.yaml \
  --n-particles 485
```

`--n-particles` 是**名义装载量**，不是检出中位数；它只用于 `phi`。中心默认从 mask
质心或颗粒位置中位数出发，再由外缘包络拟合修正。`envelope_resid_rms_px > 30` 时
`geometry_warning` 会提示拟合不可靠。

### 5. 批次门禁

```bash
vibrotrack index  --batch-dir batch
vibrotrack accept --batch-dir batch
vibrotrack verify --batch-dir batch
```

`accept` 检查字段完整性、帧连续性、`center_valid`/`angle_valid` 比率、轨迹帧序、
帧数覆盖、npz 哈希，以及 `geometry.json` 是否存在及其哈希是否与 `index.json` 一致；
`verify` 重新计算所有产品哈希。只有 `verify` 通过的数据才建议进入定量分析。

`index` 拒绝对没有 `geometry.json` 的 case 建索引（先去跑 `vibrotrack geometry`）；
只做探索、暂不要几何时加 `--allow-missing-geometry`，但这样的批次 `accept`/`verify` 不会通过。

### 6. 冻结归档

```bash
vibrotrack archive --batch-dir batch --archive-root archive --level technical
vibrotrack verify --batch-dir archive/batch --receipt readback-batch.json
```

复制到 `archive/<batch>/` 并写 `FROZEN.json`。`dets_*` 检测缓存和 `progress.json` 默认不复制；归档只保留可复现的最终产品。之后只读；要改就新建批次。
复制期间会锁定纳入归档的 case。若同一 case 正在提取，请等提取结束后重试归档。
归档发布前会核对暂存副本里的 case、产物哈希、索引和验收记录。若索引或验收已经过期，请重新运行 `index` 和 `accept`。轨迹验收版用 `--level tracking`，原图真值版用 `--level truth`，两者都需要批次内的审批清单。冻结包通过只读 `verify` 回读。完整流程见[数据工作流](docs/DATA_WORKFLOW.md#归档等级与回读)。

### 7. 检测叠加图

```bash
vibrotrack plot \
  --raw frames \
  --case-dir batch/sequences/case01 \
  --config apparatus.yaml \
  --frames 0,50,99 \
  --out overlays
```

绿色圆圈是拟合外轮廓，黄点是圆心，橙色短线是颗粒朝向。`theta_rad` 是
`atan2(-dy, dx)` 的 y-up 数学角；画图端点必须用
`(cx + r*cos(theta), cy - r*sin(theta))`。`plot` 已固定使用这个约定，
细节见 [`docs/OVERLAY.md`](docs/OVERLAY.md)。

### 8. 自动补检（refine，默认步骤）

链接好的轨迹中间缺帧，说明那里本该有一颗颗粒却没被检出——接触遮挡让模板峰消失，
或者一帧位移超过 detector 的 `max_shift`。**提取之后默认先跑 refine**，人工 review
只处理 refine 拒绝的缺口。`refine` 用轨迹本身给出的预测位置当种子，
在 91×91 的局部窗口里重跑同一套固定半径射线拟合；只有拟合收敛、射线数 ≥14、
边缘 rmse ≤1.2 px 且离预测不超过 12 px 时才写入。

```bash
vibrotrack refine \
  --case-dir relinked/case01 \
  --raw frames \
  --out refined/case01 \
  --max-gap 10 \
  --workers 8
```

`--workers N` 并行拟合互不依赖的缺口：每个进程只解码一次该帧并返回拟合字段，
不传整幅图像。G0 的 468 次尝试从 100.6 s 降到 44.2 s，`refine.json` 的 attempts
和 chunk 的每个数组都与串行结果完全相同。

检测补点是增量式的：已有检测值保留，新行带 `recovered=1`。身份链接目前使用全量
参考链接器：旧的局部拼接虽在 G0 上一致，却在竞争匹配/EMA 速度的反例中不等价，
不能作为通用安全优化。`--full-relink` 保留兼容；审计记录写明实际 `link_mode`。
输出携带 `masks/`、`apparatus.yaml`、`README.md`，后续在新批次运行归档门禁。
拟合不通过的位置保持空缺，交给人工复核——不会插值造点。在 G0 的 66 个缺口上
66/66 全部找回，与人工点的中位偏差 1.04 px（最大 3.03 px），输出 4,644,516 行、
516 条轨迹、零 gap 行，与人工 curation 的结果逐项一致。详见
[`docs/REVIEW.md`](docs/REVIEW.md)。

### 9. 人工 review / curation（兜底）

只处理 `refine` 拒绝的缺口，或需要人工抽查的帧；原始 chunk 不改。

```bash
vibrotrack review \
  --raw frames \
  --case-dir batch/sequences/case01 \
  --config apparatus.yaml \
  --out review/case01

# 浏览器打开 tools/review_editor.html，选 review 目录即可同时载入 queue 和帧图
# 每帧的 hints 以青色虚线圆标出缺颗的大致位置，放好点后自动隐去
# 导出 review_actions.json 后：
vibrotrack curate \
  --case-dir batch/sequences/case01 \
  --actions review/case01/review_actions.json \
  --out curated/case01 \
  --raw frames --config apparatus.yaml
```

人工补检的颗粒写入独立的 curated 数据，`manual_edit=1`；如果 curate 提供
`--raw`/`--config`，会用暗色 marker 的局部质心估计朝向，估计失败则保持
`angle_valid=False`，不伪造角度。并保留 `review.json` 审计记录。

curate 只整理检测行，不自动重链。轨迹分析前在 curated 数据上运行：

```bash
vibrotrack relink \
  --case-dir curated/case01 \
  --out relinked/case01
```

`relink` 不读原始帧、不调用 detector，只重算 `segment_id`、
`previous_detection`、`link_valid`、`gap_frames`、`step_px`、`dtheta_rad`
等轨迹字段；位置、半径、朝向和 `manual_edit` 不变。输出写
`relinked/case01/sequences/case01/relink.json`。默认从 `run_config.json`
读取 linker 和 gap，也可用 `--linker`/`--link-gap` 覆盖。详见
[`docs/REVIEW.md`](docs/REVIEW.md)。

### 10. 单图速查（不进归档）

在 Windows 终端运行 `vibrotrack count`，浏览器会打开只监听 `127.0.0.1` 的本地页面。
选 **14 mm 单分散**或 **12 + 14 mm 双分散**，拖入一张 TIFF / PNG / JPG。右侧显示
当前结果的模式和总数，双分散会分别标出大小颗粒。自动数只供校对：点击「加颗粒」后
左键补点、右键删除、`Ctrl+Z` 撤销；补点可选粒径，拿不准的可以留作未分组。
导出 PNG 包含当前标注和计数，保留原图像素尺寸；显示仍使用 ≤1200 px 的副本。
页面只检测选中的图片，不读取同目录其他文件。完成后在启动终端按 `Ctrl+C` 退出。

命令行也能直接处理一张图，双分散模式会自动启用 12 mm 模板：

```bash
vibrotrack count --image frame.tiff --mode bi12-14 --out bench/frame --open
```

生成 `count.html`（离线校对）、`overlay.png`（自动计数预览）、`frame.png`
（8-bit 归一化帧）和 `detections.csv`（自动检出的坐标和半径）。默认不用先验；确需
使用连续帧时才在命令行显式加 `--before` / `--after`。可用 `--config` 覆盖相机标定、
用 `--mask` 排除冻结螺钉。预设面向当前振台的成像尺度，16-bit 图像使用现有 Basler
亮度窗口；更换相机或镜头请传相应配置。预设不自动识别任意尺寸的混合颗粒，遮挡仍可能漏检。
正式统计仍走批处理与验收流程。

## 输出格式

### `chunk_*.npz`

每个数组的第一维是“检测行”，`frame_offsets` 把行分成帧：

| 字段 | 含义 |
|---|---|
| `xy_px` | `(N,2)` 圆心像素坐标，x 向右、y 向下 |
| `radius_px` | 每颗粒拟合半径 |
| `theta_rad` | 标记方向，`atan2(-dy, dx)`，即 y 向上的数学角；无效为 NaN。画图时用 `y = cy - r*sin(theta)`，见 [`docs/OVERLAY.md`](docs/OVERLAY.md) |
| `center_valid` / `angle_valid` | 该行是否可用于定量分析 |
| `confidence` | 模板匹配分数 |
| `edge_rmse_px` | 径向边缘拟合残差 |
| `marker_offset_px` / `marker_area_px` | 标记偏移与面积 |
| `neighbor_distance_px` / `boundary_distance_px` | 最近邻/边界距离 |
| `quality_bits` | 位标志（角度无效、近邻过近、贴壁） |
| `segment_id` | 轨迹 id；`-1` 表示未链接 |
| `previous_detection` | 上一帧对应检测的全局行号；`-1` 表示无 |
| `link_valid` | 是否为直接链接（gap=1） |
| `step_px` / `dtheta_rad` | 帧间位移/转角 |
| `manual_edit` | 仅 curated 数据：`1` = 人工补检，`0` = 自动检测；人工行可用 `--raw --config` 估计朝向 |
| `frame_ids` | 本 chunk 覆盖的帧号 |
| `frame_offsets` | 长度 `n_frames+1` 的行分割 |

### `geometry.json`

`center_px`、`wall_radius_px`、`envelope_radius_px`、`equal_access_radius_px`、
`px_per_mm`、`fps`、`particle_radius_px`、`n_particles`、`phi`、`centre_quality`。
分析端不得硬编码中心或半径，必须读这个文件。

### `dataset.json` / `index.json` / `acceptance.json`

`dataset.json` 是单个 case 的身份证；`index.json` 汇总一个批次并记录每个文件的
sha256；`acceptance.json` 是门禁报告。字段见 [`docs/SCHEMA.md`](docs/SCHEMA.md)。

### `mask.json`

`vibrotrack mask` 的提议元数据：`status=proposed`（手动为 `manual`）、方法、中心/半径、采样帧、
mask/overlay 的 sha256。字段见 [`docs/MASK.md`](docs/MASK.md)。

## 配置参考

| 键 | 默认 | 说明 |
|---|---|---|
| `fps` | 10 | 实际采集帧率 |
| `px_per_mm` | 1 | 空间标定；必须写来源 |
| `particle.diameter_mm` | 1 | 颗粒直径 |
| `particle.nominal_n` | null | 本次装载数，只用于 `phi`。**每次实验都会变**，优先用 `geometry --n-particles` 传，不要写死在装置配置里 |
| `scale_levels` | `[128,28224]` | 16-bit 到 8-bit 的显示范围；其他相机要改 |
| `boundary.mask` | null | 边界 mask；null = 全帧 |
| `boundary.model` | auto | `auto`/`geometry`/`empirical`/`off` |
| `boundary.band` | 1 | 是否搜索 mask 外 40 px 的贴壁颗粒 |
| `boundary.dilate_px` | 40 | 贴壁搜索带宽度 |
| `detector.name` | v2 | v1 冻结归档行为，v2 固定半径圆心拟合 |
| `detector.params` | {} | 透传给 v2：`thresh`、`min_rays`、`min_sep`、`prior_dedupe` 等 |
| `linker.name` | v2 | v2 支持预测、匈牙利分配、补链 |
| `linker.max_gap` | 5 | 最多补几帧 |
| `run.workers` | 8 | `warmup` 或无 prior 时的并行进程数；`carry` 为单进程 |
| `run.shard` | 500 | 每个检测分片的帧数 |
| `run.prior_frames` | 5 | 用最近几帧的检测位置作为 detector prior；1 = 仅上一帧 |
| `run.prior_mode` | `warmup` | `warmup` 保留旧并行模式；显式设置 `carry` 接续真实前序检测 |
| `run.shard_overlap` | 5 | 仅 `warmup` 模式使用：每个 shard 之前从空历史重跑的帧数 |

## 边界 mask 怎么做

完整说明（不规则边界、网页手画、points JSON）见 [`docs/MANUAL_MASK.md`](docs/MANUAL_MASK.md)。

优先让工具生成提议，再人工看 overlay 确认：

```bash
vibrotrack mask --raw frames --out masks/case01 --config apparatus.yaml
# 看 masks/case01/mask_overlay.png
vibrotrack extract ... --mask masks/case01/interior_mask.png
```

- 白（>0）= 检测区域，黑 = 不检测。
- 圆形容器：默认 `--shape auto` 走 Hough 圆；`--margin-px 2` 表示从检测到的边界向**内**收 2 px；负值才向外扩。
- 六角/矩形：`--shape polygon`，用前景外轮廓的凸包；非凸容器用 `--shape irregular`。
- 手动画：先 `vibrotrack frame ... --out preview.png` 导出一帧，再打开 `tools/mask_editor.html`，沿内侧点边界，导出 mask 或 points JSON。
- **冻结颗粒 + 圆环**：工具用时间维 std 找外圈静态区；overlay 里绿色 mask 停在冻结环内侧，橙色圈标出外圈。
  这种数据提取时建议加 `--wall-band 0 --wall-model off`，不要把冻结环当可动颗粒搜进来。
- `mask.json` 的 `status` 自动提议为 `proposed`、手动画为 `manual`；overlay 里绿色区域盖住活动区、没有大片漏检，才算确认。
- 自动提议失败或光照很不均匀时，仍可手工画 mask：圆形容器画内部圆盘，半径取亮环内缘再减 5–10 px；矩形 ROI 可以把壁面画黑。
- mask 尺寸必须与帧一致；不一致会直接报错，不会静默裁剪。

## 性能

9001 帧 2400×2400、每帧约 516 个粒子、8 workers、shard 500、SSD/USB 盘：
检测约 **367 s**（24.5 帧/s），链接约 61 s 且与检测重叠。检测是 CPU 密集，链接是单线程；
HDD 上不要开 12 workers，会互相抢 I/O。

`refine` 在全量 G0 上补 66 个缺口约 49 s；开启 `prior_dedupe` 后缺口变多（约 385 个），
补回时间相应增加，但最终行数、轨迹数和每帧计数不变。

## 已知限制（v0.10.2）

- 面向**稠密**数据（每帧数百颗粒、10 fps）。100 fps 稀疏片段请用单独的 legacy 提取器，
  不在本包内。
- 模板匹配对局部被邻居遮住的颗粒会掉峰；`refine --recover` 用 Hough 种子 + 局部拟合 +
  暗标记校验补回（2026-11-12 双分散 306 帧：+726 行，三帧召回 99.9–100%，零误增）。
  需要 `dataset.json` 里有 interior mask，否则不启用。
- 检测器假设“亮圆盘 + 暗标记”；其他外观需要新增 detector profile。
- `boundary.model=auto` 只在 mask 同目录存在 `wall_disks.npy` 时走几何壁分支；
  没有就退回经验方差分支。
- `mask` 的自动提议假设容器大致居中、内部比外部亮；严重不均匀照明、容器贴边或
  非凸边界仍应人工画 mask。Hough 也可能把密集颗粒的某一圈误认成容器，所以 overlay
  确认是流程的一部分，不是可选项。
- 冻结环检测基于“活动区 temporal std 高、冻结区 std 低”。如果冻结环也在缓慢蠕动，
  或活动区本身几乎不动，std 对比会变弱；这时看 `ring_detected`，必要时手工画 mask。
- `irregular` 拟合的是**前景外轮廓**，适合非圆容器；它不能自动识别“圆环 + 离散冻结
  颗粒”的内侧包络。后者用 CAD 配准或网页编辑器手画。
- `polygon` 仍是凸包，非凸边界请用 `irregular`。
- 没有 GUI；批处理请用 CLI 或 Python API。

## 开发与测试

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

测试全部用合成帧，不依赖实验室数据。CI 在 Ubuntu/Windows、Python 3.10/3.12 上跑；
本地也验证过 NumPy 1.26 与 2.x。真实数据回归请在你的项目仓里用固定 case 做，
不要把原始 TIFF 提交到本仓库。

## 许可与引用

MIT。见 [`LICENSE`](LICENSE) 与 [`CITATION.cff`](CITATION.cff)。

---

**维护原则**：这个仓库只放“提取 + 归档”工具。物理观测量（`|c|/R`、平台判据等）
在私有契约包里；具体课题的配置、结论和原始数据在项目仓/数据根，不在本仓库。
