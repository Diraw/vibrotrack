# VibroTrack 数据提取、人工复核和算法验收

## 默认入口

用户说「提取数据」时，沿用已确认的原片、工况、掩膜、参考颗粒数和算法配置。程序连续完成**原片登记 → 提取和初连 → `refine` → 技术检查**，再生成一套复核清单和原图证据，打开仓库审核页，停在第一次人工复核。试验判据、换版本、删启动帧和新算法验收需要单独决定。

1. 登记录像 ID、原片索引和哈希、帧范围、工况、装样（名义／确认数量分开）、比例尺、边界／冻结边界盘、RGB 参考。记录提取器提交、生效参数、掩膜、分片及缓存模式。源片和衍生产物默认留本机。
2. 保留初提结果，用已认可的参数运行 `refine`，产出单独候选和 `refine.json`。记录是否使用首段回补或限定帧的原图盘缘搜索。对候选跑几何、`index / accept / verify`、连续性和位移检查。结合三角候选、边缘、独立检测分歧、活性锚点和时序疑点形成**一份**复核清单。即使数量相同也要把已知疑点加入清单。
3. 交付清单、网页和该批次复核目录。收到操作者导出的动作后进入[修订与复核循环](#修订与复核循环)，每轮都核验实际应用结果和当前候选。
4. 最后一轮重查通过并处置归档范围内的未决项后，由操作者一次确认最终候选哈希、整段帧范围和归档等级。归档后逐文件回读，并将归档路径、验收范围和回读结果登记到批次清单。

### 提取与补检命令

```bash
vibrotrack extract --raw <原片目录> --config apparatus.yaml --case-id <组名> --out <初提批次>
vibrotrack refine --raw <原片目录> --case-dir <初提批次>/sequences/<组名> --out <补检批次>
vibrotrack geometry --case-dir <补检批次>/sequences/<组名> --config apparatus.yaml
vibrotrack index --batch-dir <补检批次>
vibrotrack accept --batch-dir <补检批次>
vibrotrack verify --batch-dir <补检批次>
```

沿用对应组的原图、掩膜、帧序和参数。多组可以写入同一个新批次，每组单独留存输入和输出哈希。审核按已确认颗粒数设置 `--expected-n`，并检查两边的真实前驱和后继。发现假圆或漏检时，用独立副本应用原动作集，再重连和复查；有需要时仅在相关窗口做补检。

## 按任务自动选择组件

| 问题 | 用什么 | 如何记录 |
| --- | --- | --- |
| 三角假圆、冻结边界盘、其他误检、漏检 | 统一 `vibrotrack review` + [交互审核编辑器](../tools/review_editor.html)；局部加／删 | 保留原片、帧号、坐标、类别、证据和动作 JSON；三角用 `audit` 找候选，漏检可用 `refine` 提建议 |
| 尺寸、方向、活性 RGB 锚定 | 同一复核目录和事件 ID；编辑器定位同一帧，原 RGB 参考与灰度帧并核；差异较多才用标准 PDF | 记正确类别、方向或 RGB→灰度观察及轨迹 ID，分别确认「是哪颗」和「后面怎么连」。在同一编辑器记录裁决与依据，回写清单；这些标签不自动改坐标或轨迹，由项目对应应用器处理，不用删加伪装 |
| 断链、疑似串 ID | 同一编辑器连续浏览前、中、后原帧，加入等计数的疑点；结合前驱、后继与位移 | 记两侧 ID、候选对应、帧范围和裁决。不能判定就保留，不自动拼轨；V2 无可用 `link_margin_px` 时不能以其缺失当作无歧义 |
| 整条掩膜或容器边界 | [原掩膜编辑器](../tools/mask_editor.html) | 审核掩膜后重提受影响范围，不逐帧重复删除 |
| A/B 密集差异或只读图册 | [固定的 PDF 图册生成器](REVIEW_ATLAS.md) | 沿用全图＋放大、稳定编号；映射回同一事件清单。PDF 是证据，不等于归档批准 |

## 共用清单和检查入口

复制 [复核清单模板](templates/review-record.json)，填批次与候选，每件事编号一次（建议 `录像-帧-序号`）。`frames` 用零基原片编号；`evidence` 指向本地证据，处置写 `decision` 并注明原图覆盖，不覆盖历史裁决。连续性报告列的帧号可填进同一清单，再用 `--review-record` 加入标准编辑器，和计数异常共用一次交付。`--max-frames` 只限制计数项，不裁掉明确登记的事件。没有事件表示没有登记，不是全部正确。批次含多段时，审批按段保存，并在总清单集中索引；多项审核范围不足以冒充整段通过。

```text
python -m vibrotrack.review_workflow continuity --case-dir <case> --expected-n <确认颗数> --expected-frames <原片帧数> --out <continuity.json>
python -m vibrotrack.review_workflow motion --case-dir <case> --expected-n <确认颗数> --expected-frames <原片帧数> --max-step-px <确认的单步上限> --out <motion.json>
vibrotrack review --raw <原片> --case-dir <case> --config <apparatus.yaml> --expected-n <确认颗数> --review-record <review-record.json> --out <待审核目录>
python -m vibrotrack.review_workflow truth --case-dir <最终候选> --expected-n <确认颗数> --expected-frames <原片帧数> --review-record <最终审核清单>
```

在编辑器里按事件编号选择裁决并写原图依据。标准 `review_actions.json` 同时保存坐标增删与各类事件裁决。用 `python -m vibrotrack.review_workflow merge-decisions --review-record <原清单> --case-dir <审核时的候选> --actions <动作日志> --out <新清单>` 回收；保留原清单。裁决不等于最终版本审批，也不自动改活性或轨迹。

常规交付只发本地工作目录和待判 ID；需要 PDF 才调用现有图册渲染器。交付文件用短哈希后缀并在聊天给出完整本地路径。正式审批保留原始确认凭据、审核范围及最终候选 SHA-256，缺任何一项都不算过门槛。`truth` 只核对条件，不代替人工、不会冻结或发布。

## 归档等级与回读

| 等级 | 归档依据 | 用途 |
| --- | --- | --- |
| `technical` | 已通过批次技术验收。冻结前重新检查索引、组别和文件哈希 | 技术备份、复盘或待审候选 |
| `tracking` | 操作者确认整段盘心与轨迹。各帧达到该组确认颗数，相邻帧一对一连续，重算位移通过操作者认可的上限，清单未决项已处置 | 在已验收范围内做轨迹分析。另行记录 RGB 活性标记等分类的核验状态 |
| `truth` | 操作者确认整段逐帧原图检测与身份，当前候选通过连续性检查，清单未决项已处置 | 作为独立算法验收的真值来源。留出和训练范围另行锁定 |

`tracking` 和 `truth` 都使用批次内的[归档复核清单](templates/archive-review.json)。逐组填写确认颗数、原片帧数和最终[复核记录](templates/review-record.json)的相对路径。清单须覆盖批次中的每组，并登记批次内 `source_inventory.json` 的路径和 SHA-256。原片清单逐组包含 `case`、`raw` 和 `frames`，与 `dataset.json` 的原片及帧数核对。原 TIFF 保留在采集目录。

在复核记录的 `approval` 写下操作者、全段零基帧范围、最终分块的哈希和 `confirmed: true`。`approval_ref` 指向批次内保存的原始确认凭据，路径相对于这份复核记录，并用 `approval_ref_sha256` 绑定文件。轨迹版用 `full_duration_particle_centres_and_temporal_tracks`，并把操作者确认的每帧像素位移上限写入 `approval.max_step_px`。按工况和证据确定上限，代码从坐标和实际前驱重算每一步并与 `step_px` 核对。原图真值版用 `full_frame_detection_and_identity`，若记录中声明位移上限，归档时同样检查。任何候选修改都需要重新生成证据并确认新哈希。

```bash
vibrotrack archive --batch-dir batch --archive-root archive --level technical
vibrotrack archive --batch-dir batch --archive-root archive --level tracking --review-manifest batch/archive-review.json
vibrotrack archive --batch-dir batch --archive-root archive --level truth --review-manifest batch/archive-review.json
vibrotrack verify --batch-dir archive/batch --receipt readback-batch.json
```

前三条按用途选择一条，并给不同版本使用不同批次名。省略等级的旧用法等同 `technical`。`archive` 在归档盘暂存并复验副本，通过后发布 `FROZEN.json`，有审批的归档另含 `archive_acceptance.json`。`verify` 对冻结包只读，逐项回读文件清单、字节数和 SHA-256。回读收据存放在冻结目录外。`--force` 仅替换已有 `technical` 快照，保留旧副本，仍需通过技术检查。

## 新算法验收

先锁定**已人工复核并正式归档的真值**、评估范围、基线和候选实际版本、匹配容差及通过标准，再跑 A/B。开发样本和已知坏例是回归集，不能充当独立留出。两个版本使用同源、同帧范围、同等标定及隔离输出；每次只变计划中的变量。B 对 A 的分歧用于定位，不当成对真值的错误计数。两臂分别和归档真值对照，检测计新增／修复的误检、漏检、分类与活性 ID，轨迹计断链与串 ID，单帧结果不得声称通过轨迹验收。另报速度、硬件、资源耗用和未审范围，不报从样本分歧外推的整体准确率。

使用 [算法验收记录模板](templates/algorithm-acceptance.json) 固定证据哈希，复用上表组件裁决分歧。记录须按录像核验；无目标改善、有新增错误、未裁决或不是独立留出时不能用此默认门槛放行。运行 `python -m vibrotrack.review_workflow acceptance <记录.json>` 检验记录与默认门槛；它不代替指标计算或工况专用验收，详见 [算法线清单](ALGORITHM_LINES.md)。即使一段通过也不自动合入生产。


## 事件复核、动作留档和最终确认

1. **提取后先自动处理。** 保存原片、初提结果和原始运行配置。缺检或断链先在副本做原图支持的 refine、重连和复查；无法确认的才进入复核队列。回填录像的启动点取颗粒开始持续移动，保留原始帧号。
2. **本地打开统一复核页。** 选择包含 queue、原帧与绑定信息的 review 目录。左边按事件 ID 合并；同一项的疑点帧和前后参照都挂在这一个事件下。查看完证据只裁决一次。
3. **分开记录眼见与修改。** 单帧绿圈只证明盘心观察，不证明 ID 连对。轨迹项看程序的实际前驱、当前观测及原图；ID 相同或位置接近都不替代前驱证据。没有可定位证据就留待核，不用改成「原图仍不确定」。尺寸、朝向和活性身份记录证据与对应字段；不用删除再添加来冒充改标签。

### 修订与复核循环

**回收裁决 → 在副本应用并重查 → 交回仍需裁决的窗口 → 回收下一轮裁决。**

1. 保留每轮原始动作日志和复核记录。核对组别、事件 ID、帧号和受审候选分块哈希，记录各动作是否应用成功。
2. 有改动的组另建候选，应用圆心增删或明确获批的轨迹修订。需要补检时对受影响窗口运行 `refine`，重连后回看改动和邻帧，并对对应整段重新核对计数、连轨和位移。标注「确认需修正」的事件要有修订和复查结果。跳过、冲突及部分应用均要说明处置。
3. 合并相邻疑点，只把仍待判断的窗口和必要的前后参照放入原复核入口。已有裁决按原覆盖范围保留。候选变更时，复查新增或受影响的证据；再收到动作就回到第一步。

### 循环退出标准

| 条件 | 通过标准 |
| --- | --- |
| 修订落地 | 操作者确认的动作应用到正确组别和候选，改动与前后参照已复查，清单中的失败、跳过和冲突已有明确处置 |
| 技术门禁 | 最终候选重新执行 `index / accept / verify`，组别、帧范围、帧序、字段、几何与文件哈希均通过 |
| 数量和逐帧连轨 | 整段每帧达到该组确认的颗粒数。各帧 ID 唯一，除首末边界外每颗均有相邻的一对一前驱和后继。计数、断链、跳帧、重复回指和 ID 不一致均无告警 |
| 位移 | 轨迹验收版从最终坐标和实际前驱重算每一步，与 `step_px` 一致，并通过操作者批准的 `max_step_px`，单位为像素每帧。位移未决项回到原图复核 |
| 人工裁决和最终版本 | 归档范围内的事件均已处置，操作者确认最终哈希、整段帧范围和归档等级。逐帧原图真值另需整段原图的检测与身份确认 |

以上条件满足后才退出循环，进入相应等级的正式归档。归档保留原片清单、运行配置、父子版本、动作日志、复查报告和最终批准凭据，冻结后做独立回读。新算法验收从已冻结的原图真值另开记录。

### 导出轨迹证据

对事件提供零基帧号、可选 focus_frames，以及来自当前候选的 trajectory_seed_by_frame（按帧列出 xy_px 和 segment_id；现有补检记录的 recovered_candidates_by_frame 也可用）。提取器用实际 previous_detection / link_valid 查前驱和后继，输出给本地编辑器。缺少唯一匹配种子、行索引冲突或版本不同不得用近邻猜接；旧复核包没有结构化证据时仍可读，但轨迹项要用同候选及同原复核记录重导出，再加载原动作。初提线索不是重连后的证据。不得把复核包图片写入 Git 或上传。
