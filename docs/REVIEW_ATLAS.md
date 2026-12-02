# VibroTrack 单帧差异核验图册

适用于同一帧上比较两套检测器，或比较同一检测器的两个版本。检测和出图分开：模板不重跑检测，不推断真值，不上传 TIFF。

## 交付样式

- 聊天发送总览 PNG 和原生 PDF 附件。总览每张最多 10 帧；PDF 每帧单页，左全图定位、右局部等倍率放大；超过 9 处续页，编号不断开。
- 全图橙色：仅 A 检出；青色：仅 B 检出；粉色：盘心已配对、大小分歧。局部橙实线为 A，青虚线为 B。
- 在同一份图册中，编号永不因补标而变化。修订保留原稿，避免用生成后的排序重新编号。
- 不发原始 TIFF 或临时 file:// 路径；只发衍生核验件。坐标索引和未填标签表默认保存在本地。

## 复用

依赖 Python、numpy、opencv-python、matplotlib（从仓库根目录运行）。输入为当前 A/B report.json：列表每项包含 frame, mixed, r11, matched, mixed_only, r11_only, size_disagree, events。历史字段 mixed 指 A，r11 指 B。events 按 Mixed only / R11 only / Size differs 分组，含 type, x, y, r_mixed, r11_xy, r_r11；缺一侧用 null。PNG/JPEG/TIFF 文件名以帧号结尾，如 capture_5431.tiff。匹配距离和显示范围应与原试验一致；本程序只渲染输入，不重新配对。

    python tools/render_review_atlas.py --manifest report.json --frames ./frames --out ./review_v1 --a Mixed --b R11 --match-px 6

--out 必须是新目录，以保护原交付的编号。输出 review.pdf、overview_01.png 等、review_index.json（含输入 SHA-256、续页索引）、review_labels.csv（空白人审列）。16-bit 图像可指定 --levels LOW HIGH。

## 回收标注

用户可直接在聊天回复：0115：1 对，2、3、4 边界；0133：6 是小。也可填 CSV 的 review 一列。有疑问的标签保持待核，不自动补猜。按帧号+编号映射回坐标，再用两套预测区分：边界/假圆为多报，独有真盘为另一法漏检，大小标注只评粒径。报告分歧人审覆盖率和各类计数；不把未核位置、双方一致处或共同漏检当作已验证，也不把分歧计数当整帧准确率。
