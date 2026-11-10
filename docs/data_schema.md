# 数据接口

原始输入是作者发布结构的 Feather，每个候选视频一行。字段名先 strip，修正 category_level_two 前导空格。要求 request_timestamp 为13位毫秒、源文件按本地日期命名。完整日期、用户选择规则和连续性必须由下载记录保证；仅凭文件内行不能证明无缺失。

## 预处理输出

- manifest.json：配置、候选文件SHA256、曝光来源大小、日期、分割计数及限制。
- labels_all.parquet：全部请求、观测收益、目标、截断/排除标记。
- features_all.parquet：全部请求的决策输入与关联元信息，不含当前反馈和未来目标。
- train/validation/test_labels.parquet：满足使用条件的标签。
- train/validation/test_features.parquet：同键特征。
- labels_preview.csv、sessions.csv：审计文件，不能把其中未来诊断信息整表喂给模型。

按 request_id 一对一连接特征与选定 target_* 字段。session_id、split、usable_for_model只用于分组筛选；历史request_ids和绝对时间戳用于审计和派生相对时间。step 是由此前请求得到的会话进度，可作为输入。

目标：target_future_effective、target_total_effective及watch_seconds版本为gamma=1；追加 _gamma_0p95、_gamma_0p99为衰减版。后缀由配置生成。target_total 是当前收益加折扣未来，不能按不折扣恒等式误用。

候选前缀 stage_candidate_*，当前代理列表前缀 proxy_rerank_top10_*，历史前缀 hist_exposed_* / hist_effective_* / hist_interaction_*。视频ID字段以 video_ids 结尾，其他内容字段包括 author_id、duration_raw、category_level_one、category_level_two、upload_type。

历史的每个数组位置逐项对齐，包括watch_seconds、各行为二值字段、age_seconds、request_timestamp_ms、time_group_indices。组内无时间顺序，视频数可大于max_time_groups；批处理使用padding及mask。PAD=0，OOV=1，训练词表中的有效ID从2开始，即使源数据视频ID本身为0也不会混淆padding。

主模型每条输入包含：共享内容编码、候选Self-Attention及Attention Pooling、当前列表固定槽位拼接、三类历史分别Sum Pooling、用户类别嵌入、训练集标准化的统计特征。融合MLP后输出有序阈值logits；候选mean和历史mean/GRU保留作比较。默认不嵌入user_id/device_id，防止小样本优先记忆用户；配置可开启作消融。

序数分档仅由训练标签拟合并保存到运行目录的ordinal_spec.json。批处理在原标签float64精度下先计算ordinal_class，再生成阈值二值标签，避免浮点下采样造成边界类别变化。模型输出的期望档位不是原始收益单位；档内均值解码仅为原单位近似。
