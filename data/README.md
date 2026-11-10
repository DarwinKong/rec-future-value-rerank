# 本地数据

数据不提交Git。已复制并逐文件核对SHA256：

- raw/cohort_all_stage/：2024-02-05、02-06两个连续日期的固定用户子集完整候选日志，共284,502行、619次请求、22名活跃用户。
- raw/realshow/：2024-01-13至02-18的37份完整曝光日志，可用于历史行为及独立核对。仅有曝光日志的日期不能用于推断完整请求会话。
- imported/future_value_v1/：此前构建的未来价值标签，含gamma=1、0.95、0.99版本。
- imported/sequence_v1/：此前构建的三类历史序列与内容特征。
- provenance/：下载记录、候选子集收据、曝光审计和本次迁入校验清单。
- processed/recflow_v1/：待运行本项目预处理后生成，当前尚未生成。

原始数据约2.03GB（十进制），不再复制额外的realshow.tar.gz压缩副本。原工作目录中的数据保持原样。

注意：imported仅是原版本快照，其字段和清单格式与当前项目处理接口存在差异。训练前应使用configs/data.yaml或configs/local_data.yaml生成processed/recflow_v1，不能直接把训练data_dir改为imported。未来数据来源可在配置中改为其他目录。

完整源日期和固定用户子集的假设来自下载记录，不能只凭文件名证明。构建脚本将校验连续日期、请求键和独立曝光反馈。
