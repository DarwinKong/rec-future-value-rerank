# BC、DT-F 与 PPO 列表重排实验

2026-11-16：代码和合成端到端验证已完成。真实RecFlow预处理和正式训练尚未执行。当前完整测试48项通过；这些是实现检查，不是推荐收益实验。

## 实验边界

第一版固定每次请求的10个代理视频，只生成不同排列。使用同一共享模型：内容/历史编码 → 请求层因果Transformer → GRU指针解码器。当前有序列表只作为监督动作，不放进策略状态。候选按原始video_id规范排序；指针索引不依赖视频是否OOV。生成时逐位置屏蔽已选视频。

- BC：模仿日志排列，不输入回报条件。
- DT-F：在相同网络中输入当前指定的F条件，以日志实际F标签训练动作预测；过去请求只输入过去状态和列表，不输入事后未来回报。它是未来回报条件轨迹模型，区别于标准含当前收益G的Decision Transformer。
- PPO-F：从同一BC checkpoint开始，采样完整列表，再用冻结未来价值模型评分。完整列表是一次动作，联合logprob为各位置logprob之和。每张列表只给一次F奖励；不把会话每页的F再次累计，不使用用户会话模拟器。

DT和PPO都要求匹配的BC初始化；可用不同`--seed`重复实验，但每个seed应先训练对应BC。BC/DT使用日志监督，PPO额外查询评分器；报告这项信息与计算预算差异。

## 文件职责

`src/rec_future_value/policy/`：

- `data.py`：无标签加载、会话前缀、规范候选/动作映射、状态与metadata分离。
- `models.py`：共享SlatePolicy，含当前回报嵌入、因果Transformer、指针列表生成、value head。
- `supervised.py`：BC/DT-F训练、仅训练拟合的回报归一化、验证NLL早停。
- `scorer.py`：可信旧价值checkpoint加载、原始列表属性同步排列、序数档均值解码、冻结评分。
- `ppo.py`：整列表单步PPO、查询预算、KL提前停止、验证评分器选优。
- `evaluate.py` / `metrics.py`：无真实回报条件生成、代理收益、合法性、会话/用户汇总。
- `io.py` / `cli.py`：checkpoint与指纹、准备/训练/独立评估入口。

旧`rfv-train`和`rfv-evaluate`仍只负责价值预测，不改变旧checkpoint格式。

## 运行顺序

以下命令在仓库根目录执行。安装后的命令位于`.venv/bin/`；本次已创建该环境并安装项目`train,dev`依赖。macOS arm64/Python 3.12本次验证版本见`docs/requirements-verified.txt`，并不保证其他平台能直接使用同一组轮子。

```bash
source .venv/bin/activate
pytest -q

# 真正执行数据处理与价值训练时再运行下面两步；本次没有运行。
rfv-prepare --config configs/local_data.yaml
rfv-train --config configs/train.yaml --model dnn
```

记录上一步输出的真实价值模型run目录。复制`configs/policy.yaml`为`configs/local_policy.yaml`（已被Git忽略），将`scorer_run`改为该目录的绝对路径或相对配置目录路径。没有评分器时BC/DT仍能训练，PPO会明确报缺失；此时DT默认使用训练候选分位点中最高目标，不会读测试标签。

```bash
rfv-policy-prepare --config configs/local_policy.yaml
rfv-policy-train --config configs/local_policy.yaml --method bc --seed 42
# 用上一步实际输出目录替换 BC_RUN。
rfv-policy-train --config configs/local_policy.yaml --method dt --init-run BC_RUN --seed 42
rfv-policy-train --config configs/local_policy.yaml --method ppo --init-run BC_RUN --seed 42
# 用真实目录替换 POLICY_RUN 和 VALUE_RUN。
rfv-policy-evaluate --run-dir POLICY_RUN --scorer-run VALUE_RUN --split test
```

每次训练创建新run。`prepare`只审计并保存训练/验证请求与上下文索引，不读取测试；训练从原prepared分区重建相同的确定性适配，manifest记录源文件指纹。准备输出目录非空则拒绝覆盖。

PPO默认50轮、每轮32条、最多1600次训练评分查询；验证评分调用另报。DT默认训练标签分位点0.5/0.75/0.9，在验证生成上选择目标（若有评分器）。策略默认dropout=0，保证rollout与重算概率一致。模型选择、归一化、词表和目标均不使用测试。

## 评估与产物

每个run保存`run.json`、`policy.pt`、`tokenizer.json`、`return_spec.json`、学习曲线、验证指标和生成列表。测试另存`test_metrics.json`及`test_slates.parquet`；已有结果会拒绝覆盖，需要用新的`--output-dir`保存其他解码/评估器结果。

评估强制显式提供评分器路径（如果训练配置指定过评分器），可选择未参与训练的独立评分器。评分器目标与数据源必须匹配，指纹和解码信息写入结果。默认每请求一次贪心生成；`--mode sample`为固定seed的一次采样，不是额外多候选搜索。

测试生成只读取features，不需要`test_labels.parquet`。结果表含原视频ID序列、生成序列、冻结评分器下原序分数/新序分数/差值、请求/用户/会话信息；不把原日志F当新列表的真值。指标包括列表合法率、位置变化、请求/会话/用户等权代理分数、最大会话占比、会话等权差值的配对bootstrap区间、奖励上界附近占比。生成耗时是host wall time，不能替代设备同步后的部署延迟基准。

这些结果评价的是日志上下文下的固定内容重排，不是新策略闭环会话。评分器分数上涨不等于实际会话收益上涨。当前小样本由单会话主导，需扩样并增加独立评价。代理顺序与真实展示顺序的区别仍沿用原研究协议。

## 实现验证记录

完整pytest包括原价值模型测试及15项策略测试：

- 当前动作和标签隔离，同会话严格过去上下文，空上下文不受batch padding影响，原序候选与OOV映射。
- 穷举3项候选的排列概率归一化；采样与重算logprob一致；teacher forcing不读取未来动作；回报条件有梯度；候选重排后概率对应。
- 原序评分与现有价值模型一致；无标签评分；全部内容属性同步移动；评分器参数冻结。
- PPO ratio=1、优势更新方向与clip；完整列表只记一次评分查询。
- 合成数据上的prepare→BC→DT/PPO→保存加载→test CLI。训练过程设守卫禁止读取测试文件，测试删除真实标签仍能完成生成。

测试用随机权重小评分器和合成数据验证接口，不构成真实RecFlow模型训练或效果结论。
