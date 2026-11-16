# 会话内未来价值与列表重排

基于RecFlow请求日志，构建会话内未来价值标签，结合用户历史行为和当前列表预测后续累计有效观看。已实现数据处理、统计基线、Attention-DNN序数模型，以及共享列表生成器上的BC、DT-F和冻结价值评分器驱动的单请求PPO。尚无真实策略收益或反事实评估结论。

**当前状态（2026-11-16）：已创建.venv、安装依赖，完整48项测试通过，含合成BC/DT/PPO训练与保存加载。真实RecFlow预处理和正式训练尚未执行。** 此前工作目录中的原始数据已复制到 data/raw/，已有标签和特征保存在 data/imported/，来源与SHA256校验记录保存在 data/provenance/。

## 目录

```text
configs/                    数据与训练参数
src/rec_future_value/
  data/                     输入校验、会话、标签、历史特征、批处理
  models/                   基线、内容编码、MLP/GRU未来价值模型
  policy/                   共享列表生成、BC/DT-F/PPO、冻结评分和独立策略诊断
  train.py                  仅训练和验证，不读取测试集
  evaluate.py               冻结模型的独立评估
scripts/                    命令行包装入口
tests/                      标签、历史时间边界、指标及编码语义测试
docs/                       研究协议与数据接口
data/                       原始与处理数据（Git忽略）
runs/                       每次运行的模型、配置和指标（Git忽略）
```

## 安装

Python 3.11及以上。在仓库根目录：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
# 需要神经网络时再安装：
python -m pip install -e '.[train,dev]'
```

本机已解析并验证依赖，版本记录见docs/requirements-verified.txt；该记录适用于本次macOS arm64/Python 3.12环境，其他平台需重新验证。

## 配置和预处理

完整候选子集放入 data/raw/cohort_all_stage/，历史曝光放入 data/raw/realshow/。也可以复制 configs/data.yaml 为 configs/local_data.yaml，改为此前已下载文件的绝对路径，避免重复拷贝。

配置中的相对路径始终相对于YAML文件所在目录，而不是运行命令的目录。默认在configs/下用 ../data/ 指向仓库数据目录。

```bash
rfv-prepare --config configs/data.yaml
# 等价：python scripts/prepare_data.py --config configs/data.yaml
```

预处理校验请求/视频唯一性、连续源日期、请求属性、列表代理位置，以及候选反馈与独立曝光日志的一致性。已有非空输出目录将拒绝覆盖；调整参数时请更换output_dir，保留数据版本。

主目标：

```text
F_gamma[t] = r[t+1] + gamma*r[t+2] + gamma^2*r[t+3] + ...
G_gamma[t] = r[t] + gamma*F_gamma[t]
r[t] = 当前请求实际曝光视频的有效观看数
```

默认会话间隔30分钟，gamma=1/0.95/0.99；历史反馈延迟假设30分钟，每类保留最近20个请求时间组。闭合末请求F=0，未确认会话尾部的标签为空。

## 模型训练

```bash
rfv-train --config configs/train.yaml --model baseline
# 以下需要PyTorch：
rfv-train --config configs/train.yaml --model dnn
# mean池化及GRU比较模型也保留 --model mlp / --model gru
```

- dnn（默认主模型）：三类历史分别Sum Pooling，候选Self-Attention加Attention Pooling，当前列表按位置拼接，Concat后MLP(128,64)，输出有序阈值logits。
- baseline：均值与Ridge回归，仅作比较；按验证集MAE选优。
- mlp / gru：候选均值加历史均值/分组GRU比较架构，也使用序数头。

默认目标target_future_effective_gamma_0p99。训练集自动拟合“零值独立+正值分位数”档位，重复值导致小档时减少档数并重算；配置最多5个正值档、每档至少20条。当前导入训练快照对应4个总档位，计数118/31/30/31。边界不写死、验证和测试不参与拟合。

神经模型使用BCEWithLogitsLoss和验证集threshold BCE早停，概率保持有序。词表、标准化和档内均值只用训练集。run.json保存参数、目标和数据指纹；ordinal_spec.json保存训练档位及代表值。模型与中间结果不提交Git，不会自动上传、提交或推送。

详细结构见docs/model_architecture.md。神经模型代码已接入，但尚未运行模型训练。

## 独立评估

训练完成会打印本次run目录。使用实际路径替换下面的 RUN_DIRECTORY：

```bash
rfv-evaluate --run-dir RUN_DIRECTORY --split test
```

保存test_metrics.json和test_predictions.csv。神经模型指标包括阈值BCE、档位MAE/准确率及按训练档均值解码后的请求级MAE/RMSE、会话和用户等权指标，以及最大会话占比。CSV同时输出各档概率、中位档及期望档位分数。档均值解码存在尾部外推限制。评估不重新训练或拟合词表，不用于证明新排序策略收益。只加载自己生成且可信的模型文件。

## 测试

```bash
pytest
```

未安装PyTorch时跳过神经编码测试，其余标签与时间边界测试仍可运行。本次完整pytest 48项通过，包含合成数据上的神经前向/反向和策略训练链路；真实数据训练尚未执行，测试通过不代表推荐效果已验证。

## DT与PPO对照实验

第一轮固定同一批10项代理视频进行纯重排。DT-F以当前指定未来回报为条件学习日志列表；PPO采样完整列表后，由冻结序数价值模型解码给出一次奖励。两者共用列表生成器，由同一BC checkpoint初始化。训练只读train/validation，测试生成不需要真实未来回报。

配置为configs/policy.yaml；新增命令为rfv-policy-prepare、rfv-policy-train、rfv-policy-evaluate。完整使用步骤、数据边界和验证记录见[策略实验说明](docs/policy_experiments.md)。先训练并验证原未来价值模型，再配置scorer_run进行策略对照；评分器下的分数上涨不能直接视为真实收益提升。

详细口径见 docs/research_protocol.md 和 docs/data_schema.md。当前小样本仅用于流程开发，后续先扩大数据，再进行模型消融和策略研究。

本机已提供未纳入Git的 configs/local_data.yaml，指向仓库内 data/raw/ 的数据。后续首次验证可使用：

```bash
rfv-prepare --config configs/local_data.yaml
```

原始数据已经复制入仓库的数据目录，但保持Git忽略。data/imported/保留此前标签和特征的原始版本，字段及清单格式与本项目的新预处理输出不完全相同，不能直接当作data/processed/recflow_v1使用；后续运行预处理后再使用训练入口。
