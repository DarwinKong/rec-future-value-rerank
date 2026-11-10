# 会话内未来价值与列表重排

基于RecFlow请求日志，构建会话内未来价值标签，结合用户历史行为和当前列表预测后续累计有效观看。当前实现数据处理、统计基线和可选PyTorch模型，尚未实现PPO或反事实策略评估。

**当前状态：项目代码已创建，尚未安装依赖、执行预处理、运行测试或训练。** 此前工作目录中的原始数据已复制到 data/raw/，已有标签和特征保存在 data/imported/，来源与SHA256校验记录保存在 data/provenance/。

## 目录

```text
configs/                    数据与训练参数
src/rec_future_value/
  data/                     输入校验、会话、标签、历史特征、批处理
  models/                   基线、内容编码、MLP/GRU未来价值模型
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

依赖版本范围是初始声明，尚未经本项目环境解析验证；首次验证后应保存锁定的环境版本。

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
rfv-train --config configs/train.yaml --model mlp
rfv-train --config configs/train.yaml --model gru
```

- baseline：均值与Ridge回归，按验证集MAE选优。
- mlp：历史视频池化、当前列表固定槽位编码及用户/内容特征融合。
- gru：历史同时间组先池化，再按组间顺序GRU；其他结构与mlp一致。

默认预测 target_future_effective_gamma_0p99，神经模型采用Huber损失、非负输出及验证集早停。词表和标准化只用训练集。run.json保存参数、目标、数据清单指纹和输入文件指纹。模型与中间结果不提交Git，不会自动上传、提交或推送。

## 独立评估

训练完成会打印本次run目录。使用实际路径替换下面的 RUN_DIRECTORY：

```bash
rfv-evaluate --run-dir RUN_DIRECTORY --split test
```

保存test_metrics.json和test_predictions.csv。指标包括请求级MAE/RMSE、会话和用户等权指标，以及最大会话占比。评估不重新训练或拟合词表，不用于证明新排序策略收益。只加载自己生成且可信的模型文件。

## 测试

```bash
pytest
```

未安装PyTorch时跳过神经编码测试，其余标签与时间边界测试仍可运行。本轮只写入代码，以上命令均尚未执行。

详细口径见 docs/research_protocol.md 和 docs/data_schema.md。当前小样本仅用于流程开发，后续先扩大数据，再进行模型消融和策略研究。

本机已提供未纳入Git的 configs/local_data.yaml，指向仓库内 data/raw/ 的数据。后续首次验证可使用：

```bash
rfv-prepare --config configs/local_data.yaml
```

原始数据已经复制入仓库的数据目录，但保持Git忽略。data/imported/保留此前标签和特征的原始版本，字段及清单格式与本项目的新预处理输出不完全相同，不能直接当作data/processed/recflow_v1使用；后续运行预处理后再使用训练入口。
