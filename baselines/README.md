# Industrial 推荐基线

同一批 4,532 条验证样本，按商品计算 HR 和 NDCG。每条历史最多保留最近 10 件商品，候选允许包含历史商品。模型选择使用验证集，以下数值不代表独立测试集表现。

| 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| SASRec | 0.10040 | 0.08205 | 0.11981 | 0.08817 |
| TIGER | 0.11165 | 0.08761 | 0.13217 | 0.09425 |
| **Itemese（Ranking）** | **0.12423** | **0.10104** | **0.14034** | **0.10631** |
| 相对 SASRec 提升 | +23.7% | +23.2% | +17.1% | +20.6% |
| 相对 TIGER 提升 | +11.3% | +15.3% | +6.2% | +12.8% |

提升按未舍入的指标计算。三行模型结果各取一次训练，TIGER 展示种子 42 的结果，另跑的 43 和 44 未纳入本表。各模型按各自的规则选点，模型规模、预训练和训练预算不同，不能据此单独估计架构或模型规模的贡献。

## 对比条件

- [SASRec](https://arxiv.org/abs/1808.09781) 用商品编号建模交互序列，对全部 3,686 件商品打分。训练时以真实下一件商品为正例，从其余商品中均匀抽一个负例，用二元交叉熵训练。SID 仅用于核验输入文件。
- [TIGER](https://arxiv.org/abs/2305.05065) 采用本项目的 T5 实现，与 Itemese 共用逐件商品的 SID。模型随机初始化，预测三段 SID 和 EOS。每段先对全词表计算对数概率，再屏蔽非法前缀，保留 50 条路径。计入 EOS 得分后按 SID 排序，同一 SID 内按商品编号升序展开，取前 10 件。
- [Itemese（Ranking）](../docs/grpo.md) 在混合监督微调后使用 Ranking 奖励训练两轮。此处引用该实验的验证结果。下方脚本只训练和验证两组基线。

| 配置 | SASRec | TIGER |
|---|---|---|
| 随机种子 | 1 | 42 |
| 网络 | 32 维，单头自注意力 | 编码器和解码器各 4 层，128 维，4 头 |
| Dropout | 0.3 | 0.1 |
| 批大小 | 1,024 | 256 |
| Adam 学习率 | 0.01 | 0.001 |
| 权重衰减 | 0.000001 | 0.000001 |
| 验证频率 | 每轮 | 第 1 轮及每个 5 的倍数轮次 |
| 选点指标 | 商品级 NDCG@20 | 商品级 NDCG@10 |
| 入选轮次 | 106 | 65 |

SASRec 搜索 3 个学习率（0.01、0.001、0.0001）和 5 个权重衰减值（从 0.01 到 0.000001，每档除以 10），每组最多 500 轮，超过 20 轮未改善时停止。表中为入选配置。TIGER 最多 100 轮，梯度整体 L2 范数上限为 1，连续 5 次验证未改善时停止。

## 复现

在仓库根目录运行。按[商品编码指南](../encoding/README.md)生成 `data/sid/index.json`，再用该索引[重新生成带 SID 的样本](../preprocessing/README.md)，得到 `data/with-sid/train.csv` 和 `valid.csv`。公开的汇总目录不能代替逐件索引。脚本不读取测试集。

使用 CUDA 版 PyTorch 和 [编码环境](../encoding/requirements.txt) 中的 NumPy、Transformers。记录结果时使用 PyTorch 2.14.1+cu130 和 Transformers 4.57.1。重新训练码本可能改变 SID，硬件、依赖和随机性也会影响结果。

脚本会打印 SID 映射的 SHA256。复核表中结果时，在训练或回放命令末尾加上 `--check-index`，映射不一致时会在加载样本前停止。使用自行训练的码本时可省略该选项。

- 原实验映射 SHA256 为 `b83bbfe3b426011bcb534c9a6e427f338ed9ec35554179030864ef8c36f20c6d`。计算前按键排序并去除 JSON 格式空白，换行和缩进不影响结果。
- 原始 `index.json` 文件的 SHA256 为 `6f84c12158c8cd02b75264d06e93612be6652b0a4729cf20c4b3731a6006f62d`，仅用于逐字节比对。

```bash
python baselines/run.py tiger
```

SASRec 复用 [MiniOneRec 的模型定义](https://github.com/AkaliKong/MiniOneRec/tree/ac2bddbb1584a1dd34571c06eb563c2c620b62e2)。只加载固定版本的两个源文件，脚本会先核对文件内容。数据、训练搜索和评测由本仓库提供。

```bash
git clone --no-checkout https://github.com/AkaliKong/MiniOneRec.git vendor/MiniOneRec
git -C vendor/MiniOneRec -c core.autocrlf=false checkout ac2bddbb1584a1dd34571c06eb563c2c620b62e2 -- sasrec.py SASRecModules_ori.py
python baselines/run.py sasrec
```

训练分别写入 `runs/tiger-seed42/` 和 `runs/mini-sasrec/`，包含验证日志、最佳检查点和指标。已有实验目录不会被覆盖，另一次训练可用 `--out` 指定新目录。每次训练完成后自动重载检查点，逐条核对商品排名和指标。也可用原数据与本地可信检查点单独复核。

```bash
python baselines/run.py tiger --verify runs/tiger-seed42/best.pt
python baselines/run.py sasrec --verify runs/mini-sasrec/best.pt
```
