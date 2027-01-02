![Itemese · 物语 | Recommendations so good, even a devil may cry.](assets/cover.png)

# Itemese · 物语

**让商品拥有自己的语言。**

Itemese 用 Qwen 预测用户下一次可能交互的商品。每件商品都有一个由三个 token 组成的语义 ID（Semantic ID，SID）。模型根据交互历史逐段生成 SID，商品目录限定每一步的合法选择。

[独立测试结果](#独立测试结果) · [快速体验](#快速体验) · [系统架构](#系统架构) · [验证集实验](#验证集实验) · [复现指南](#复现指南)

## 独立测试结果

在 Industrial and Scientific 的 4,533 条测试样本上，Itemese 的四项商品级指标均高于两种基线。**NDCG@5 相比 SASRec 提升 34.8%，相比 TIGER 提升 22.7%。**

| 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| SASRec | 0.08648 | 0.06966 | 0.11008 | 0.07729 |
| TIGER | 0.10302 | 0.07650 | 0.13545 | 0.08688 |
| **Itemese（ACC）** | **0.11869** | **0.09390** | **0.14295** | **0.10168** |

模型和奖励方案在验证集上选定。各模型报告一次训练结果，参数规模、预训练条件和训练预算不同。[查看选型依据、排名分布与指标复算方法 →](docs/results.md)

## 快速体验

用 Python 3.9+ 查询商品目录，看看给定前两段 SID 后，第三段可以生成哪些 token。示例只需标准库，无需 GPU 或模型权重。

```bash
git clone https://github.com/IJustWannaFindMyPeace/itemese.git
cd itemese
python examples/catalog.py 1 16
```

```text
<c_126> <c_202> <c_245>
```

这三个 token 都能补全前缀 `<a_1><b_16>`。目录按编号列出合法选项，个性化排序还需要模型打分。[更多目录查询](examples/README.md) · [用示例候选计算 HR 和 NDCG](evaluation/README.md)

## 系统架构

![商品文本经残差量化形成 SID 目录。模型学习用户行为，在目录约束下生成候选并映射回商品。](assets/architecture.svg)

1. **[商品编码](docs/semantic-id.md)**　Qwen3-Embedding-4B 将标题与描述编码为向量，RQ-VAE 将向量量化为三段 SID。相似商品可以共享前缀。若编码重复，保留前两段，用 Sinkhorn 重新分配第三段。
2. **[推荐训练](docs/recommendation.md)**　Qwen2.5-1.5B-Instruct 通过监督微调（SFT）学习下一商品预测，并建立商品文本与 SID 的联系。[GRPO](docs/grpo.md) 继续训练语义对齐任务，同时根据生成候选的奖励调整推荐策略。
3. **[候选生成与评测](evaluation/README.md)**　束搜索沿合法前缀生成候选 SID。按得分从高到低将 SID 展开为商品，同一 SID 内按商品编号升序排列，再取前 K 件。

## 验证集实验

使用 [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) 的 Industrial and Scientific 类目。每条评论记作一次交互，按目标评论日期划分样本。[数据清洗与切分规则 →](docs/dataset.md)

| 用户 | 商品 | 交互记录 | 训练样本 | 验证样本 | 测试样本 |
|---:|---:|---:|---:|---:|---:|
| 7,694 | 3,686 | 53,018 | 36,259 | 4,532 | 4,533 |

以下实验使用同一批验证样本，各项提升相对于本行的对照方案计算。

| 实验 | 对照与结果 |
|---|---|
| [商品量化](docs/quantization.md#商品级推荐效果) | 三种编码方案中，RQ-VAE 的 HR@5 最高（11.54%），RQ-K-means 的 HR@10 最高（14.37%）。 |
| [SFT 语义对齐](docs/recommendation.md#语义对齐的验证结果) | 在下一商品预测基础上加入三项对齐任务，HR@5 从 6.02% 提高到 11.54%，相对提升 **91.6%**。 |
| [强化学习](docs/grpo.md#grpo-的验证结果) | 以混合 SFT 为起点，使用 Ranking 奖励训练两轮 GRPO，NDCG@5 相对提升 **10.2%**。 |
| [两阶段对齐](docs/grpo.md#两阶段语义对齐消融) | 固定 Ranking 奖励，SFT 和 GRPO 均加入对齐任务时，四项指标最高。 |
| [奖励设计](docs/grpo.md#奖励函数消融) | 两阶段均对齐时，将 Ranking 换为只奖励命中的 ACC，HR@10 相对提升 **4.1%**。 |

## 复现指南

仓库提供 RQ-VAE 商品编码、混合 SFT、单卡 GRPO、候选生成与评测代码，以及两种基线的训练入口。模型权重和逐条预测未公开。GRPO 公开实现的验证范围见[训练说明](training/grpo/README.md#验证范围)。

**消融实验范围**　现有命令支持切换 ACC 与 Ranking 奖励。[量化对比](docs/quantization.md)中的 RQ-K-means 和 Constrained RQ-K-means 暂无公开训练入口。SFT 和 GRPO 默认均启用语义对齐，暂不支持通过命令行分别关闭。

| 任务 | 入口 |
|---|---|
| 从评论和商品元数据构建行为序列 | [预处理命令](preprocessing/README.md) |
| 生成商品向量、训练码本并导出 SID | [环境与运行步骤](encoding/README.md) |
| 注册 SID token 并扩展 Qwen 词表 | [词表扩展](modeling/README.md) |
| 运行四项任务的混合监督微调 | [单卡训练、验证与模型导出](training/sft/README.md) |
| 从同一个 SFT 检查点比较 ACC 与 Ranking | [GRPO 训练与奖励选择](training/grpo/README.md) |
| 从本地模型生成候选并计算 HR 与 NDCG | [约束束搜索与商品级评测](inference/README.md) |
| 训练和验证 SASRec、TIGER | [依赖、模型选择与验证结果](baselines/README.md) |
| 使用汇总计数复算结果 | [验证集奖励对照](docs/grpo.md#复算奖励对比) · [独立测试集](docs/results.md#评测与复算) |

## 许可与来源

Itemese 的自有代码采用 [Apache License 2.0](LICENSE)。第三方代码、数据集和预训练模型受各自的许可或使用条款约束。

第三方代码与提示模板的来源、改动及许可见 [SFT](training/sft/README.md)、[GRPO](training/grpo/README.md)、[推理](inference/README.md)和[基线](baselines/README.md)文档。
