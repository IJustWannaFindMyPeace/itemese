![Itemese · 物语 | Recommendations so good, even a devil may cry.](assets/cover.png)

# Itemese · 物语

**让商品拥有自己的语言。**

Itemese 根据用户的交互历史，逐段生成下一件商品的语义 ID（Semantic ID，SID）。相似商品可以共享编码前缀，商品目录限定每一步可选的 token。模型为这些路径打分，生成推荐列表。

在 Industrial 的 4,533 条独立测试样本上，Itemese 的商品级 **NDCG@5 为 0.09390**，相比 SASRec 和 TIGER 分别提升 **34.8% 和 22.7%**。[查看最终选型、测试结果与复算方法 →](docs/results.md)

[快速体验](#快速体验) · [系统架构](#系统架构) · [商品编码](docs/semantic-id.md) · [复现指南](encoding/README.md) · [评测](evaluation/README.md)

## 快速体验

用 Python 3.9+ 探索 Industrial 商品目录，无需模型权重、GPU 或第三方依赖。

```bash
git clone https://github.com/IJustWannaFindMyPeace/itemese.git
cd itemese
python examples/catalog.py
```

```text
Items: 3686
Unique SIDs: 3678
Shared SIDs: 8
```

[查询合法的下一段编码，查看商品如何共享 SID →](examples/README.md)

## 系统架构

![商品文本经残差量化形成 SID 目录。模型学习用户行为，在目录约束下生成候选并映射回商品。](assets/architecture.svg)

- **商品表示**　Qwen3-Embedding-4B 将标题与描述编码为向量。RQ-VAE 生成三段 SID，Sinkhorn 为重码商品重新分配第三段。
- **推荐学习**　Qwen2.5-1.5B-Instruct 通过多任务监督微调学习下一商品预测与商品语义对齐，再通过 GRPO 优化推荐策略。
- **推荐生成**　束搜索沿目录中的合法前缀生成候选 SID。候选映射回商品后，按商品排名截取前 K 件。

[从交互历史到推荐列表](docs/recommendation.md) · [比较三种量化方法](docs/quantization.md) · [GRPO 训练与奖励设计](docs/grpo.md)

仓库提供数据处理、商品向量化、码本训练、SID 导出、推荐模型词表扩展和离线计分代码。[基线实验](baselines/README.md)提供 SASRec 与 TIGER 的训练和验证入口。Itemese 的微调、强化学习和推荐生成脚本尚未公开。

## 数据与评测

使用 [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) 的 Industrial and Scientific 类目。每条评论记作一次交互，按评论日期构建下一商品预测任务。

| 用户 | 商品 | 交互记录 | 预测样本 |
|---:|---:|---:|---:|
| 7,694 | 3,686 | 53,018 | 45,324 |

主要指标为商品级 HR@5、HR@10、NDCG@5 和 NDCG@10。同时计算 SID 级指标，用于检查编码碰撞对排名的影响。

### 验证集实验

**语义对齐**　在 Industrial 的 4,532 条验证样本上，固定 RQ-VAE 商品编码，加入三项语义对齐任务后，SFT 模型的商品级 HR@5 从 **6.02% 提高到 11.54%**，相对提升 **91.6%**。[查看四项指标与对照条件 →](docs/recommendation.md#语义对齐的验证结果)

**强化学习**　在同一验证集上，从混合 SFT 模型出发，采用 Ranking 奖励进行两轮 GRPO 训练后，商品级 **NDCG@5 相对提升 10.2%**，前五命中从 523 条增至 563 条。[查看推荐指标与排名变化 →](docs/grpo.md#grpo-的验证结果)

**消融实验**　两阶段均启用语义对齐时，将 Ranking 换为 ACC，前十命中从 636 条增至 662 条，**HR@10 相对提升 4.1%**。[查看两阶段对齐与奖励消融 →](docs/grpo.md#两阶段语义对齐消融)

**基线比较**　在相同的验证样本上，Itemese（Ranking）的商品级 NDCG@5 为 **0.10104**，相对 SASRec 和 TIGER 分别提升 **23.2%** 和 **15.3%**。[查看完整结果与复现步骤 →](baselines/README.md)

**商品量化**　在三种混合监督微调方案中， RQ-VAE 方案取得最高的 HR@5（11.54%），RQ-K-means 方案取得最高的 HR@10（14.37%）。容量约束让码本使用更均衡，但这组模型的四项推荐指标均低于普通 RQ-K-means。[查看验证结果与评测条件 →](docs/quantization.md#商品级推荐效果)

[数据处理与切分](docs/dataset.md) · [预处理](preprocessing/README.md) · [词表扩展](modeling/README.md) · [评测公式与输入格式](evaluation/README.md)
