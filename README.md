![Itemese · 物语 | Recommendations so good, even a devil may cry.](assets/cover.png)

# Itemese · 物语

**让商品拥有自己的语言。**

Itemese 根据用户的交互历史，逐段生成下一件商品的语义 ID（Semantic ID，SID）。相似商品可以共享编码前缀，商品目录限定每一步可选的 token。模型为这些路径打分，生成推荐列表。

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

当前仓库提供数据处理、商品向量化、码本训练、SID 导出、推荐模型词表扩展和离线计分代码。推荐模型的微调、强化学习和推荐生成脚本尚未公开。

## 数据与评测

使用 [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) 的 Industrial and Scientific 类目。每条评论记作一次交互，按评论日期构建下一商品预测任务。

| 用户 | 商品 | 交互记录 | 预测样本 |
|---:|---:|---:|---:|
| 7,694 | 3,686 | 53,018 | 45,324 |

主要指标为商品级 HR@5、HR@10、NDCG@5 和 NDCG@10。同时计算 SID 级指标，用于检查编码碰撞对排名的影响。

[数据处理与切分](docs/dataset.md) · [预处理](preprocessing/README.md) · [词表扩展](modeling/README.md) · [评测公式与输入格式](evaluation/README.md)
