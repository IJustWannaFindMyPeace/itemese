![Itemese · 物语 | Recommendations so good, even a devil may cry.](assets/cover.png)

# Itemese · 物语

**每件商品都是一个词，每段序列都讲述一个故事。**

Itemese 将下一件商品的推荐任务转化为序列生成。语言模型读取按时间排列的交互历史，逐段生成商品的语义 ID（Semantic ID，SID）。商品目录限定每一步的可选符号，模型负责给候选路径打分。

[系统架构](#系统架构) · [数据集](#数据集) · [快速开始](#快速开始) · [评测口径](#评测口径)

## 系统架构

![商品文本经编码和量化形成 SID 目录。模型从历史序列学习，在目录约束下生成候选并映射回商品。](assets/architecture.svg)

- **商品表示**　Qwen3-Embedding-4B 编码商品标题和描述，残差量化自编码器（RQ-VAE）将向量压缩为三段离散编码。
- **推荐学习**　混合监督微调结合下一商品预测、标题与 SID 双向转换、下一商品标题生成。强化学习阶段使用 GRPO，根据命中情况和候选排名调整生成策略。
- **约束解码**　束搜索保留多条候选路径。每生成一段，模型只能沿目录中已有的前缀继续，直到得到完整 SID。

## 数据集

使用 [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) 的 Industrial and Scientific 类目，根据用户的评论历史预测下一件商品。

| 用户 | 商品 | 交互记录 | 预测样本 |
|---:|---:|---:|---:|
| 7,694 | 3,686 | 53,018 | 45,324 |

[数据处理与切分](docs/dataset.md) · [复现预处理](preprocessing/README.md)

## 快速开始

仓库提供 [Industrial 语义目录](catalog/industrial.csv) 和[查询工具](examples/catalog.py)。使用 Python 3.9+ 即可查看合法路径和编码碰撞，无需 GPU、模型权重或第三方依赖。公开目录仅包含三级编码和对应商品数量。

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

**查询下一段。** 已生成 `<a_1><b_16>` 时，第三段有哪些合法选择？

```bash
python examples/catalog.py 1 16
```

```text
<c_126> <c_202> <c_245>
```

输出按编号排序。实际推荐时，候选的顺序由模型结合用户历史计算。

**查询完整编码。** 运行 `python examples/catalog.py 83 81 0` 会返回 `Matching items: 2`，即两件商品共享同一个 SID。

## 评测口径

Itemese 分别在两个层面计算 HR 和 NDCG，截断位置为 5 和 10。

| 层面 | 排名方式 |
| --- | --- |
| SID | 在生成的编码序列中查找目标 SID 的名次 |
| 商品 | 按 SID 排名展开商品，同一编码内按商品 ID 数值升序排列，再查找目标商品的名次 |

共享编码会让两种排名出现差异。即使目标 SID 排在第一位，对应的具体商品也可能排在第二位。

[评测公式与输入格式](evaluation/README.md) · [评测代码](evaluation/ranking.py)

用一条合成样本查看共享编码如何影响前五名的命中结果。

```bash
python evaluation/ranking.py --demo
```
