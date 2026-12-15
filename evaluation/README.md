# 单目标推荐评测

给定已排序的 SID 候选列表，分别计算编码级和商品级的命中数、HR 和 NDCG。脚本只负责计分，不加载模型。以下命令从仓库根目录运行，使用 Python 3.9+ 标准库。

## 一个 SID 对应两件商品时

```bash
python evaluation/ranking.py --demo
```

示例使用合成数据。前四个 SID 各对应一件商品，第五个同时对应商品 10 和 20。按整数编号升序展开后，商品 10 排第五，目标商品 20 排第六。

| 评测层面 | 目标排名 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| SID | 5 | 1 | 0.3869 | 1 | 0.3869 |
| 商品 | 6 | 0 | 0 | 1 | 0.3562 |

编号顺序只用于打破同一 SID 内的并列。模型没有给共享编码的商品分别打分。先展开再截断，前面任意一个共享编码都能改变后续商品的名次。

## 计算方法

每条样本有一个目标，排名从 1 开始。对一个评测层面，设样本总数为 $N$，第 $i$ 条的目标排名为 $r_i$，前 $K$ 名命中的样本集合为 $S_K$。未命中的样本贡献零分，仍计入分母。

$$
\mathrm{HR}@K = \frac{|S_K|}{N}
$$

$$
\mathrm{NDCG}@K = \frac{1}{N}\sum_{i\in S_K}\frac{1}{\log_2(r_i+1)}
$$

单目标且相关性为二值时，理想排名的得分为 1。举例来说，目标分别排第 1、3、12 名时，HR@10 为 2/3，NDCG@10 为 (1 + 0.5 + 0) / 3 = 0.5。

## 评测自己的预测

```bash
python evaluation/ranking.py --index index.json --targets valid.csv --predictions predictions.json --width 50
```

- index.json 将商品编号字符串映射到三个 SID 符号组成的数组，例如 `{"20":["<a_0>","<b_0>","<c_10>"]}`。请提供完整的商品映射，汇总目录无法用于商品级评测。
- valid.csv 至少包含 item_id 和 item_sid 两列，可由[预处理脚本](../preprocessing/README.md)传入索引后生成。
- predictions.json 是与 CSV 逐行对应的数组。每个对象的 output 是目标 SID 字符串，predict 是按模型排名从高到低排列的 SID 字符串数组。目标仅用于计分。
- 每行默认要求 50 个互不重复的合法 SID。可用 --width 指定其他候选数，至少为 10。计分位置固定为 5 和 10。

脚本检查行数、目标 SID、商品映射和候选合法性。相同目标 SID 的样本若被调换，仅凭目标无法发现，请在生成预测时保留原始行序。

## 验证实现

```bash
python -m unittest discover -s evaluation
```
