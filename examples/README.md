# 探索商品目录

从仓库根目录运行。公开的 [Industrial 目录](../catalog/industrial.csv) 每行保存一个三段编码和映射到该编码的商品数，不含用户数据。以下查询只读取目录，无需下载模型。

| 命令 | 返回 |
| --- | --- |
| `python examples/catalog.py` | 3,686 件商品、3,678 种 SID、8 种共享 SID |
| `python examples/catalog.py 1 16` | `<c_126> <c_202> <c_245>` |
| `python examples/catalog.py 83 81 0` | `Matching items: 2` |

第二条查询给出前缀 `<a_1><b_16>` 的合法续写，按码编号升序展示。目录限定候选范围，个性化排序还需要推荐模型的预测分数。

第三条查询说明一个 SID 可以对应两件商品。运行 `python evaluation/ranking.py --demo`，观察同一条合成样本在 [SID 级和商品级评测](../evaluation/README.md)中的名次差异。
