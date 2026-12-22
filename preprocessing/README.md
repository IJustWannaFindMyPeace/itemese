# Industrial 数据处理

从仓库根目录运行。只需 Python 3.9 或更高版本，无需安装依赖。

下载 [5-core 评论](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Industrial_and_Scientific_5.json.gz) 和 [商品元数据](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Industrial_and_Scientific.json.gz)，按原文件名放入 data/raw/。无需解压。

```bash
python preprocessing/prepare.py --reviews data/raw/Industrial_and_Scientific_5.json.gz --metadata data/raw/meta_Industrial_and_Scientific.json.gz --out data/industrial
```

输出目录须为新目录，以免覆盖已有数据。程序生成四个 UTF-8 CSV 文件。

| 文件 | 内容 | 行数（不含表头） |
|---|---|---:|
| items.csv | 商品编号、ASIN、标题和描述 | 3,686 |
| train.csv | 训练样本 | 36,259 |
| valid.csv | 验证样本 | 4,532 |
| test.csv | 测试样本 | 4,533 |

每条样本包含 user_id、history_item_title、item_title、history_item_id 和 item_id。历史字段采用 Python 列表字面量，可用 ast.literal_eval 解析。

使用[编码流程](../encoding/README.md)生成索引后，在新的输出目录重新运行预处理，追加参数 `--index path/to/index.json`。索引以商品编号字符串为键，以三级 SID 符号数组为值。脚本会追加 history_item_sid 和 item_sid。仓库的汇总目录没有逐件商品的映射，不能用作索引。

每条样本的 `sample_id` 由集合名和从 1 开始的集合内序号组成，例如 `valid-1`。编号只在同一版数据切分内有效。预测时随样本保留该字段，不送入模型。

同目录的 `index.meta.json` 记录索引内容和商品编号至 ASIN 顺序的校验值。仅当手动核实旧索引且缺少该文件时，追加 `--allow-unverified`。已有校验文件不匹配时始终拒绝写入。

运行边界测试：

```bash
python -m unittest discover -s preprocessing
```

[筛选规则与时间切分](../docs/dataset.md)
