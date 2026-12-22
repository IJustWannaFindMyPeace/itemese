# 构建商品语义目录

从仓库根目录运行。建议在独立环境安装与本机硬件匹配的 PyTorch，再运行下列命令。模型依赖见 [requirements.txt](requirements.txt)。本地校验使用 Python 3.14、PyTorch 2.15.0 CPU、NumPy 2.5.5、scikit-learn 1.9.0、Transformers 4.57.1。完整向量化和训练建议使用 GPU。

```bash
python -m pip install -r encoding/requirements.txt
```

## 1. 准备商品

按[预处理指南](../preprocessing/README.md)生成 `data/industrial/items.csv`，首次运行不传索引。商品编号从 0 开始，行顺序必须与编号一致。以下各步需要新的输出目录。

## 2. 离线向量化

```bash
python -m encoding.embed data/industrial/items.csv data/vectors --batch 4
```

默认加载 Qwen3-Embedding-4B，也可用 `--model` 指向本地模型目录。GPU 使用 FP16，CPU 使用 FP32，池化以 FP32 累加。显存不足可减小批大小。输出 `vectors.npy` 及记录目录顺序和向量校验值的 `meta.json`。

为复现 Industrial 输入，保留描述的字符串表示。标题和描述分别还原 HTML 实体、去除标签、双引号和换行，统一结尾句点。空字段在此步骤产生一个句点，清洗后长度达到 2,000 字符的字段整体舍弃。剩余字段以空格连接，全部舍弃时回退到 `unknown item`。

## 3. 训练与导出

```bash
python -m encoding.train data/vectors data/quantizer
python -m encoding.export data/vectors data/quantizer/best.pt data/sid
```

训练默认随机种子为 2024，至少需要 256 件商品。可加 `--epochs 2 --interval 1` 快速检查训练与保存流程。完整配置和参考统计见[语义编码](../docs/semantic-id.md)。训练设备、精度、聚类初始化和库版本均可能影响码编号。新训练得到的索引需与其对应的 tokenizer、模型和预测结果配套使用。

| 导出文件 | 用途 |
| --- | --- |
| `index.json` | 商品编号到三个 SID token 的逐件映射 |
| `index.meta.json` | 核对索引字节和商品编号到 ASIN 的顺序 |
| `catalog.csv` | 按编码汇总商品数量，格式与公开目录一致 |

## 4. 生成带 SID 的样本

```bash
python preprocessing/prepare.py --reviews data/raw/Industrial_and_Scientific_5.json.gz --metadata data/raw/meta_Industrial_and_Scientific.json.gz --index data/sid/index.json --out data/with-sid
```

保留原始输入和索引校验文件。编号变化会导致校验失败。生成样本后可[扩展推荐模型词表](../modeling/README.md)，或用已有预测运行[离线评测](../evaluation/README.md)。

## 本地验证

```bash
python -m unittest discover -s encoding
python -m unittest discover -s modeling
```

以上测试使用合成数据和小型随机模型，无需下载预训练权重。
