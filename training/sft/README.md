# Itemese 混合监督微调

从已扩展 SID 词表的 Qwen2.5-1.5B-Instruct 出发，单卡全参数微调。训练时混合[四项任务](../../docs/recommendation.md)，验证时只根据历史 SID 预测下一件商品的 SID。导出验证交叉熵最低的模型，供后续推荐生成或 GRPO 使用。

## 准备环境和输入

在仓库根目录操作。按[商品编码指南](../../encoding/README.md)安装适配当前硬件的 PyTorch 及依赖（Transformers 4.57.1），再安装 Accelerate。完整训练需要支持 BF16 的 CUDA 设备。只让一个 GPU 对进程可见。

```bash
python -m pip install accelerate==1.10.1
```

先完成[数据准备](../../preprocessing/README.md)与商品编码，得到 `data/sid/index.json` 和同目录的 `index.meta.json`。使用同一份索引重新生成训练数据，并[扩展模型词表](../../modeling/README.md)。已有这些产物时跳过对应步骤。

```bash
python preprocessing/prepare.py --reviews data/raw/Industrial_and_Scientific_5.json.gz --metadata data/raw/meta_Industrial_and_Scientific.json.gz --index data/sid/index.json --out data/with-sid
python -m modeling.sid_tokens data/sid/index.json data/recommender-start
```

## 训练和选点

```bash
python -m training.sft.train --data data/with-sid --index data/sid/index.json --model data/recommender-start --out runs/mixed-sft
```

输出目录必须是新路径。程序读取 `items.csv`、`train.csv` 和 `valid.csv`，校验商品顺序、SID 和词表，不读取测试集。相同标题或 SID 作为映射键时，按商品编号升序保留最后一次赋值。Industrial 的参考训练集包括 36,259 条下一商品预测、3,678 条 SID 转标题、3,646 条标题转 SID 和 36,259 条历史 SID 转下一商品标题，共 79,842 条。验证集有 4,532 条。

提示词和左侧 padding 的标签设为 `-100`，只计算答案、换行符和 EOS 的损失。序列超过 512 个 token 时从左侧截断，并保留完整答案。批内长度补齐到 8 的倍数。

| 设置 | 默认值 |
|---|---|
| 优化器 | AdamW，随机种子 42 |
| 有效批大小 | 每个微批 16 条，累积 64 次，共 1,024 条 |
| 训练预算 | 最多 10 轮，参考数据每轮 78 步 |
| 学习率 | 前 20 步线性预热至 0.0003，随后线性衰减至 0 |
| 选点 | 每隔计划总步数的 5% 验证一次，连续 3 次未改善则早停 |

显存不足时可尝试 `--micro-batch 8 --accumulation 128`。保持有效批大小相同仍可能改变训练结果。预留足够的磁盘空间，同时容纳正在写入的检查点、已保留的检查点及最终模型。

`runs/mixed-sft/best/` 包含选中的模型和分词器。原实验选中第 390 步，此入口按当前运行的验证损失选点，不固定步数。重新生成商品编码或更换训练环境时，结果可能不同。

## 商品映射校验

SFT 首次训练时，将按商品编号排列的 ASIN 和三段 SID 一起计算为 SHA-256 指纹，写入检查点的 `config.json`（`itemese_catalog_sha256`）。索引的 JSON 键顺序和缩进不影响该指纹。GRPO 导出时保留同一指纹。

GRPO 和推理在加载权重前核对指纹。即使两个目录使用完全相同的 token，交换两件商品的 SID 也会导致校验失败。请同时使用训练时的 `items.csv`、`index.json`、`index.meta.json` 和配套模型。

只有 SFT 起始模型允许缺少指纹。旧版已训练模型缺少指纹时，GRPO 和推理会停止。迁移前须从原训练记录确认商品顺序与 SID 映射，再用原始数据和索引调用 `preprocessing.identity.catalog_digest`，将结果写入模型副本的配置。仅凭当前词表无法确定旧模型使用的映射。

## 离线检查

安装上述依赖后运行以下命令。测试在 CPU 上构造随机初始化的小型 Qwen2，无需下载预训练权重。

```bash
python -m unittest training.sft.test_sft
```

测试覆盖重复映射、错误 SID、答案标签、参数更新、验证选点和模型重载。小模型测试用于检查训练流程，未用此公开入口重新训练完整的 1.5B 模型。

## 来源

任务模板和训练设置参考 [MiniOneRec 的 data.py](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/data.py) 与 [sft.py](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/sft.py)，上游采用 [Apache License 2.0](LICENSE)。Itemese 保留英文提示模板，改用本仓库的 CSV、索引校验和独立词表扩展流程，重新实现样本构造与单卡训练入口。
