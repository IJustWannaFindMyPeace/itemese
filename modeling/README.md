# 将 SID 接入推荐模型

从仓库根目录运行。先按[商品编码指南](../encoding/README.md)安装依赖并导出商品索引。

```bash
python -m modeling.sid_tokens data/sid/index.json data/recommender-start
```

默认加载 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)，也可用 `--model` 指向未扩展的本地模型。脚本按字符串排序注册不重复的 SID token，检查每个三段 SID 的分词结果和输入输出权重共享，保存 tokenizer 与初始模型。目录需要足以存放模型的空间。得到的权重尚未学习推荐任务。

| Industrial 词表 | 数量 |
| --- | ---: |
| 原 tokenizer 大小 | 151,665 |
| 原 Embedding 行数 | 151,936 |
| 注册 SID token | 589 |
| 复用已有行 | 271 |
| 新增行 | 318 |
| 扩展后行数 | 152,254 |

以 `<a_59>` 为例，`a` 表示第一层码本，59 是该码本内的码向量索引，151729 是该 token 在本次扩展词表中的 ID。Qwen 按 ID 读取 1,536 维向量，预测时 LM Head 用同一张表与隐藏向量做点积。RQ-VAE 中的 32 维码向量仅用于生成编码。

新增行使用 Transformers 4.57.1 的均值初始化。若原矩阵的协方差乘以 $10^{-9}$ 后通过正定检查，则以平均向量为中心采样，否则直接使用平均向量。复用行保留原值。推理和训练都应使用随模型保存的 tokenizer。
