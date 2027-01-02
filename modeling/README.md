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

## 核对推荐模型配置

Industrial 实验使用 Qwen2.5-1.5B-Instruct。扩展词表后的 SFT 起始模型和最终 ACC 模型具有相同的网络结构。加载检查点时，可对照模型目录中的 `config.json` 核对以下字段。

| 配置项 | 字段 | 实验值 |
| --- | --- | ---: |
| 解码器层数 | `num_hidden_layers` | 28 |
| 隐藏维度 | `hidden_size` | 1,536 |
| Query 头数 | `num_attention_heads` | 12 |
| KV 头数 | `num_key_value_heads` | 2 |
| RoPE 基数 | `rope_theta` | 1,000,000 |
| SwiGLU 中间维度 | `intermediate_size` | 8,960 |
| 门控激活函数 | `hidden_act` | `silu` |
| 扩展后词表大小 | `vocab_size` | 152,254 |
| 输入与输出共享权重 | `tie_word_embeddings` | `true` |

每个注意力头为 128 维，每 6 个 Query 头共享一组 Key 和 Value。替换商品目录时，实际使用的 SID token 集合可能变化。即使词表大小相同，也要核对每个 SID token 对应的 ID。
