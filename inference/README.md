# 从 Qwen 检查点生成推荐候选

从仓库根目录运行。使用[混合 SFT](../training/sft/README.md)的环境和输出，或使用与商品目录匹配的本地 Qwen 检查点。默认在单张支持 BF16 的 CUDA 卡上运行，`--cpu` 使用 FP32，适合小规模检查。

加载权重前会核对模型与商品目录的 SID 映射。缺少指纹的旧模型请先查看[商品映射校验](../training/sft/README.md#商品映射校验)。

## 生成与计分

输入目录应包含[预处理](../preprocessing/README.md)生成的 `items.csv` 和带 SID 的 `valid.csv`。模型与分词器放在同一目录，使用训练时的 `index.json` 和 `index.meta.json`。程序从索引直接构建合法前缀，无需另外导出标题文件。

```bash
python -m inference.predict --model runs/mixed-sft/best --data data/with-sid --index data/sid/index.json --out runs/mixed-sft/valid.json
python evaluation/ranking.py --index data/sid/index.json --targets data/with-sid/valid.csv --predictions runs/mixed-sft/valid.json
```

第一条命令保留输入顺序，写入新的 JSON 文件。每条记录包含原始 `sample_id`、用于计分的目标 SID（`output`）和按生成得分排列的候选 SID（`predict`）。生成提示只包含任务指令与历史 SID。即使目标商品曾出现在历史中，也不从候选目录排除它。

第二条命令分别输出 SID 级和商品级 HR、NDCG。若多个商品共享 SID，按商品编号升序展开后再取前 K 件。详见[评测规则](../evaluation/README.md)。

默认使用验证集。确定模型和配置后，评估独立测试集时将第一条命令加上 `--split test`，用新的输出文件名，并将计分输入换成对应的 `test.csv` 和预测文件。上述命令评测的是 SFT 检查点，复现[最终 Itemese 指标](../docs/results.md)还需要经过 GRPO 的模型。

## 与原实验一致的生成设置

- 历史按时间顺序拼接。推理问题使用评测模板，措辞与 SFT 样本略有不同。
- 默认每批 4 条，束宽 50，关闭采样，长度惩罚为 0。每条路径包含三个 SID token、换行符和 EOS，五个位置均参与累积打分。
- 保留原检查点的重复惩罚系数 1.1。应用重复惩罚后，在完整词表上计算对数概率，再将非法后继的得分设为负无穷。合法后继之间不重新归一化。
- `--width` 至少为 10，且不能超过目录中不同首段的数量。改变束宽时，计分命令也应传入相同的 `--width`。
- 复核历史结果时保持原始行序和 `--batch-size 4`。改变分批方式可能改变补齐长度和浮点计算结果，进而影响候选排序。

## 检查与来源

```bash
python -m unittest inference.test_predict
```

离线测试使用小型随机 Qwen2 和合成目录，覆盖合法后继、打分、不同长度历史、末批不足、目标隔离与商品级计分。

原实验使用 MiniOneRec 的 [评测模板](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/data.py)和[评测入口](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/evaluate.py)，许可见 [Apache 2.0](../training/sft/LICENSE)。此版本沿用提问模板，以 token 序列直接查询目录，并增加商品、样本与候选校验。
