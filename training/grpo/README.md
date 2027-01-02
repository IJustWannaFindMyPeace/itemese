# 用 GRPO 优化下一商品推荐

从同一个[混合 SFT 检查点](../sft/README.md)初始化当前模型和参考模型。默认使用 ACC，只奖励命中目标 SID 的候选。使用 Ranking 可以对比额外的位置惩罚。[任务、奖励公式与验证结果](../../docs/grpo.md)

加载权重前会核对模型与商品目录的 SID 映射。缺少指纹的旧模型请先查看[商品映射校验](../sft/README.md#商品映射校验)。

## 运行

使用 Python 3.10+ 和 SFT 环境（Transformers 4.57.1）。完整训练用一张支持 BF16 的 CUDA 卡。原实验使用 48 GB 显存，公开实现的峰值显存未实测。模型参数为 FP32，训练使用 BF16 混合精度，还需要为参考模型、优化器状态和梯度预留空间。

从仓库根目录执行。沿用 SFT 的商品目录、带 SID 的训练样本和已选中的分词器与权重。每次运行指定新的输出目录。

```bash
python -m pip install bitsandbytes==0.48.1
python -m training.grpo.train --data data/with-sid --index data/sid/index.json --model runs/mixed-sft/best --reward acc --out runs/grpo-acc
```

如需独立训练 Ranking 对照组，重新从 SFT 权重开始。

```bash
python -m training.grpo.train --data data/with-sid --index data/sid/index.json --model runs/mixed-sft/best --reward ranking --out runs/grpo-ranking
```

完成后将模型和分词器写入对应输出目录下的 `final/`。例如，评估 ACC 模型时运行以下命令。切换模型时同时更换预测文件名。

```bash
python -m inference.predict --data data/with-sid --index data/sid/index.json --model runs/grpo-acc/final --out runs/grpo-acc/valid.json
python evaluation/ranking.py --index data/sid/index.json --targets data/with-sid/valid.csv --predictions runs/grpo-acc/valid.json
```

## 训练设置

- 从 `items.csv` 和 `train.csv` 构造四类输入。历史 SID 预测下一商品的任务保留每行各自的标签，相同历史可以对应不同目标。标题和描述分别去重，历史标题任务按固定随机状态抽取最多 10,000 条。
- 提示词保留最后 512 个 token。训练时开启束采样，束宽 16，温度 0.7，重复惩罚 1.1。每条候选包括三个 SID token、换行符和 EOS。离线生成改用[确定性束搜索](../../inference/README.md)。
- 每组独立计算奖励和样本标准差。两个模型分别对提示词与生成结果重新做前向计算。当前模型的对数概率同时参与策略损失和 KL 惩罚，参考模型不接收梯度。
- 每 64 组更新一次，轮末不足 64 组时按实际组数平均。Industrial 每轮 52,775 组，训练两轮，共 1,650 步。种子为 42。
- 使用 Paged AdamW 32-bit，梯度范数上限为 0.3。前 3% 的更新步数向上取整用于预热，峰值学习率为 0.00001，随后余弦衰减至零。KL 系数为 0.001，每 512 步将当前模型的参数以 60% 的比例融入参考模型。

## 验证范围

公开入口重新实现了单卡训练循环。原实验定期验证并轮换保存可恢复的训练状态，选用两轮结束时的模型。这里仅在训练完成后导出最终模型，不提供中途验证、断点续训或磁盘轮换。长时间运行前请确认计算资源与可用时长。随机采样和运行环境会影响训练轨迹。

安装 SFT 依赖后，无需下载模型或安装 bitsandbytes 即可在 CPU 上检查两种奖励、梯度、参考模型同步和小型 Qwen2 的训练导出。

```bash
python -m unittest training.grpo.test_grpo
```

已在原实验输入上核对四类任务数量，并使用实际 SFT 权重抽查四类输入的候选生成和对数概率。小模型测试使用 FP32 AdamW，未验证完整的 1.5B 双模型 GPU 训练。仓库中的[测试集结果](../../docs/results.md)来自原实验。

## 来源

英文提示模板改编自 MiniOneRec 的 [data.py](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/data.py)，许可见 [Apache 2.0](../sft/LICENSE)。原实验基于其 [RL 入口](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/rl.py) 和 [训练器](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/minionerec_trainer.py) 修改。这里复用 Itemese 的索引校验与前缀约束，按行传递目标 SID，并显式实现两种奖励和参考模型更新。
