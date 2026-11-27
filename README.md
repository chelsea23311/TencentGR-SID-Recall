# TencentGR SID Recall

基于 TencentGR-1M（2025 腾讯广告算法大赛） 的本地生成式广告召回实验：使用文本向量生成四位语义 ID（SID），通过 Encoder–Decoder Transformer 逐位生成 SID，并用候选广告前缀树约束 Beam Search。



## 指标对比

同一候选库 **485,252** 个广告、同一批 **5,482** 条测试样本。

| 方法 | Recall@10 ↑ | Recall@20 ↑ | NDCG@20 ↑ | 
|---|---:|---:|---:|
| 热门基线 | 0.2371% | 0.2554% | 0.0972% | 
| 文本＋动作＋训练先验，5 轮 | **0.2736%** | 0.4378% | **0.1870%** | 
| 文本＋训练先验，不输入动作，5 轮 | 0.2371% | **0.4560%** | 0.1824% | 




## 实现简介

```text
历史广告 SID＋位置＋可选动作 embedding＋文本投影
                       ↓
                   Encoder × 2
                       ↓ memory
BOS＋SID 前缀 ─────→ Decoder × 2
                       ↓ 共享 embedding 输出头，缩放 logits
                 下一 token 的概率
                       ↓ 与训练先验各占 50% 融合
              前缀树约束 Beam Search（32）
                       ↓
                  完整 SID → 广告 RID
```

## 数据协议

使用 [TencentGR-1M](https://huggingface.co/datasets/TAAC2025/TencentGR-1M) 的本地子集。行为日志 `item_id` 是 RID，文本表 `anonymous_cid` 是 OID，通过 `indexer.pkl["i"]` 对齐。

| 集合 | 目标点击时间（2025 年 UTC，含起点不含终点） | 样本数 |
|---|---|---:|
| 训练 | 5 月 17 日零点之前 | 原始 124,890；可用 117,482 |
| 验证 | 5 月 17 日零点至 5 月 21 日零点 | 6,816 |
| 测试 | 5 月 21 日零点至 6 月 3 日零点 | 原始 5,649；评估 5,482 |


## 代码入口

| 文件 | 功能 |
|---|---|
| [local_sid_recall.py](local_sid_recall.py) | Transformer、交叉熵训练、前缀树、约束 Beam Search、评估 |
| [generative_feature_ablation.py](generative_feature_ablation.py) | 加载已有样本／文本缓存，融合 SID、位置、动作、文本 |
| [improve_generative_recall.py](improve_generative_recall.py) | 训练、输出缩放、续训、训练上限和早停 |
| [calibrate_sid_prior.py](calibrate_sid_prior.py) | 训练先验、固定权重融合与最终评估 |
| [inspect_improved_recall.py](inspect_improved_recall.py) | 单用户推理、SID 还原、beam 前缀和分数 |
| [prepare_recall_data.py](prepare_recall_data.py) | 从原始日志和文本向量生成训练所需的样本、SID、词表、树与特征缓存 |
| [prepare_tencentgr.py](prepare_tencentgr.py) | 最初 5,000 用户的历史／标签与时间切分 |
| [expand_local_sid_training.py](expand_local_sid_training.py) | 只扩展训练用户，保留验证和测试样本 |
| [retrain_local_sid_pipeline.py](retrain_local_sid_pipeline.py) | 残差 K-means、SID、词表与候选树准备 |
| [make_ad_sids.py](make_ad_sids.py) | 用冻结残差码本编码向量的辅助函数 |

## 环境与本地运行

Python 3.11+。依赖见 [requirements-local.txt](requirements-local.txt)。

```bash
pip install -r requirements-local.txt
```

### 1. 下载原始数据

仓库只提交源码和汇总指标。原始数据需从上述官方数据页下载，并按下面的结构放置。

```text
tencentgr-1m/
├── indexer.pkl
├── seq/
│   └── part-00000-*.parquet
└── mm_emb/emb_81_32_parquet/
    └── 全部 5 个文本向量 Parquet 分片
```

### 2. 由脚本生成本地产物

下面的命令从原始日志和文本向量构建所需文件：

```bash
python prepare_recall_data.py --data tencentgr-1m --output-dir outputs/prepared
```

生成目录如下：

```text
outputs/prepared/
├── config.json
├── samples.pt
├── sample_indices.json
├── selected_users.parquet
├── candidates.parquet
├── excluded_test_samples.parquet
├── A/
│   ├── fixed_sid_map.json
│   ├── vocab.json
│   ├── trie.npz
│   └── manifest.json
└── common/
    ├── encoded_complete.json
    ├── feature_rids.npy
    ├── text81.npy
    ├── text81_present.npy
    ├── train_sources.npy / train_labels.npy / train_lengths.npy
    ├── validation_sources.npy / validation_labels.npy / validation_lengths.npy
    └── test_sources.npy / test_labels.npy / test_lengths.npy
```

### 有动作与无动作，分别训练 5 轮

在项目根目录运行。两个输出目录独立，不覆盖历史实验：

```bash
python improve_generative_recall.py run --source outputs/prepared --use-actions --epochs 5 --root outputs/actions_5epochs
python improve_generative_recall.py run --source outputs/prepared --epochs 5 --root outputs/no_actions_5epochs
```

`run` 会做 64 条训练样本的自由生成过拟合检查、小批流程检查、正式训练和固定先验评估。默认不输入动作，启用动作必须加 `--use-actions`。

`--source` 用于指定刚生成的数据目录；省略时会沿用代码中兼容旧实验的 `SOURCE` 路径。新机器应明确指定该参数。


### 评估与单用户推理

```bash
python calibrate_sid_prior.py evaluate --root outputs/actions_5epochs
python inspect_improved_recall.py infer --root outputs/actions_5epochs --user-id 413853
```

模型保存在 `<root>/model/A/formal/best.pt`，训练日志为同目录 `training.jsonl`；评估指标与逐条预测保存在 `<root>/final_evaluation/`。

