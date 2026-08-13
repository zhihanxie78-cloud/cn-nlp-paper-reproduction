# -*- coding: utf-8 -*-
"""复现配置：史冰清等《基于组合神经网络的语义省略“的”字结构识别》(北大学报(自科版) 2019, 55(1):75-83) 的超参数。

对应论文表 3（参数设置）与正文：
- 词语向量维数 100（word2vec 训练于 CTB，不随迭代更新；UNK 随机初始化）
- 词性向量维数 20（随机初始化，训练中更新）
- 词语 Bi-LSTM：单层（L1），隐藏 64；词性 Bi-LSTM：双层（L2），隐藏 32
- 学习率 0.001（Adam）
- Max-pooling 抽取模块输出向量维数 16（各支路 FNN 输出）
- 词语 GRU 隐藏 16，词性 GRU 隐藏 20（用于 GRU+Att 抽取模块）
- 窗口：从“的”前 10 词到“的”后 6 词，共 17 个位置，长度不足补齐 → “的”恒在第 10 位(0-based)
- 注意力层数 3（Tang 等[13]经验），W_att/b_att 各层共享

论文未明确给出、需自行设定的项（已在 README 说明）：
DROPOUT(0.5), BATCH_SIZE(64), EPOCHS(50), SEED。
"""

# ---- 输入窗口 ----
WIN_BEFORE = 10          # “的”前 10 个词
WIN_AFTER = 6            # “的”后 6 个词
WIN = WIN_BEFORE + 1 + WIN_AFTER   # 17
DE_POS = WIN_BEFORE      # “的”在窗口中的位置（0-based，恒为 10）

# ---- 输入/内存模块（论文表 3 第 1 组）----
WORD_DIM = 100           # 词语向量维数
POS_DIM = 20             # 词性向量维数
WORD_LSTM_LAYERS = 1     # 词语 Bi-LSTM 层数（L1）
POS_LSTM_LAYERS = 2      # 词性 Bi-LSTM 层数（L2）
WORD_LSTM_HIDDEN = 64
POS_LSTM_HIDDEN = 32
FREEZE_WORD_EMB = True   # 词语向量不随迭代更新（词性向量反之）

# ---- 抽取模块 ----
MAXPOOL_OUT = 16         # Max-pooling 抽取模块输出向量维数（表 3 第 2 组）
WORD_GRU_HIDDEN = 16     # 词语 GRU 隐藏（表 3 第 3 组）
POS_GRU_HIDDEN = 20      # 词性 GRU 隐藏（表 3 第 3 组）
N_ATT = 3                # 注意力层数

# ---- 训练 ----
LR = 0.001               # 学习率（Adam）
DROPOUT = 0.5            # 论文未写明，取常用值
BATCH_SIZE = 64          # 论文未写明
EPOCHS = 50              # 论文未写明
TRAIN_RATIO = 0.8        # 训练:测试 = 4:1，且按义项分层
SEED = 42

# ---- 演示数据规模（按论文 Data1/2/3 的类别比例缩放）----
# Data1: 11165/664  → 省略占比 5.6%
# Data2: 11165/1830 → 省略占比 14.1%
# Data3: 6191/1830  → 省略占比 22.8%
DEMO_SIZES = {
    'Data1': {'non': 1200, 'ell': 72},
    'Data2': {'non': 1200, 'ell': 235},
    'Data3': {'non': 700,  'ell': 250},
}
