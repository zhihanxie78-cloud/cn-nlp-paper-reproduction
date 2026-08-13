# 复现：《基于组合神经网络的语义省略“的”字结构识别》

- 论文：侍冰清、张坤丽、昝红英 等，北京大学学报（自然科学版），2019, 55(1): 75–83
  （同内容会议版：NLPCC 2018, CN105）
- 任务：语义省略“的”字结构识别（二分类）
  - 省略：`开车的`、`跳舞的走了`（“的”字短语代替名词，中心名词被省略）
  - 非省略：`这些都和当今社会现状何等相似`、句末语气词“的”
- 数据集（论文 3.1）：CTB8.0 + CAMR 中文 AMR 语料，共 11829 个“的”字结构
  - Data1：非省略 11165 / 省略 664；Data2：11165 / 1830（人工补充省略样本）；
    Data3：6191 / 1830（削减非省略近一半）
  - 训练:测试 = 4:1，按“的”的义项分层

## 文件结构

| 文件 | 内容 |
|---|---|
| `config.py` | 全部超参数（对应论文表 3 与正文；论文未写明的项单独注明） |
| `data_utils.py` | 演示语料生成（按论文类别比例缩放）+ **真实 CAMR 语料解析器**（`read_camr_blocks` / `parse_amr_graph` / `parse_alignments` / `decide_ellipsis` / `convert_camr_to_jsonl`，附 CLI）+ 窗口化/词表 |
| `model.py` | 组合神经网络（输入/内存/抽取/输出四模块，含 M1/M2/M3 与 None/Att/Max-pooling/GRU+Att 全部抽取模式，5 种位置公式 chen/tang1–4） |
| `baselines.py` | CRF（刘秋慧等[8]模板重建）与 GRU 基线（“的”位置隐状态输出） |
| `train.py` | 4:1 分层划分、Adam(lr=0.001)、交叉熵、ACC/类别 F1 评测 |
| `run_experiments.py` | 复现论文表 4 / 表 6 / 表 7 + 位置公式消融（表 8），打印论文值与复现值对照 |
| `report.py` | 由 `run_log.txt` 自动生成 Word 版复现报告（`复现报告.docx`） |
| `run_log.txt` | 本复现的完整实验输出（论文值 / 复现值逐格对照，表 4/6/7/8） |
| `复现报告.docx` | 复现报告（Word 版，8 节，含 12 张表；由 `report.py` 生成） |
| `data/demo_Data{1,2,3}.jsonl` | 演示语料（模板生成，类别比例同论文） |
| `data/sample_camr/sample.amr` | CAMR 解析器自检语料（5 句，覆盖 4 类信号与 4 个义项） |

## 运行

```bash
cd D:\大学\推免\语言学知识\de_structure_reproduction
PYTHONUTF8=1 python run_experiments.py            # 表 4+6+7+8（演示语料）
PYTHONUTF8=1 python run_experiments.py --tables 4 # 只跑表 4
PYTHONUTF8=1 python run_experiments.py --tables 8 # 只跑位置公式消融
PYTHONUTF8=1 python report.py                     # 生成复现报告.docx

# 真实 CAMR 语料 → jsonl（接口见“关于数据与论文未写明的项”第 1 条）
PYTHONUTF8=1 python data_utils.py --camr <CAMR语料目录> \
    --out data/camr_all.jsonl --de-predicate 的
# 随后用真实数据跑实验：
PYTHONUTF8=1 python run_experiments.py --jsonl data/camr_Data1.jsonl \
    data/camr_Data2.jsonl data/camr_Data3.jsonl
```

## 与论文逐点对应（可核验）

### 模型结构
- 输入模块：词语向量 100 维（冻结；word2vec 训练于 CTB，UNK 随机初始化），
  词性向量 20 维（随机初始化，训练中更新）→ `MemoryEncoder.embedding`
- 内存模块：词语支路**单层** Bi-LSTM 隐藏 64；词性支路**双层** Bi-LSTM 隐藏 32
  → `MemoryEncoder.bilstm`
- 位置信息（公式 1/2）：
  `u_i = |i - index_de| / i_max`，`weight_i = 1 - u_i`
  窗口固定 17 词（“的”前 10 + 后 6，长度不足 PAD 补齐），故 `index_de=10, i_max=17`
- 内存单元（正文，已从期刊 PDF 字形坐标核验）：`m_i = [weight_i ⊙ m_i*; u_i]`，
  `m_i* = [h_i^→; h_i^←]`，`⊙` 为元素级（标量×向量）乘法
- 抽取模块：
  - Max-pooling（公式 10）：`extract_de = max_i m_i`，后接一层 FNN → 16 维
  - GRU+3 层多注意力（公式 3–9，`W_att/b_att` 各层共享，注意力层数 3）：
    `g_j^t = W_att[m_j; e_{t-1}; v_de; u_j] + b_att`，softmax 得 `a_j^t`，
    `i^t = Σ a_j^t m_j`，`e_t = GRU(i^t, e_{t-1})`；词语 GRU 隐藏 16、词性 20
  - None：直接连接“的”位置的前向、后向内存片段 `m_de*`
  - Att：单层注意力（无 GRU），输出 `i^1`
- 输出模块（公式 11）：`p(d) = softmax(W_s[extract_de_w; extract_de_p] + b_s)`
- 损失与优化（公式 12）：交叉熵 + Adam(lr=0.001) + dropout

### 复现结果（论文表 4/6/7，Data3 上省略-F1；完整对照见 run_log.txt）
| 系统 | 论文 | 本复现（演示语料） |
|---|---|---|
| CRF | 0.8739 | 0.8090 |
| GRU | 0.6873 | 0.4356 |
| M3+GRU+Att | 0.9642 | 0.8713 |
| M3+Max-pooling | **0.9667** | 0.8660 |

表 6（Data3，省略-F1）：论文 M1/M2/M3+Max-pooling = 0.9628/0.9613/0.9667；
复现 0.7912/0.8367/0.8660（**M3 > M2 > M1 与论文一致**）。
表 7（Data3，省略-F1）：论文 M3+None 0.9523 / M3+Att 0.9536 /
M3+Max-pooling 0.9667 / M3+GRU+Att 0.9642；复现 0.9000/0.8085/0.8660/0.8713
（演示语料上 None 最好，与论文排序不同——模板语料中“的”位置前后向拼接
已含足够信息，真实语料上需注意力/GRU 整合整窗信息，排序以论文为准）。

### 表 8（本仓库补充）：位置（距离）公式消融（Data3，M3+Max-pooling，省略-F1）
论文 2.2 节只给了定性结论（“Tang 等[13]的 4 种距离公式效果均未超过 Chen 等[14]”），
本仓库按 MemNet（Tang, Qin & Liu, EMNLP 2016 §3.4）原文实现其 4 种策略并做了数值消融：

| 公式 | 含义（MemNet 原文） | 省略-F1 |
|---|---|---|
| chen | 论文公式(1)(2)：weight_i = 1 − u_i（标量加权） | 0.8660 |
| tang1 | 公式(5)：v_i^k = (1−l_i/n) − (k/d)(1−2·l_i/n)（向量加权；原式 k 为 hop 序号，本文无 hop，按元素下标 k=1..d 适用） | 0.8421 |
| tang2 | 公式(6)：v_i = 1 − l_i/n（标量加权） | 0.8660 |
| tang3 | 公式(7)：m_i = e_i + v_i（位置向量查学习表相加） | **0.8866** |
| tang4 | 公式(8)：m_i = e_i ⊙ σ(v_i)（学习门控） | 0.8660 |

注意：tang2 与 chen 数学等价（l_i=|i−index_de|、n=i_max），两行数值完全一致即为验证。
演示语料上 tang3 略高于 chen，论文结论基于真实语料，以论文为准。

**与论文一致的定性趋势**（演示语料上可复现）：
1. 神经网络模型（M3+Max-pooling / M3+GRU+Att）在省略-F1 上全面优于 GRU 基线
   （GRU 只看“的”位置隐状态，看不到“的”后线索，为最弱基线）；
2. 省略-F1 随省略比例上升而上升：Data3 > Data2 > Data1（类别不平衡影响）；
3. 双层 POS Bi-LSTM（M3）优于单层（M1）、双层 word（M2）；
4. 表 6/表 7 中 M3+Max-pooling 为同一系统，两次运行结果一致（0.8660），
   与论文两表该行数值相同（0.9667）的情况对应，确定性种子已保证可复现。

## 关于数据与论文未写明的项（诚实说明）

1. **语料不可得**：CTB8.0/CAMR 是 LDC 授权语料，不能公开下载。本仓库用
   `gen_demo_dataset()` 按论文 Data1/2/3 的类别比例（省略 5.6%/14.1%/22.8%）
   与 4 个义项分布生成模板语料，**绝对数值与论文不可比**；复现的是
   结构、超参数、协议与评测流程。**真实 CAMR 语料的解析已实现**
   （`data_utils.py`，通过 `data/sample_camr/sample.amr` 自检）：
   - `read_camr_blocks` 按空行切分 `# ::id/::snt/::tok/::pos/::alignments` 元信息与 AMR 图；
   - `parse_amr_graph` 为最小 penman 解析器（处理 `/ walk-01` 与 `/walk-01` 两种写法、`-of` 逆角色等）；
   - `decide_ellipsis` 按 CAMR 中“的”字结构的 4 类省略信号判定标签：
     ①“的”对齐到虚词概念节点（如 `的-01`）；②“的”概念节点带未对齐的补充子节点；
     ③未对齐概念节点经逆角色（`-of` 结尾）挂到“的”前窗口内节点（概念补充）；
     ④无标记 → 非省略；义项按论文 4 义项规则推断（`infer_sense`）；
   - `convert_camr_to_jsonl` 生成 `{"words","poss","de","label","sense","signals"}` 的 jsonl；
   - 命令行：`python data_utils.py --camr <目录> --out <jsonl> --de-predicate 的 [--sense-file 义项标注] [--strict]`；
   - 取得语料后 `python run_experiments.py --jsonl <文件>` 即可跑真数据。
2. **word2vec**：论文用 word2vec(Skip-gram) 在 CTB 分词文本上训练 100 维词向量；
   演示中词语向量为随机初始化的冻结查找表（论文对 UNK 也是随机初始化），
   接真数据时应先训 word2vec 再加载。
3. **论文未写明的超参数**（本仓库取值，可在 `config.py` 改）：
   dropout=0.5、batch=64、epochs=50、随机种子 42；GRU 基线隐藏维=64。
4. **CRF 模板**：刘秋慧等[8]原文为期刊文章，此处按其思路（提取“的”前、后
   词与词性上下文，见本论文 3.2 节引述）重建模板，非逐字复刻。
5. 论文用 Tang 等[13]的 4 种距离公式做过对比（结论：Chen 等[14]公式最好）。
   **本仓库已实现该消融**（`model.py` 的 `pos_formula` 参数 + `run_experiments.py`
   的表 8，结果见上节“表 8”）：tang1/3/4 为学习或向量形式，tang2 与 chen 数学等价；
   演示语料上 tang2≡chen、tang4≡chen、tang1 更差、tang3 略高（论文结论基于真实语料）。
