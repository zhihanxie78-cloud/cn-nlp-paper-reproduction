# paper-experiment-reproduction

论文实验复现 Skill v1.1｜分享版

> 从一篇论文到可核验的实验复现：公式→代码映射、数据协议、逐格对照、诚实报告

## 这是什么

一个 Claude Code skill，把"复现一篇论文的实验"这件事变成一套可复用的方法：
**8 阶段门工作流 + 坑位清单 + 100 分验收标准**，并内嵌一个完整参考实现案例。

**适用边界**：不限于领域（NLP / 机器学习 / 数据科学等均可），限于量级——
单机 CPU / 单卡 GPU 可训、样本量约数千~数万、无大规模预训练或多卡依赖的中小规模实验。

内嵌案例：《基于组合神经网络的语义省略"的"字结构识别》
（侍冰清等，北京大学学报(自然科学版) 2019, 55(1): 75–83；NLPCC 2018 CN105）
的完整实验复现项目（代码 + 演示数据 + Word 报告），位于 `project/`。

## 安装（Claude Code）

```bash
# 克隆到本地 skills 目录
git clone https://github.com/zhihanxie78-cloud/paper-experiment-reproduction \
    ~/.claude/skills/paper-experiment-reproduction
# Windows（Git Bash）：
# git clone https://github.com/zhihanxie78-cloud/paper-experiment-reproduction \
#     "C:/Users/<用户名>/.claude/skills/paper-experiment-reproduction"
```

克隆后即可在 Claude Code 中直接使用：把论文 PDF 拖进来，说"帮我校照这个 skill 复现这篇论文的实验"。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `SKILL.md` | Skill 主体：定位与适用边界、绝对原则、8 个阶段门、坑位清单、100 分验收 Rubric |
| `QUICK_PROMPTS.md` | 常用启动提示词（含非 NLP 领域示例） |
| `CHANGELOG.md` | 版本记录 |
| `project/` | 参考实现案例：语义省略"的"字结构识别复现项目（代码+演示数据+报告） |

## 参考实现案例一键运行

环境：Python 3.10+，PyTorch CPU 版，scikit-learn，python-docx。

```bash
cd project
pip install torch scikit-learn python-docx
PYTHONUTF8=1 python run_experiments.py   # 表 4+6+7+8，论文值/复现值双行对照
PYTHONUTF8=1 python report.py            # 由 run_log.txt 生成 复现报告.docx
```

## 复现另一篇论文

不修改 `project/`（它只是案例）。复制其文件骨架到新目录，按 SKILL.md §3
的 8 个阶段门重新走：三张映射表 → 数据协议 → 实现 → 逐格对照 → 报告。
骨架中的通用部件（双行对照打印、报告生成、分层划分）可直接复用。

## 重要声明

- 参考实现案例使用**演示数据**（论文所用 CTB8.0+CAMR 为 LDC 授权语料，不可公开分发），
  演示数据上的绝对值与论文不可比；复现的是结构、超参数、协议与定性趋势。
- 真实 CAMR 语料解析器已实现（`project/data_utils.py`），取得授权语料后
  `--jsonl` 直跑真数据。
- 本 skill 是一套复现方法论，不保证任何论文的复现结果。使用者应对自己
  复现过程的诚实性负责。
