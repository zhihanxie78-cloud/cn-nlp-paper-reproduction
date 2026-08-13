# 常用启动提示词

把目标论文 PDF（或论文段落/实验表截图）拖进对话后，直接使用以下提示词。
适用于 NLP、机器学习、数据科学等各领域的中小规模实验论文（详见 SKILL.md §1 适用边界）。

## 完整复现

> 请按照 paper-experiment-reproduction skill 复现这篇论文的实验。先输出"公式→代码映射表、数据协议表、未写明项清单"三张表给我确认，再开始实现。

## 只复现某张表

> 请按照 paper-experiment-reproduction skill 复现这篇论文的表 3（模块消融）。数据不可得时按论文类别比例生成演示数据，并在对照输出中注明绝对值不可比。

## 数据不可得时的替代方案

> 论文数据集是授权/私有数据拿不到。请按照 paper-experiment-reproduction skill 的"演示数据协议"生成替代数据，并保留真实数据接口，之后我拿到数据可以直接跑。

## 非 NLP 领域的论文（示例：表格数据分类）

> 这篇论文用两层 MLP 做表格数据二分类，单机 CPU 可训。请按照 paper-experiment-reproduction skill 复现它的实验表：先判断量级是否符合适用范围，再走 8 个阶段门，数据协议、基线、评测指标按论文来，不要套用案例项目里的 NLP 设置。

## 补做论文只有定性结论的实验

> 论文 2.3 节只说了"几种变体效果均未超过基准"但没给表格。请按照 skill 的 §2.5 补做数值消融，并在报告中标注"论文仅定性，数值为本复现补充"。

## 生成 Word 报告

> 请按照 paper-experiment-reproduction skill 的 Stage 8，把 run_log.txt 生成 Word 版复现报告，固定 8 个章节，数字全部从日志回溯。

## 核对已有复现

> 请按照 paper-experiment-reproduction skill 的验收 Rubric 检查这套复现代码：跨表同系统数值是否一致？未写明项是否都标注了？报告数字是否与 run_log.txt 对得上？
