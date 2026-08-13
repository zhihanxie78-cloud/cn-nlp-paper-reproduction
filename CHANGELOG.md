# Changelog

## v1.0（2026-08-14）

- Added：SKILL.md 主体（定位、绝对原则、8 个阶段门、坑位清单、100 分验收 Rubric）；
- Added：QUICK_PROMPTS.md 常用启动提示词；
- Added：`project/` 参考实现——《基于组合神经网络的语义省略"的"字结构识别》复现项目：
  - 组合神经网络四模块（输入/内存/抽取/输出），表 4/6/7 逐格对照（run_experiments.py）；
  - 位置公式消融（表 8，补充实验）：Chen 等[14] 与 Tang 等[13] MemNet 4 种距离公式
    （tang1 向量加权 / tang2 标量加权 / tang3 位置向量相加 / tang4 学习门控）；
  - 真实 CAMR 语料解析器（data_utils.py）：penman 解析、4 类省略信号判定、义项推断、CLI；
  - 演示语料（类别比例同论文 Data1/2/3）与 CAMR 自检语料；
  - 报告生成脚本 report.py 与成品 复现报告.docx（8 节 12 表）。
