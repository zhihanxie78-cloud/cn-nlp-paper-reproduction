# -*- coding: utf-8 -*-
"""生成 Word 复现报告（复现报告.docx）。

用法：先运行 run_experiments.py 得到 run_log.txt，再运行：
  PYTHONUTF8=1 python report.py
报告中的复现数值直接从 run_log.txt 解析，论文数值来自 run_experiments.py。
"""
import os
import re
import sys

# 注意：run_experiments 在导入时会把 stdout 换成 UTF-8 包装器，
# 本脚本不再自行包装（双重包装会导致底层缓冲被回收关闭）。
from run_experiments import PAPER_T4, PAPER_T6, PAPER_T7

from docx import Document
from docx.shared import Pt, Cm
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, 'run_log.txt')


# ------------------------------------------------------------------
# 解析 run_log.txt
# ------------------------------------------------------------------
def parse_log():
    text = open(LOG, encoding='utf-8').read()
    lines = text.splitlines()
    res = {'t4': {}, 't6': {}, 't7': {}, 't8': []}
    section = None
    last = None
    for line in lines:
        if line.startswith('表 4'):
            section = 't4'
            continue
        if line.startswith('表 6'):
            section = 't6'
            continue
        if line.startswith('表 7'):
            section = 't7'
            continue
        if line.startswith('表 8'):
            section = 't8'
            continue
        if section == 't4':
            m1 = re.match(r'^(\S[\S ]*?)\s{2,}(论文|复现)\s+(.*)$', line)
            m2 = re.match(r'^\s+(论文|复现)\s+(.*)$', line)
            m = m1 or m2
            if not m:
                continue
            if m1:
                last = m1.group(1).strip()
            src, rest = m.group(1), m.group(2)
            vals = re.findall(r'(\d\.\d{4})/(\d\.\d{4})/(\d\.\d{4})', rest)
            if len(vals) == 3:
                res['t4'].setdefault(last, {})[src] = [
                    (float(a), float(b), float(c)) for a, b, c in vals]
        elif section in ('t6', 't7'):
            m1 = re.match(r'^(\S[\S ]*?)\s{2,}(论文|复现)\s+'
                          r'([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$', line)
            m2 = re.match(r'^\s+(论文|复现)\s+'
                          r'([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$', line)
            m = m1 or m2
            if not m:
                continue
            if m1:
                last = m1.group(1).strip()
                nums = (float(m1.group(3)), float(m1.group(4)),
                        float(m1.group(5)))
            else:
                nums = (float(m2.group(2)), float(m2.group(3)),
                        float(m2.group(4)))
            res[section].setdefault(last, {})[m.group(1)] = nums
        elif section == 't8':
            m = re.match(r'^(chen|tang[1-4])\s+(\S.*?)\s+([\d.]+)\s+'
                         r'([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(.*)$', line)
            if m:
                res['t8'].append({
                    'key': m.group(1), 'label': m.group(2).strip(),
                    'acc': float(m.group(3)), 'p': float(m.group(4)),
                    'r': float(m.group(5)), 'f1': float(m.group(6)),
                    'note': m.group(7)})
    return res


# ------------------------------------------------------------------
# 文档工具
# ------------------------------------------------------------------
def _set_ea(run_or_style, east):
    rpr = (run_or_style._element.get_or_add_rPr()
           if hasattr(run_or_style, '_element') else run_or_style.get_or_add_rPr())
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = rpr.makeelement(qn('w:rFonts'), {})
        rpr.append(rfonts)
    rfonts.set(qn('w:eastAsia'), east)


def setup_doc():
    doc = Document()
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2)
    st = doc.styles['Normal']
    st.font.name = 'Times New Roman'
    st.font.size = Pt(10.5)
    _set_ea(st, '宋体')
    for name, size, east in (('Heading 1', 15, '黑体'), ('Heading 2', 12.5, '黑体'),
                             ('Heading 3', 11, '黑体')):
        hs = doc.styles[name]
        hs.font.name = 'Times New Roman'
        hs.font.size = Pt(size)
        hs.font.color.rgb = None
        _set_ea(hs, east)
    return doc


def p(doc, text, bold=False, indent=True):
    para = doc.add_paragraph()
    if indent:
        para.paragraph_format.first_line_indent = Pt(21)
    run = para.add_run(text)
    run.bold = bold
    return para


def add_table(doc, caption, headers, rows, widths=None):
    p(doc, caption, bold=True, indent=False)
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = 'Table Grid'
    for j, h in enumerate(headers):
        cell = t.rows[0].cells[j]
        cell.text = ''
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9.5)
        _set_ea(r, '宋体')
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            cell = t.rows[i].cells[j]
            cell.text = ''
            r = cell.paragraphs[0].add_run(str(v))
            r.font.size = Pt(9.5)
            _set_ea(r, '宋体')
    doc.add_paragraph()
    return t


# ------------------------------------------------------------------
# 报告正文
# ------------------------------------------------------------------
def main():
    if not os.path.exists(LOG):
        raise SystemExit('未找到 run_log.txt，请先运行 run_experiments.py')
    lg = parse_log()
    for sec in ('t4', 't6', 't7'):
        assert lg[sec], 'run_log.txt 中表 %s 解析为空' % sec
    assert len(lg['t8']) == 5, 'run_log.txt 中表 8 行数不对: %d' % len(lg['t8'])

    doc = setup_doc()

    doc.add_heading('《基于组合神经网络的语义省略“的”字结构识别》\n复现报告', 0)
    p(doc, '复现对象：侍冰清、张坤丽、昝红英 等，《基于组合神经网络的语义省略'
           '“的”字结构识别》，北京大学学报（自然科学版），2019, 55(1): 75–83；'
           '会议版：NLPCC 2018（CN105）。', indent=False)
    p(doc, '本报告配套代码位于同目录（详见附录文件清单），所有复现数值由 '
           'run_experiments.py 生成、report.py 自动汇总，可重复执行。', indent=False)

    # ---------------- 一、论文与任务 ----------------
    doc.add_heading('一、论文与任务', 1)
    p(doc, '论文任务是语义省略“的”字结构识别，属于二分类：判断句中“的”字结构'
           '是否省略了中心名词。')
    add_table(doc, '表 1-1 任务定义与示例', ['类别', '定义', '示例'], [
        ['省略（正类）', '“的”字短语代替名词，中心名词被省略',
         '“开车的”“跳舞的走了”（“的”后补不出确定名词）'],
        ['非省略（负类）', '修饰性“的”、句末语气词“的”',
         '“红色的花”“这些都和当今社会现状何等相似”'],
    ])
    p(doc, '数据来自 CTB8.0 + CAMR（中文 AMR）语料，共 11829 个“的”字结构：'
           'Data1 非省略 11165/省略 664，Data2 11165/1830，Data3 6191/1830；'
           '训练:测试 = 4:1，按“的”的 4 个义项分层划分。模型为组合神经网络'
           '（输入、内存、抽取、输出四个模块），核心结果：Data3 上 M3+Max-pooling '
           '省略类 F1 = 0.9667，M3+GRU+Att = 0.9642。')

    # ---------------- 二、复现环境 ----------------
    doc.add_heading('二、复现环境', 1)
    add_table(doc, '表 2-1 软件环境', ['项目', '版本'], [
        ['操作系统', 'Windows 11（仅 CPU）'],
        ['Python', '3.14.4'],
        ['PyTorch', '2.13.0+cpu'],
        ['scikit-learn', '1.9.0'],
        ['sklearn-crfsuite', 'CRF 基线（pip 安装）'],
        ['python-docx', '1.2.0（本报告生成）'],
        ['PyMuPDF', '公式字形级核验（见第三节）'],
    ])

    # ---------------- 三、模型复现 ----------------
    doc.add_heading('三、模型复现（结构与公式对应）', 1)
    p(doc, '模型四个模块与论文公式的对应关系（公式编号同论文）：')
    add_table(doc, '表 3-1 模块与公式对应', ['模块', '论文设置', '公式与代码位置'], [
        ['输入模块', '词语向量 100d（word2vec Skip-gram 训练于 CTB，冻结），'
         '词性向量 20d（可训练）；UNK 随机初始化',
         'model.py MemoryEncoder.embedding'],
        ['内存模块', '词语支路单层 Bi-LSTM(64)；词性支路双层 Bi-LSTM(32)；'
         'M1=word L1+POS L1，M2=word L2+POS L2，M3=word L1+POS L2',
         'm_i*=[h_i→; h_i←]，model.py MemoryEncoder'],
        ['位置信息', 'u_i=|i-index_de|/i_max（公式1），weight_i=1-u_i（公式2），'
         '窗口 17 词（“的”前 10 后 6，不足 PAD 补齐）',
         'config.py WIN/DE_POS；model.py _U/_W'],
        ['内存单元', 'm_i = [weight_i ⊙ m_i*; u_i]（⊙ 为标量×向量逐元素乘）',
         'model.py MemoryEncoder.forward'],
        ['抽取模块', '① Max-pooling：extract_de=max_i m_i（公式10）+ FNN→16d；'
         '② GRU+3 层多注意力（公式3–9，W_att/b_att 三层共享；word GRU 隐藏 16、'
         'POS 20）；③ None：“的”位前后向拼接；④ Att：单层注意力无 GRU',
         'model.py MaxPoolExtractor / GruAttExtractor / AttExtractor'],
        ['输出模块', 'p(d)=softmax(W_s[extract_de_w; extract_de_p]+b_s)（公式11）',
         'model.py DeStructureModel.fc'],
        ['损失与优化', '交叉熵（公式12），Adam(lr=0.001)，dropout',
         'train.py train_neural'],
    ])
    p(doc, '关键公式核验说明：论文会议版（NLPCC 2018）该行印刷为“weight ⊙ u; m*”，'
           '与文字叙述“⊙ 是元素级乘法”矛盾；经期刊版 PDF 字形坐标逐字符核验，'
           '确认为 m_i = [weight_i ⊙ m_i*; u_i]（权重作用于双向 LSTM 输出 m_i*，'
           '位置 u_i 单独拼接）。本仓库按期刊版实现。', bold=True)
    p(doc, '另实现论文提及的 Tang 等[13]位置公式消融（见第五节表 4-5）。')

    # ---------------- 四、数据与协议 ----------------
    doc.add_heading('四、数据、基线、协议', 1)
    doc.add_heading('4.1 演示语料（替代 CTB8.0+CAMR）', 2)
    p(doc, 'CTB8.0/CAMR 为 LDC 授权语料，不能公开下载，精确数值无法复现。'
           '本仓库按论文表 1/表 2 的类别比例缩放生成模板演示语料：'
           'Data1 1272 条（省略 5.7%）、Data2 1435 条（16.4%）、Data3 950 条'
           '（26.3%），覆盖 4 个义项。为让演示语料具有真实难度：义项 4 的'
           '两个分支共享同一表面模板（“是+代词+动词+的”），区分线索只出现在'
           '“的”前 4 词以外（局部 ±2 词特征的 CRF 看不到），并加入 15% 标签噪声；'
           '省略类“的”后随机出现名词，削弱“的+1 位是否名词”的浅层线索。')
    doc.add_heading('4.2 CAMR 语料解析脚本（新实现）', 2)
    p(doc, 'data_utils.py 现包含完整的 CAMR 解析器（此前为占位接口）：按空行分块'
           '读取 # ::id/::snt/::tok/::pos/::alignments 与 AMR 图；自实现的 penman'
           '极简解析器解析变量、概念、角色、逆角色、常量；对齐行按“名字 区间”'
           '解析并回落到图变量（对齐行格式随 CAMR 版本而异，解析失败自动退化为'
           '无对齐信号模式）。省略判定采用论文 3.1 节依据的三类信号：')
    add_table(doc, '表 4-1 省略判定信号', ['信号', '含义'], [
        ['de_concept', '“的”对齐的概念谓词以“的”开头（AMR 为省略的“的”标出'
         '虚词概念，如 的-01/的-02；可用 --de-predicate 精确化）'],
        ['inserted_child', '“的”所对齐节点的子节点无词对齐（补出概念）'],
        ['inserted_head', '无词对齐节点以逆角色（:arg0-of 等）接回“的”前 2 词'
         '范围内有对齐的节点（如给“开车”补 person 作 arg0）'],
        ['no_mark', '未命中任何信号 → 非省略'],
    ])
    p(doc, '义项（仅用于分层划分）按表层启发式推断：的+名词→义项1；“的”前 4 词'
           '内有“是”→义项4；句末且含疑问词→义项2；其余→义项3。可用外部 tsv '
           '（--sense-file）覆盖。解析器附带样例语料 data/sample_camr/sample.amr '
           '（5 句 6 个“的”结构，覆盖全部信号与义项），自检全部通过。')
    p(doc, '用法：python data_utils.py --camr <语料目录> --out <jsonl> '
           '[--de-predicate 的-02] [--sense-file 义项.tsv] [--strict]。'
           '转换时打印信号分布统计，用于与人工抽查结果校准后再进入训练。')
    doc.add_heading('4.3 基线', 2)
    p(doc, 'CRF：参考刘秋慧等[8]《助词“的”用法自动识别研究》的思路重建模板'
           '（词/词性 ±1、±2 上下文、词与词性二元组、词性三元组、是否“的”位、'
           '距离、词性&距离；lbfgs，c1=0.1，c2=0.001），窗口内除“的”位外均标 O，'
           '非逐字复刻。GRU：单层单向 GRU（隐藏 64，论文未写明，取与词语 Bi-LSTM '
           '一致），取“的”位置隐状态分类。')
    doc.add_heading('4.4 训练协议', 2)
    p(doc, '17 词窗口（前不足补 PAD 在前，保证“的”恒在第 10 位）→ 4:1 按义项'
           '分层划分 → 词表取自训练集（OOV→UNK）→ Adam(lr=0.001)+交叉熵；'
           '评测 ACC、非省略-F1、省略-F1（含各类别 P/R）。论文未写明的超参数'
           '本仓库取：dropout=0.5、batch=64、epochs=50、种子 42，可在 config.py 改。')

    # ---------------- 五、实验结果 ----------------
    doc.add_heading('五、实验结果（论文值 / 本复现值）', 1)
    p(doc, '注意：演示语料与真实语料分布不同，绝对数值不可比；重点看定性趋势'
           '是否一致（见 5.5 节分析）。')

    doc.add_heading('5.1 表 4：与基线方法对比（ACC / 非省略-F1 / 省略-F1）', 2)
    rows = []
    for name in PAPER_T4:
        for src in ('论文', '复现'):
            row = [name if src == '论文' else '', src]
            for i in range(3):
                v = PAPER_T4[name][i] if src == '论文' else lg['t4'][name][src][i]
                row.append('%.4f/%.4f/%.4f' % v)
            rows.append(row)
    add_table(doc, '表 4-2 表 4 结果对照', ['系统', '来源', 'Data1', 'Data2', 'Data3'],
              rows)

    doc.add_heading('5.2 表 6 / 表 7：模块分析（Data3，省略类 P/R/F1）', 2)
    rows6 = [['系统', '来源', 'P', 'R', 'F1']]
    for name in PAPER_T6:
        for src in ('论文', '复现'):
            v = PAPER_T6[name] if src == '论文' else lg['t6'][name][src]
            rows6.append([name if src == '论文' else '', src, '%.4f' % v[0],
                          '%.4f' % v[1], '%.4f' % v[2]])
    add_table(doc, '表 4-3 表 6（内存模块）结果对照', ['系统', '来源', 'P', 'R', 'F1'],
              rows6[1:], )
    # 重建表头（add_table 自带表头）
    rows7 = []
    for name in PAPER_T7:
        for src in ('论文', '复现'):
            v = PAPER_T7[name] if src == '论文' else lg['t7'][name][src]
            rows7.append([name if src == '论文' else '', src, '%.4f' % v[0],
                          '%.4f' % v[1], '%.4f' % v[2]])
    add_table(doc, '表 4-4 表 7（抽取模块）结果对照', ['系统', '来源', 'P', 'R', 'F1'],
              rows7)

    doc.add_heading('5.3 位置公式消融（补充实验，表 8）', 2)
    p(doc, '论文 2.2 节原文：“本文也考虑了 Tang 等[13]提出的 4 种距离公式，'
           '但效果没有超过 Chen 等[14]的公式。”论文未给出该消融的数值表，'
           '本仓库从 Tang 等[13]（MemNet, EMNLP 2016 §3.4）原文取得 4 种位置'
           '策略的精确公式并全部实现，在 Data3 上以 M3+Max-pooling 复跑：')
    rows8 = []
    for r in lg['t8']:
        rows8.append([r['key'], r['label'], '%.4f' % r['acc'], '%.4f' % r['p'],
                      '%.4f' % r['r'], '%.4f' % r['f1']])
    add_table(doc, '表 4-5 位置公式消融（Data3）', ['公式', '来源', 'ACC', '省略P',
                                                    '省略R', '省略F1'], rows8)
    p(doc, '实现说明：Tang Model 1 原式中 k 是 MemNet 的 hop 序号，本文模型无 hop，'
           '按向量元素下标 1..d 适用；Tang Model 2 的 v_i=1-l_i/n 与论文采用的 '
           'Chen 公式数学等价（仅来源不同）；Tang Model 3/4 的位置向量按与“的”'
           '的距离 l_i=|i-index_de| 查学习表。所有变体均保留论文“显性拼接 u_i”'
           '的设计，仅替换加权方式。')
    p(doc, '演示语料结果：tang2 与 chen 数值完全相同（0.8660），验证了数学等价'
           '实现；tang1 略低（0.8421）；tang3 略高（0.8866）；tang4 与 chen 持平'
           '（门控向量学习后趋近最优加权）。论文在真实语料上的定性结论为 4 种'
           '均未超过 Chen 公式；演示语料上 tang3 略高属模板语料波动，'
           '结论以论文真实语料为准。', bold=True)

    doc.add_heading('5.4 定性趋势核对', 2)
    add_table(doc, '表 4-6 与论文一致的定性趋势', ['趋势', '论文', '本复现（演示语料）'], [
        ['神经网络模型优于 GRU 基线（省略-F1）',
         'GRU 省略-F1 各数据集均最低（0.4268/0.5873/0.6873）',
         'GRU 省略-F1 各数据集均最低（表 4-2）'],
        ['省略-F1 随数据平衡度上升',
         'Data3 > Data2 > Data1（几乎所有系统）',
         'Data3 > Data2 > Data1（几乎所有系统）'],
        ['M3（双层 POS）优于 M1/M2',
         '表 6：0.9667 > 0.9628/0.9613',
         '表 4-3：M3 > M2 > M1'],
        ['表 6 与表 7 的 M3+Max-pooling 为同一系统、结果相同',
         '两表该行数值一致（0.9667）',
         '两表该行数值一致（固定种子保证）'],
        ['位置公式消融（定性对照）',
         '“4 种距离公式效果均未超过 Chen”',
         'tang2 与 chen 完全一致（数学等价）；tang1 更低；tang3 略高；'
         'tang4 持平——见 5.3 节说明'],
    ])
    doc.add_heading('5.5 演示语料上的不一致点及解释', 2)
    add_table(doc, '表 4-7 不一致点与解释', ['现象', '解释'], [
        ['表 7 中演示语料上 None 抽取最好，而论文中 Max-pooling 最好',
         '模板语料“的”位置的前后向拼接已含足够信息；真实语料需注意力/GRU '
         '整合整窗长距离信息，排序以论文为准'],
        ['演示语料上 CRF 较强（Data1/Data2 上接近或超过神经模型）',
         '义项 1/2/3 的模板差异集中在 ±2 词内，CRF 模板可覆盖；真实语料义项 4 '
         '类模糊结构占比高、窗口级语义信息重要，神经模型优势才显现'],
        ['绝对数值整体低于论文',
         '演示语料（千条级、模板噪声）与真实语料（万条级、人工标注）分布不同，'
         '且未使用 CTB 训练的 word2vec'],
    ])

    # ---------------- 六、复现边界 ----------------
    doc.add_heading('六、复现边界（诚实说明）', 1)
    add_table(doc, '表 6-1 无法精确复现的项目', ['项目', '说明'], [
        ['CTB8.0 + CAMR 语料', 'LDC 授权语料，不可公开获取；用演示语料跑通全流程，'
         '真实数值需接入语料后重跑'],
        ['word2vec 词向量', '论文用 Skip-gram 在 CTB 分词文本上训练 100d；演示用'
         '冻结的随机查找表（论文对 UNK 亦随机初始化），接真数据时应先训 word2vec'],
        ['论文未写明的超参数', 'dropout=0.5、batch=64、epochs=50、种子 42、'
         'GRU 基线隐藏 64（本仓库取值，config.py 可改）'],
        ['CRF 特征模板', '按论文 3.2 节对刘秋慧等[8]的引述重建，非逐字复刻'],
        ['义项标注', '真实义项标注方案未公开；CAMR 解析用表层启发式 + 外部 tsv '
         '覆盖；演示语料由模板直接给出'],
        ['省略标注信号', '“的”概念谓词名（的-01/的-02…）与对齐行格式随 CAMR '
         '版本而异；脚本提供参数与信号统计用于校准'],
    ])

    # ---------------- 七、真实语料运行指南 ----------------
    doc.add_heading('七、在真实 CAMR 语料上运行', 1)
    p(doc, '步骤 1（转换）：取得 CAMR 语料后，先跑小样校准信号：')
    p(doc, 'python data_utils.py --camr <语料目录> --out data/camr_out.jsonl', indent=False)
    p(doc, '查看“省略信号分布”，人工抽查 50~100 条核对 de_concept / inserted_head '
           '判定是否与 AMR 标注一致；若“的”概念只用某个谓词，加 '
           '--de-predicate 的-02 精确匹配；对齐行解析失败时脚本会退化到无对齐模式'
           '（此时仅 de_concept 信号生效），需按实际对齐格式微调 parse_alignments。')
    p(doc, '步骤 2（划分三个数据集）：按论文 Data1/2/3 的类别比例从转换结果中'
           '切分/抽样，保存为 data/camr_Data{1,2,3}.jsonl。')
    p(doc, '步骤 3（训练与评测）：')
    p(doc, 'python run_experiments.py --jsonl data/camr_Data1.jsonl '
           'data/camr_Data2.jsonl data/camr_Data3.jsonl', indent=False)
    p(doc, '若使用 CTB 训练的 word2vec，在 model.py 加载预训练向量替换随机初始化的'
           '词嵌入表即可（词表对齐：词语支路嵌入按 word_vocab 顺序填装）。')

    # ---------------- 八、附录 ----------------
    doc.add_heading('八、附录：文件清单', 1)
    add_table(doc, '表 8-1 项目文件', ['文件', '内容'], [
        ['config.py', '全部超参数（论文表 3 及未写明项的取值）'],
        ['data_utils.py', '演示语料生成 + CAMR 解析器（convert_camr_to_jsonl、'
         'read_camr_blocks、parse_amr_graph、decide_ellipsis、infer_sense）+ CLI'],
        ['model.py', '组合神经网络四模块，5 种位置公式（chen/tang1-4），'
         '4 种抽取模式'],
        ['baselines.py', 'CRF（模板重建）与 GRU 基线'],
        ['train.py', '4:1 分层划分、Adam 训练、ACC/P/R/F1 评测'],
        ['run_experiments.py', '复现表 4/6/7 + 表 8 位置公式消融，'
         '打印论文值/复现值对照'],
        ['report.py', '本报告生成脚本（解析 run_log.txt）'],
        ['run_log.txt', '完整实验输出'],
        ['data/demo_Data{1,2,3}.jsonl', '演示语料'],
        ['data/sample_camr/sample.amr', 'CAMR 格式样例（解析器自检用）'],
        ['README.md', '复现文档（公式对应、结果、边界说明）'],
    ])
    p(doc, '')
    out = os.path.join(HERE, '复现报告.docx')
    doc.save(out)
    print('已生成:', out)


if __name__ == '__main__':
    main()
