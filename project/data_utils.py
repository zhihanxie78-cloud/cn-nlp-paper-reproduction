# -*- coding: utf-8 -*-
"""数据流水线：演示数据集生成 + 真实 CAMR 语料加载接口 + 窗口化编码。

任务：语义省略“的”字结构识别（二分类）。
标签：1 = 省略类型（如“开车的”“跳舞的走了”），0 = 非省略类型（如“红色的花”）。
样本格式（jsonl，演示数据与真实数据共用）：
  {"words": [...], "poss": [...], "de": <的的句子下标>, "label": 0/1, "sense": 1-4}

“的”的 4 个义项（论文表 1）：
  义项1: X+的+名词（修饰，非省略）
  义项2: 陈述/疑问句末尾语气词（非省略）
  义项3: X+的 代替名词（省略）
  义项4: 的做谓语 / “是……的”（部分省略）
"""
import json
import os
import random
import re

from config import (
    WIN, WIN_BEFORE, WIN_AFTER, DE_POS, DEMO_SIZES, SEED,
)

PAD_TOKEN = '<PAD>'
UNK_TOKEN = '<UNK>'
DEC = '的'   # 论文中“的”的词形

# ------------------------------------------------------------------
# 词表
# ------------------------------------------------------------------
class Vocab:
    def __init__(self, specials=(PAD_TOKEN, UNK_TOKEN)):
        self.itos = list(specials)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def add(self, tok):
        if tok not in self.stoi:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)

    def encode(self, toks):
        """把 token 列表转成 id 列表，OOV 转 UNK。"""
        unk = self.stoi[UNK_TOKEN]
        return [self.stoi.get(t, unk) for t in toks]

    def __len__(self):
        return len(self.itos)


def build_vocabs(samples):
    wv, pv = Vocab(), Vocab()
    for s in samples:
        for w in s['words']:
            wv.add(w)
        for p in s['poss']:
            pv.add(p)
    return wv, pv


# ------------------------------------------------------------------
# 窗口化（论文 3.2 节：“从‘的’字前面 10 个词语起到‘的’字后面 6 个词语止，
# 构成一个‘的’字结构，长度不足的补齐”）
# ------------------------------------------------------------------
def make_window(words, poss, de_idx):
    """截取 17 词窗口；前面不足补 PAD 在前，后面不足补 PAD 在后。
    “的”始终落在窗口第 WIN_BEFORE 位（0-based 10）。"""
    before = words[max(0, de_idx - WIN_BEFORE):de_idx]
    after = words[de_idx + 1: de_idx + 1 + WIN_AFTER]
    w = ([PAD_TOKEN] * (WIN_BEFORE - len(before)) + before
         + [words[de_idx]]
         + after + [PAD_TOKEN] * (WIN_AFTER - len(after)))
    p = ([PAD_TOKEN] * (WIN_BEFORE - len(before)) + poss[max(0, de_idx - WIN_BEFORE):de_idx]
         + [poss[de_idx]]
         + poss[de_idx + 1: de_idx + 1 + WIN_AFTER]
         + [PAD_TOKEN] * (WIN_AFTER - len(after)))
    return w, p, WIN_BEFORE


# ------------------------------------------------------------------
# 演示数据集生成
# 真实语料（CTB8.0 + CAMR）为 LDC 授权语料，不能公开下载；
# 这里按论文表 1/表 2 的类别比例，用模板生成可学习的小语料，
# 用来验证模型、基线与评测流程能够端到端跑通。
# ------------------------------------------------------------------
NOUNS = ['学生', '老师', '汽车', '房子', '故事', '电影', '朋友', '衣服', '书籍',
         '饭菜', '苹果', '城市', '学校', '河水', '树木', '歌曲', '语言', '问题',
         '方法', '师傅', '客人', '司机', '医生', '警察', '窗户', '大门', '街道',
         '成绩', '情况', '事情', '天气', '道理', '味道', '声音']
ADJS = ['漂亮', '新鲜', '聪明', '古老', '安静', '快乐', '美丽', '干净', '优秀',
        '简单', '复杂', '温暖', '寒冷', '勇敢', '勤劳', '朴实', '鲜艳', '高大',
        '明亮', '坚固', '有趣', '感人', '热闹', '好吃']
VERBS = ['开车', '跳舞', '唱歌', '卖菜', '画画', '写字', '教书', '做饭', '修理',
         '打扫', '游泳', '跑步', '读书', '讲课', '弹琴', '钓鱼', '种地', '理发',
         '拍照', '爬山', '上班', '说话', '走路', '买菜']
ADVS = ['非常', '十分', '特别', '比较', '更加', '逐渐', '经常', '已经', '正在',
        '仍然', '总是', '往往', '突然', '立刻']
PRONS = ['他', '她', '我们', '大家', '人们', '我', '你']
TIME = ['昨天', '今天', '上午', '下午', '晚上', '早上', '去年', '春天', '周末']
PLACE = ['学校门口', '公园里', '教室里', '市场上', '车站旁边', '村子里', '河边']

POS_MAP = None  # 由词查词性的小词典（构造时填充）


def _init_pos_map():
    global POS_MAP
    if POS_MAP is None:
        m = {}
        for w in NOUNS + ['师傅', '司机', '医生', '警察']:
            m[w] = 'NN'
        for w in ADJS:
            m[w] = 'JJ'
        for w in VERBS:
            m[w] = 'VV'
        for w in ADVS:
            m[w] = 'AD'
        for w in PRONS:
            m[w] = 'PN'
        for w in TIME:
            m[w] = 'NT'
        for w in PLACE:
            m[w] = 'NL'
        for w in ['开', '走', '来', '写', '是', '有', '去', '买', '看', '听', '说',
                  '吃', '住', '回', '会', '能', '很', '也', '都', '就', '不', '没',
                  '这', '那', '个', '位', '的', '了', '着', '吗', '呢', '呀', '吧',
                  '上', '下', '里', '外', '前', '后', '中', '第', '一', '两', '三',
                  '几', '人', '书', '字', '菜', '歌', '路', '车', '门', '窗', '家',
                  '年', '月', '日', '时', '候', '什', '么', '谁', '本', '部', '台',
                  '被', '把', '和', '与', '又', '再', '才', '还', '。', '，', '？',
                  '！']:
            if w not in m:
                m[w] = 'OTHER'
        # 固定词性
        for w in ['的']:
            m[w] = 'DEC'
        for w in ['了', '着']:
            m[w] = 'AS'
        for w in ['吗', '呢', '呀', '吧']:
            m[w] = 'SP'
        for w in ['。', '，', '？', '！']:
            m[w] = 'PU'
        for w in ['是']:
            m[w] = 'VC'
        for w in ['这', '那', '谁', '什']:
            m[w] = 'DT'
        for w in ['很']:
            m[w] = 'AD'
        for w in ['开', '走', '来', '写', '去', '买', '看', '听', '说', '吃', '住',
                  '回', '有']:
            m[w] = 'VV'
        for w in ['人', '书', '字', '菜', '歌', '路', '车', '门', '窗', '家']:
            m[w] = 'NN'
        for w in ['个', '位', '本', '部', '台']:
            m[w] = 'M'
        for w in ['一', '两', '三', '几']:
            m[w] = 'CD'
        for w in ['也', '都', '就', '不', '没', '又', '再', '才', '还']:
            m[w] = 'AD'
        for w in ['和', '与']:
            m[w] = 'CC'
        for w in ['被', '把']:
            m[w] = 'SB'
        for w in ['上', '下', '里', '外', '前', '后', '中']:
            m[w] = 'LC'
        for w in ['他', '她', '我们', '大家', '人们', '我', '你']:
            m[w] = 'PN'
        POS_MAP = m
    return POS_MAP


def _pos(w):
    m = _init_pos_map()
    return m.get(w, 'OTHER')


def _lead(rng, n):
    """随机引导语 n 词（不含“的”，避免歧义下标）。"""
    pool = ([rng.choice(TIME), rng.choice(PLACE), rng.choice(PRONS),
             rng.choice(ADVS), rng.choice(VERBS), '了',
             rng.choice(NOUNS), rng.choice(ADJS), rng.choice(ADVS)]
            + [rng.choice(PRONS), rng.choice(ADVS), rng.choice(VERBS)])
    out = []
    while len(out) < n:
        w = rng.choice(pool)
        if w != DEC:
            out.append(w)
    return out


def _assemble(rng, core, de_in_core, tail=None):
    """按“的”落在句子第 10 位组装（前不足补引导语，后不足补结尾）。
    tail=None 表示“的”在句末（义项2 语气词），窗口后部由 PAD 补齐。"""
    lead = _lead(rng, 10 - de_in_core)
    if tail is None:
        return lead + core + [rng.choice(['。', '？'])]
    return lead + core + tail


def _tail(rng, min_len=6):
    """随机结尾，凑足“的”后 6 词；随机带名词，模拟省略句中“的”后窗口出现名词。"""
    adv = rng.choice(ADVS)
    v = rng.choice(['说', '看', '听', '走', '来', '去', '想', '知道'])
    if rng.random() < 0.5:
        return [rng.choice(['，', '。']), rng.choice(PRONS), adv, v,
                rng.choice(['了', '着']), rng.choice(['。', '，'])]
    n = rng.choice(NOUNS)
    return [rng.choice(['，', '。']), n, adv, v,
            rng.choice(['了', '着']), rng.choice(['。', '，'])]


def _sample(words):
    """words + POS 并行。"""
    return {'words': words, 'poss': [_pos(w) for w in words]}


def gen_sense1(rng):
    """义项1（非省略）：X + 的 + (修饰语) + 名词。如“漂亮的花”“开车的师傅”。
    修饰语位置随机（0~2 词），使“的+1 位即名词”这一简单线索不稳定。"""
    x = rng.choice(ADJS + VERBS + NOUNS)
    n = rng.choice(NOUNS)
    mod = rng.choice([[], [rng.choice(ADJS)],
                      [rng.choice(ADVS), rng.choice(ADJS)],
                      [rng.choice(ADVS), rng.choice(ADVS), rng.choice(ADJS)]])
    core = [x, DEC] + mod + [n]
    tail = _tail(rng)
    return _assemble(rng, core, 1, tail)


def gen_sense2(rng):
    """义项2（非省略）：句末语气“的”。“他什么时候走的？”（“的”在句末，窗口后部补 PAD）"""
    core = [rng.choice(PRONS), '什', '么', '时', '候',
            rng.choice(['走', '来', '去', '说']), DEC]
    return _assemble(rng, core, 6, tail=None)


def gen_sense3(rng):
    """义项3（省略）：X + 的 代替名词。如“开车的走了”“跳舞的来了”“卖菜的很多”
    “更令人回味的是……”。“的”后可接“是+名词”等，使名词后置线索失效。"""
    x = rng.choice(VERBS + ADJS)
    n = rng.choice(NOUNS)
    vp = rng.choice([
        ['走', '了'], ['来', '了'], ['很', '多'], ['都', '在'],
        ['是', n], ['是', rng.choice(ADVS), rng.choice(ADJS)],
        ['很', rng.choice(ADJS)], ['没', '来'], ['真', '好'],
        ['非', '常', '好'],
    ])
    core = [x, DEC] + vp
    tail = _tail(rng)
    return _assemble(rng, core, 1, tail)


def gen_sense4(rng):
    """义项4（部分省略，两分支表面模板相同）：
    两个分支都用“是 + 代词 + 动词 + 的”句式，紧邻“的”的 ±2 词完全相同，
    区分线索只出现在“的”前 4 词以外（“这/本/名词”开头 vs “名词”开头），
    模拟义项4 中“省略与否”表面高度相似、需全窗口信息的情形
    （局部模板 CRF 无法区分，需窗口级模型）。"""
    pn = rng.choice(PRONS)
    v = rng.choice(['写', '买', '看', '说', '听', '修', '开'])
    n = rng.choice(NOUNS)
    # 两分支共享同一表面模板；label 由“的”前 4 词以外的开头词决定（弱相关）
    if rng.random() < 0.65:
        core = ['这', '本', n, '是', pn, v, DEC]
        label = 0
    else:
        core = [n, '是', pn, v, DEC]
        label = 1
    if rng.random() < 0.15:  # 15% 交叉：制造真实噪声
        label = 1 - label
    return _assemble(rng, core, core.index(DEC), _tail(rng)), label


def gen_demo_dataset(name, seed=SEED):
    """按 DEMO_SIZES 生成一个演示数据集。返回样本列表（含 label/sense）。"""
    rng = random.Random(seed)
    n_non, n_ell = DEMO_SIZES[name]['non'], DEMO_SIZES[name]['ell']
    samples = []

    def add(words, label, sense):
        s = _sample(words)
        s['label'] = label
        s['sense'] = sense
        s['de'] = s['words'].index(DEC)
        samples.append(s)

    # 非省略：义项1 70%，义项2 10%，义项4(是…的) 20%
    while len(samples) < n_non:
        r = rng.random()
        if r < 0.7:
            add(gen_sense1(rng), 0, 1)
        elif r < 0.8:
            add(gen_sense2(rng), 0, 2)
        else:
            # 义项4 的“是……的”分支（非省略）
            while True:
                sent, label = gen_sense4(rng)
                if label == 0:
                    break
            add(sent, 0, 4)
    # 省略：义项3 70%，义项4(的做谓语) 30%
    while len(samples) < n_non + n_ell:
        if rng.random() < 0.7:
            add(gen_sense3(rng), 1, 3)
        else:
            while True:
                sent, label = gen_sense4(rng)
                if label == 1:
                    break
            add(sent, 1, 4)
    rng.shuffle(samples)
    return samples


def save_jsonl(samples, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')


def load_jsonl(path):
    samples = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


# ------------------------------------------------------------------
# 真实 CAMR 语料解析（CTB8.0 上的中文 AMR 标注；语料为 LDC 授权资源，
# 需自行取得后放入目录运行）
# ------------------------------------------------------------------
# CAMR 发布格式示例（一个句子块）：
#   # ::id   ctb0001
#   # ::snt  跳舞的走了
#   # ::tok  跳舞 的 走 了
#   # ::pos  VV DEC VV AS
#   # ::alignments  x1 0-0 x2 1-1 ...   （不同版本格式略有差异，解析失败会退化）
#   (z / walk-01
#      :arg0 (p / person
#               :arg0-of (d / dance-01)))
#
# 省略判定的依据（论文 3.1 节）：
#   AMR 会为省略的“的”标出虚词概念（谓词以“的”开头，如 的-01/的-02），
#   或为“的”字短语补出无词对齐的概念节点（如上例 p/person，即“概念补充”，
#   常见形式是补出节点以 :arg0-of 等逆角色接回“的”前谓词）。
#   非省略的“的”（修饰、句末语气）通常不进入图结构。
# 因此对每个“的”token：label=1 当且仅当命中任一省略信号，否则 label=0。
# 义项（sense）仅用于 4:1 分层划分，按表层启发式粗分，可用外部标注文件覆盖。
# 解析不确定性集中在两点：① ::alignments 行格式因 CAMR 版本而异；
# ② “的”概念的具体谓词名（的-01/的-02/…）。两者均可在参数中调整，
# 转换时输出的信号统计用于与人工抽查结果校准。

INVERSE_ROLE_SUFFIX = '-of'   # AMR 逆角色后缀（:arg0-of、:mod-of 等）
NOMINAL_POS = {'NN', 'NR', 'NT', 'PN', 'CD', 'M'}   # 义项1 判断用的名词性词性
QUESTION_WORDS = {'什', '怎么', '哪', '谁', '吗'}     # 义项2 疑问语气判断


def read_camr_blocks(path):
    """读取一个 CAMR 文件，按空行分块，产出 (meta, graph_lines)。"""
    meta, graph = {}, []
    with open(path, 'r', encoding='utf-8') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                if graph or meta:
                    yield meta, graph
                    meta, graph = {}, []
                continue
            if line.startswith('# ::'):
                k, _, v = line[2:].strip().partition(' ')
                meta[k] = v.strip()
            elif line.startswith('#'):
                continue   # 普通注释行
            else:
                graph.append(line)
    if graph or meta:
        yield meta, graph


def parse_amr_graph(graph_lines):
    """极简 penman 解析，返回 {var: {'concept': str|None,
    'children': [(role, kind, target)]}}，kind ∈ {'var','const'}。
    足以覆盖 CAMR 的简化图格式（变量行、嵌套节点、逆角色、常量与引号串）。"""
    text = ' '.join(l for l in graph_lines if not l.startswith('#'))
    toks = re.findall(r'\(|\)|:[^\s()/]+|/[^\s()/]+|"[^"]*"|[^\s()]+', text)
    nodes = {}

    def parse_node(i):
        var = toks[i]
        i += 1
        concept = None
        if i < len(toks) and toks[i].startswith('/') and len(toks[i]) > 1:
            concept = toks[i][1:]
            i += 1
        elif i < len(toks) and toks[i] == '/':
            # “/ 概念”带空格形式（AMR 常规写法）
            i += 1
            if i < len(toks) and not toks[i].startswith((':', '(', ')')):
                concept = toks[i]
                i += 1
        children = []
        while i < len(toks) and toks[i] != ')':
            role = toks[i].lstrip(':')
            i += 1
            if i >= len(toks) or toks[i] == ')':
                break
            if toks[i] == '(':
                child_var, i = parse_node(i + 1)
                children.append((role, 'var', child_var))
            else:
                children.append((role, 'const', toks[i]))
                i += 1
        if i >= len(toks) or toks[i] != ')':
            raise ValueError('AMR 图括号不匹配（变量 %s 附近）' % var)
        nodes[var] = {'concept': concept, 'children': children}
        return var, i + 1

    parse_node(1 if toks and toks[0] == '(' else 0)
    return nodes


def parse_alignments(align_str, nodes):
    """解析 ::alignments 行 → {var: set(token 下标)}；无法解析返回 None。
    支持“名字 区间”对（区间形如 0 或 0-2），逗号忽略；名字按变量名、
    概念名、去“-数字”尾缀三种方式回落到图变量。"""
    parts = align_str.split()
    spans = []
    i = 0
    while i + 1 < len(parts):
        name, tok = parts[i], parts[i + 1].rstrip(',')
        if re.fullmatch(r'\d+(?:-\d+)?', tok):
            a, _, b = tok.partition('-')
            spans.append((name, int(a), int(b) if b else int(a)))
            i += 2
        else:
            i += 1
    if not spans:
        return None
    var2toks = {}
    for name, a, b in spans:
        var = None
        if name in nodes:
            var = name
        else:
            for v, nd in nodes.items():
                if nd['concept'] == name:
                    var = v
                    break
        if var is None:
            stem = re.sub(r'-\d+$', '', name)
            var = stem if stem in nodes else None
        if var is not None:
            var2toks.setdefault(var, set()).update(range(a, b + 1))
    return var2toks if var2toks else None


def decide_ellipsis(de_idx, nodes, var2toks, de_prefix='的'):
    """多信号判定“的”是否省略。返回 (label, [命中的信号名])。
    信号：
      de_concept      “的”对齐的概念谓词以“的”开头（论文：AMR 标出虚词“的”）
      inserted_child  “的”所对齐节点的子节点无词对齐（补出概念）
      inserted_head   无词对齐节点以逆角色（:arg0-of 等）接回“的”前 2 词
                      范围内有对齐的节点（如给“开车”补 person 作 arg0）
      no_mark         未命中任何信号 → 非省略"""
    de_nodes = _nodes_covering(nodes, var2toks, de_idx)
    for v in de_nodes:
        nd = nodes[v]
        if nd['concept'] and nd['concept'].startswith(de_prefix):
            return 1, ['de_concept']
        if var2toks is not None:
            for role, kind, tgt in nd['children']:
                if kind == 'var' and not var2toks.get(tgt):
                    return 1, ['inserted_child']
    if var2toks is not None:
        for v, nd in nodes.items():
            if var2toks.get(v):
                continue   # 有词对齐的节点不是“补出”节点
            for role, kind, tgt in nd['children']:
                if kind == 'var' and role.endswith(INVERSE_ROLE_SUFFIX):
                    s = var2toks.get(tgt)
                    if s and max(s) in range(de_idx - 2, de_idx + 1):
                        return 1, ['inserted_head']
    return 0, ['no_mark']


def _nodes_covering(nodes, var2toks, idx):
    if var2toks is None:
        return []
    return [v for v, s in var2toks.items() if s and idx in s]


def infer_sense(words, poss, de_idx):
    """表层启发式义项（仅用于 4:1 分层划分）：
    1=X+的+名词（修饰）；4=是……的（“的”前 4 词内有“是”）；
    2=句末疑问语气；3=X+的 代替名词（其余情形）。
    注意“是……的”与“X+的+是”存在表层歧义，真实义项可经 sense_annot_file 覆盖。"""
    if de_idx + 1 < len(words) and poss[de_idx + 1] in NOMINAL_POS:
        return 1
    if any(w == '是' for w in words[max(0, de_idx - 4):de_idx]):
        return 4
    rest = [w for w in words[de_idx + 1:] if w not in '。，？！！']
    if not rest:
        near = words[max(0, de_idx - 5):de_idx]
        if any(q in ''.join(near) for q in QUESTION_WORDS):
            return 2
    return 3


def _load_sense_file(path):
    """外部义项覆盖文件：每行 id<TAB>de下标<TAB>义项。"""
    out = {}
    if not path:
        return out
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                out[(parts[0], int(parts[1]))] = int(parts[2])
    return out


def convert_camr_to_jsonl(camr_dir, out_path, de_marker_predicate=None,
                          sense_annot_file=None, strict=False):
    """把 CAMR 语料目录转成与演示数据相同格式的 jsonl。

    参数：
      de_marker_predicate: “的”概念谓词前缀，None 表示任意“的”开头的谓词
        （如 的-01/的-02 均算）；若语料实际只用某个谓词（如“的-02”），
        可传入精确前缀以减少误标。
      sense_annot_file: 义项覆盖 tsv（id<tab>de下标<tab>义项）。
      strict: 格式错误（缺 ::tok/::pos、词数不符、括号不匹配）时抛异常，
        否则记入 problems 并跳过该块。
    返回统计 dict（文件/句子块/“的”结构数、标签与信号分布、义项分布、
    跳过问题列表），供与人工抽查结果校准。"""
    import glob
    from collections import Counter
    files = sorted(glob.glob(os.path.join(camr_dir, '**', '*.amr*'),
                             recursive=True))
    if not files:
        files = sorted(glob.glob(os.path.join(camr_dir, '*.txt')))
    if not files:
        raise FileNotFoundError('目录中未找到 CAMR 文件（*.amr/*.txt）: '
                                + camr_dir)
    sense_map = _load_sense_file(sense_annot_file)
    de_prefix = de_marker_predicate or '的'
    samples = []
    problems = []
    n_blocks = n_de = 0
    for path in files:
        fname = os.path.basename(path)
        for bi, (meta, graph_lines) in enumerate(read_camr_blocks(path)):
            n_blocks += 1
            block_id = meta.get('::id', '%s#%d' % (fname, bi))
            try:
                words = meta['::tok'].split()
                poss = meta['::pos'].split()
                if len(words) != len(poss):
                    raise ValueError('词数与词性数不符')
                nodes = parse_amr_graph(graph_lines) if graph_lines else {}
                var2toks = (parse_alignments(meta['::alignments'], nodes)
                            if '::alignments' in meta else None)
            except (KeyError, ValueError) as e:
                msg = '%s 块#%d(%s): %s' % (fname, bi, block_id, e)
                if strict:
                    raise ValueError(msg)
                problems.append(msg)
                continue
            for de_idx, w in enumerate(words):
                if w != DEC:
                    continue
                n_de += 1
                label, signals = decide_ellipsis(de_idx, nodes, var2toks,
                                                 de_prefix=de_prefix)
                sense = sense_map.get((block_id, de_idx)) \
                    or infer_sense(words, poss, de_idx)
                samples.append({'id': '%s#de%d' % (block_id, de_idx),
                                'words': words, 'poss': poss, 'de': de_idx,
                                'label': label, 'sense': sense,
                                'signals': signals})
    save_jsonl(samples, out_path)
    stats = {
        'files': len(files), 'blocks': n_blocks, 'de_total': n_de,
        'ellipsis': sum(1 for s in samples if s['label'] == 1),
        'non_ellipsis': sum(1 for s in samples if s['label'] == 0),
        'signals': dict(Counter(tuple(s['signals']) for s in samples)),
        'senses': dict(Counter(s['sense'] for s in samples)),
        'problems': problems, 'out': out_path,
    }
    return stats


if __name__ == '__main__':
    import sys
    import io
    import argparse
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    ap = argparse.ArgumentParser(
        description='演示数据生成（默认）或真实 CAMR 语料转换')
    ap.add_argument('--camr', help='CAMR 语料目录（提供则进入转换模式）')
    ap.add_argument('--out', help='转换输出 jsonl（默认 data/camr_out.jsonl）')
    ap.add_argument('--de-predicate', default=None,
                    help='“的”概念谓词前缀（默认任意“的”开头谓词；'
                         '可给如 的-02 精确匹配）')
    ap.add_argument('--sense-file', default=None,
                    help='义项覆盖文件 tsv：id<tab>de下标<tab>义项')
    ap.add_argument('--strict', action='store_true',
                    help='格式错误直接抛异常，否则记入问题列表并跳过')
    args = ap.parse_args()

    if args.camr:
        out = args.out or os.path.join('data', 'camr_out.jsonl')
        st = convert_camr_to_jsonl(args.camr, out,
                                   de_marker_predicate=args.de_predicate,
                                   sense_annot_file=args.sense_file,
                                   strict=args.strict)
        print('转换完成:', st['out'])
        print('文件 %d 个 / 句子块 %d 个 / “的”结构 %d 个' % (
            st['files'], st['blocks'], st['de_total']))
        print('省略 %d / 非省略 %d' % (st['ellipsis'], st['non_ellipsis']))
        print('省略信号分布:', st['signals'])
        print('义项分布:', st['senses'])
        for p in st['problems'][:10]:
            print('  [问题]', p)
        sys.exit(0)

    for name in DEMO_SIZES:
        ss = gen_demo_dataset(name)
        n1 = sum(1 for s in ss if s['label'] == 1)
        save_jsonl(ss, os.path.join('data', f'demo_{name}.jsonl'))
        print(name, 'total', len(ss), 'ellipsis', n1,
              'ratio %.1f%%' % (100 * n1 / len(ss)))
    print('样例（前2条）:')
    for s in gen_demo_dataset('Data3')[:2]:
        print(' ', ''.join(s['words']), '-> label', s['label'], 'sense', s['sense'])
