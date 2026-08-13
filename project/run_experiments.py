# -*- coding: utf-8 -*-
"""复现论文表 4 / 表 6 / 表 7 及位置公式消融（表 8）的实验脚本。

用法：
  python run_experiments.py                 # 全部实验（演示语料）
  python run_experiments.py --tables 4      # 只跑表 4
  python run_experiments.py --tables 6 7    # 只跑表 6、7
  python run_experiments.py --tables 8      # 只跑位置公式消融（Data3）
  python run_experiments.py --jsonl data/camr_Data1.jsonl data/camr_Data2.jsonl data/camr_Data3.jsonl

输出对照：每张表打印“论文值 / 本复现值”两行，便于对比。
注意：论文结果基于 LDC 授权的 CTB8.0+CAMR 语料与 CTB 训练的 word2vec，
演示语料上绝对值不可比，本脚本验证的是流程、结构与协议的复现。
"""
import argparse
import os
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import torch

from config import DEMO_SIZES, SEED, EPOCHS
from data_utils import gen_demo_dataset, save_jsonl, load_jsonl
from model import DeStructureModel
from baselines import GRUBaseline, CRFBaseline
from train import (
    window_samples, split_4to1, encode_tensors, build_vocabs,
    train_neural, predict_neural, metrics, fmt_metrics,
)

torch.set_num_threads(max(1, os.cpu_count() // 2))

# ------------------------------------------------------------------
# 论文原表数值（用于对照；来自北大学报 2019, 55(1):75-83 表 4/6/7）
# ------------------------------------------------------------------
PAPER_T4 = {  # (ACC, 非省略-F1, 省略-F1) × Data1/2/3
    'CRF':            [(0.9387, 0.9677, 0.3830), (0.9407, 0.9644, 0.7819), (0.9451, 0.9649, 0.8739)],
    'GRU':            [(0.9601, 0.9793, 0.4268), (0.9143, 0.9522, 0.5873), (0.8737, 0.9209, 0.6873)],
    'M3+GRU+Att':     [(0.9877, 0.9935, 0.8929), (0.9856, 0.9917, 0.9497), (0.9838, 0.9895, 0.9642)],
    'M3+Max-pooling': [(0.9885, 0.9934, 0.8996), (0.9857, 0.9917, 0.9499), (0.9850, 0.9903, 0.9667)],
}
PAPER_T6 = {  # 省略类别 P/R/F1（Data3）
    'M1+Max-pooling': (0.9589, 0.9668, 0.9628),
    'M2+Max-pooling': (0.9613, 0.9613, 0.9613),
    'M3+Max-pooling': (0.9613, 0.9720, 0.9667),
}
PAPER_T7 = {  # 省略类别 P/R/F1（Data3）
    'M3+None':        (0.9407, 0.9641, 0.9523),
    'M3+Att':         (0.9641, 0.9432, 0.9536),
    'M3+Max-pooling': (0.9613, 0.9720, 0.9667),
    'M3+GRU+Att':     (0.9615, 0.9669, 0.9642),
}


def load_or_make_data(name, jsonl_path=None):
    """jsonl_path: 该数据集的真实数据文件（None 则用/生成演示数据）。"""
    if jsonl_path:
        return load_jsonl(jsonl_path)
    path = os.path.join('data', f'demo_{name}.jsonl')
    if os.path.exists(path):
        return load_jsonl(path)
    samples = gen_demo_dataset(name)
    save_jsonl(samples, path)
    return samples


def prepare(samples):
    """窗口化 + 分层划分 + 建词表 + 编码。返回 (tr, te, vocabs)。"""
    ws = window_samples(samples)
    tr, te = split_4to1(ws)
    wv, pv = build_vocabs(tr)
    tr_t = encode_tensors(tr, wv, pv)
    te_t = encode_tensors(te, wv, pv)
    return tr, te, tr_t, te_t, wv, pv


def run_neural(model, tr_t, te_t, epochs=EPOCHS, verbose=False):
    train_neural(model, tr_t, epochs=epochs, verbose=verbose)
    preds = predict_neural(model, te_t)
    return metrics(te_t[2], preds)


def make_model(name, wv, pv, pos_formula='chen'):
    """按表 5 网络结构构建设置；构造前固定种子，保证可复现。
    pos_formula 仅对 DeStructureModel 生效（位置公式消融，见 model.py）。"""
    torch.manual_seed(SEED)
    if name == 'GRU':
        return GRUBaseline(len(wv), len(pv))
    if name == 'M1+Max-pooling':
        return DeStructureModel(len(wv), len(pv), extraction='maxpool',
                                word_layers=1, pos_layers=1,
                                pos_formula=pos_formula)
    if name == 'M2+Max-pooling':
        return DeStructureModel(len(wv), len(pv), extraction='maxpool',
                                word_layers=2, pos_layers=2,
                                pos_formula=pos_formula)
    if name == 'M3+Max-pooling':
        return DeStructureModel(len(wv), len(pv), extraction='maxpool',
                                pos_formula=pos_formula)
    if name == 'M3+GRU+Att':
        return DeStructureModel(len(wv), len(pv), extraction='gru_att',
                                pos_formula=pos_formula)
    if name == 'M3+None':
        return DeStructureModel(len(wv), len(pv), extraction='none',
                                pos_formula=pos_formula)
    if name == 'M3+Att':
        return DeStructureModel(len(wv), len(pv), extraction='att',
                                pos_formula=pos_formula)
    raise ValueError(name)


def run_crf(tr, te):
    clf = CRFBaseline().fit(tr)
    preds = clf.predict(te)
    return metrics([s['label'] for s in te], preds)


# ------------------------------------------------------------------
# 表 4：基线对比（Data1/2/3）
# ------------------------------------------------------------------
def table4(args):
    print('\n' + '=' * 78)
    print('表 4：与基线方法对比实验结果（ACC / 非省略-F1 / 省略-F1）')
    print('每格第一行 = 论文值，第二行 = 本复现值（演示语料）')
    print('=' * 78)
    methods = [
        ('CRF', lambda tr, te: run_crf(tr, te)),
        ('GRU', None),
        ('M3+GRU+Att', None),
        ('M3+Max-pooling', None),
    ]
    print(f"{'方法':<16}{'来源':<8}" +
          ''.join(f"{'Data%d(ACC/非省F1/省F1)' % (i+1):>30}" for i in range(3)))
    for name, crf_fn in methods:
        ours = []
        for i, ds in enumerate(['Data1', 'Data2', 'Data3']):
            jp = args.jsonl[i] if i < len(args.jsonl) else None
            samples = load_or_make_data(ds, jp)
            tr, te, tr_t, te_t, wv, pv = prepare(samples)
            if name == 'CRF':
                m = crf_fn(tr, te)
            else:
                m = run_neural(make_model(name, wv, pv), tr_t, te_t,
                               epochs=args.epochs)
            ours.append(m)
        print(f"{name:<16}{'论文':<8}" +
              ''.join(f"{'%6.4f/%6.4f/%6.4f' % v:>30}" for v in PAPER_T4[name]))
        print(f"{'':<16}{'复现':<8}" +
              ''.join(f"{'%6.4f/%6.4f/%6.4f' % (m['ACC'], m['非省略-F1'], m['省略-F1']):>30}"
                      for m in ours))


# ------------------------------------------------------------------
# 表 6 / 表 7：模块分析（Data3，省略类 P/R/F1）
# ------------------------------------------------------------------
def table67(args, which):
    jp = args.jsonl[-1] if args.jsonl else None
    samples = load_or_make_data('Data3', jp)
    tr, te, tr_t, te_t, wv, pv = prepare(samples)
    paper = PAPER_T6 if which == 6 else PAPER_T7
    print('\n' + '=' * 78)
    print(f'表 {which}：{"内存模块" if which == 6 else "抽取模块"}对比实验结果'
          '（Data3，省略类 P / R / F1）')
    print('每格第一行 = 论文值，第二行 = 本复现值（演示语料）')
    print('=' * 78)
    print(f"{'系统名称':<20}{'来源':<6}{'P':>10}{'R':>10}{'F1':>10}")
    for name in paper:
        m = run_neural(make_model(name, wv, pv), tr_t, te_t, epochs=args.epochs)
        p, r, f1 = paper[name]
        print(f"{name:<20}{'论文':<6}{p:>10.4f}{r:>10.4f}{f1:>10.4f}")
        print(f"{'':<20}{'复现':<6}{m['省略-F1_P']:>10.4f}"
              f"{m['省略-F1_R']:>10.4f}{m['省略-F1']:>10.4f}")


# ------------------------------------------------------------------
# 表 8（本仓库补充）：位置公式消融（Data3，M3+Max-pooling）
# 论文 2.2 节原文：“本文也考虑了 Tang 等[13]提出的 4 种距离公式，
# 但效果没有超过 Chen 等[14]的公式。”——论文仅给定性结论，无数值表；
# Tang 等[13]（MemNet, EMNLP 2016 §3.4）的 4 种位置策略如下。
# ------------------------------------------------------------------
POS_FORMULAS = [
    ('chen',  'Chen 等[14]（论文公式 1/2）', 'weight_i=1-|i-index_de|/i_max，标量加权'),
    ('tang1', 'Tang Model 1（MemNet 公式 5）', 'v_i^k=(1-l_i/n)-(k/d)(1-2·l_i/n)，向量加权'),
    ('tang2', 'Tang Model 2（MemNet 公式 6）', 'v_i=1-l_i/n，标量加权（与 chen 数学等价）'),
    ('tang3', 'Tang Model 3（MemNet 公式 7）', 'm_i=e_i+v_i，位置向量查学习表相加'),
    ('tang4', 'Tang Model 4（MemNet 公式 8）', 'm_i=e_i⊙σ(v_i)，位置向量作学习门控'),
]


def table8(args):
    jp = args.jsonl[-1] if args.jsonl else None
    samples = load_or_make_data('Data3', jp)
    tr, te, tr_t, te_t, wv, pv = prepare(samples)
    print('\n' + '=' * 78)
    print('表 8：位置（距离）公式消融（Data3，M3+Max-pooling）')
    print('论文 2.2 节定性结论：Tang 等[13]的 4 种距离公式效果均未超过 Chen 等[14]')
    print('=' * 78)
    print(f"{'公式':<6}{'来源':<30}{'ACC':>10}{'省略P':>10}{'省略R':>10}{'省略F1':>10}")
    for key, label, note in POS_FORMULAS:
        m = run_neural(make_model('M3+Max-pooling', wv, pv, pos_formula=key),
                       tr_t, te_t, epochs=args.epochs)
        print(f"{key:<6}{label:<30}{m['ACC']:>10.4f}{m['省略-F1_P']:>10.4f}"
              f"{m['省略-F1_R']:>10.4f}{m['省略-F1']:>10.4f}  {note}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tables', nargs='+', type=int, default=[4, 6, 7, 8],
                    help='要跑的表（默认 4 6 7 8；8=位置公式消融）')
    ap.add_argument('--jsonl', nargs='+', default=[],
                    help='真实 CAMR 转换数据，可给 1~3 个文件（按 Data1/2/3 顺序；'
                         '表 6/7 用最后一个，即 Data3）。未提供时用演示语料')
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    args = ap.parse_args()

    print('演示数据规模（按论文 Data1/2/3 类别比例缩放）:')
    for name, sz in DEMO_SIZES.items():
        print(f'  {name}: 非省略 {sz["non"]} / 省略 {sz["ell"]}  '
              f'(论文: {sz["non"]}/{sz["ell"]} 的比例 ≈ 原文)')

    if 4 in args.tables:
        table4(args)
    if 6 in args.tables:
        table67(args, 6)
    if 7 in args.tables:
        table67(args, 7)
    if 8 in args.tables:
        table8(args)


if __name__ == '__main__':
    main()
