# -*- coding: utf-8 -*-
"""训练与评测：4:1 分层划分、Adam(lr=0.001)、交叉熵、ACC 与各类别 P/R/F1。
评测指标同论文表 4：ACC（总体正确率）、非省略-F1、省略-F1（各类别 F1）。"""
import math

import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit

from config import (
    WIN, DE_POS, LR, BATCH_SIZE, EPOCHS, TRAIN_RATIO, SEED,
)
from data_utils import make_window, build_vocabs


def window_samples(samples):
    """给每个样本附上窗口（供 CRF 与编码共用）。"""
    out = []
    for s in samples:
        w, p, de_pos = make_window(s['words'], s['poss'], s['de'])
        out.append(dict(s, window_words=w, window_poss=p, de_pos=de_pos))
    return out


def split_4to1(samples, seed=SEED):
    """训练:测试 = 4:1，按“的”的义项分层（论文 3.1 节）。"""
    senses = [s['sense'] for s in samples]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=1 - TRAIN_RATIO,
                                 random_state=seed)
    tr_idx, te_idx = next(sss.split(samples, senses))
    return [samples[i] for i in tr_idx], [samples[i] for i in te_idx]


def encode_tensors(samples, word_vocab, pos_vocab):
    """把样本编码为 (w_ids, p_ids, labels) 张量。"""
    wv, pv = word_vocab, pos_vocab
    w_ids = [wv.encode(s['window_words']) for s in samples]
    p_ids = [pv.encode(s['window_poss']) for s in samples]
    labels = [s['label'] for s in samples]
    return (torch.tensor(w_ids, dtype=torch.long),
            torch.tensor(p_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long))


def _batches(w_ids, p_ids, labels, batch_size=BATCH_SIZE, shuffle=True):
    idx = torch.randperm(len(labels)) if shuffle else torch.arange(len(labels))
    for i in range(0, len(idx), batch_size):
        j = idx[i:i + batch_size]
        yield w_ids[j], p_ids[j], labels[j]


def train_neural(model, train_tensors, epochs=EPOCHS, lr=LR, seed=SEED,
                 verbose=False):
    """Adam + 交叉熵（论文 3.2 节公式 12 与优化设置）。返回训练好的模型。"""
    torch.manual_seed(seed)
    w_ids, p_ids, labels = [t for t in train_tensors]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    model.train()
    for ep in range(epochs):
        total, n = 0.0, 0
        for wb, pb, lb in _batches(w_ids, p_ids, labels):
            opt.zero_grad()
            logits = model(wb, pb)
            loss = lossf(logits, lb)
            loss.backward()
            opt.step()
            total += loss.item() * len(lb)
            n += len(lb)
        if verbose and (ep + 1) % 10 == 0:
            print(f'    epoch {ep+1:3d}  loss {total/n:.4f}')
    return model


@torch.no_grad()
def predict_neural(model, tensors):
    model.eval()
    w_ids, p_ids, labels = tensors
    preds = []
    for wb, pb, _ in _batches(w_ids, p_ids, labels, shuffle=False):
        preds.append(model(wb, pb).argmax(dim=1))
    return torch.cat(preds)


def metrics(labels, preds):
    """ACC + 各类别 P/R/F1。labels/preds 为 0/1 序列。"""
    labels = torch.as_tensor(labels, dtype=torch.long)
    preds = torch.as_tensor(preds, dtype=torch.long)
    acc = (labels == preds).float().mean().item()
    out = {'ACC': acc}
    for c, name in ((1, '省略-F1'), (0, '非省略-F1')):
        tp = ((preds == c) & (labels == c)).sum().item()
        fp = ((preds == c) & (labels != c)).sum().item()
        fn = ((preds != c) & (labels == c)).sum().item()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out[name] = f1
        out[name + '_P'] = p
        out[name + '_R'] = r
    return out


def fmt_metrics(m):
    return (f"ACC={m['ACC']:.4f}  非省略-F1={m['非省略-F1']:.4f}  "
            f"省略-F1={m['省略-F1']:.4f}  (省略 P={m['省略-F1_P']:.4f} "
            f"R={m['省略-F1_R']:.4f})")
