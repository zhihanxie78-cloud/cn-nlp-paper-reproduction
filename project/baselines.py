# -*- coding: utf-8 -*-
"""基线方法（论文表 4）：
- CRF：参考刘秋慧等[8]《助词“的”用法自动识别研究》(北大学报(自科版) 2018,
  54(3):466-474) 的特征模板 —— 该文模板原文为授权期刊文章，此处按其思路
  （提取“的”前、后词与词性等上下文特征，见本复现论文 3.2 节引述）重建；
- GRU：与本文模型相同的超参数设置，以“的”字位置对应的隐藏状态作为输出
  （论文 3.3.1 节：比用序列最后一个输出单元效果好）。
"""
import torch
import torch.nn as nn

from config import (
    WIN, DE_POS, WORD_DIM, POS_DIM, DROPOUT, FREEZE_WORD_EMB, SEED,
)

# ------------------------------------------------------------------
# GRU 基线
# ------------------------------------------------------------------
class GRUBaseline(nn.Module):
    """单层单向 GRU：每步输入 [词向量; 词性向量]，取“的”位置的隐状态分类。
    论文未给出其隐藏维数（“均采用与本文实验相同的超参数设置”），
    此处取 64（与词语 Bi-LSTM 隐藏维一致），可在 config 调整。"""

    def __init__(self, word_vocab_size, pos_vocab_size, hidden=64):
        super().__init__()
        self.word_emb = nn.Embedding(word_vocab_size, WORD_DIM, padding_idx=0)
        self.pos_emb = nn.Embedding(pos_vocab_size, POS_DIM, padding_idx=0)
        if FREEZE_WORD_EMB:
            self.word_emb.weight.requires_grad_(False)
        self.gru = nn.GRU(WORD_DIM + POS_DIM, hidden, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(hidden, 2)

    def forward(self, w_ids, p_ids):
        x = torch.cat([self.word_emb(w_ids), self.pos_emb(p_ids)], dim=-1)
        out, _ = self.gru(x)               # (B,T,H)
        h = self.drop(out[:, DE_POS])      # “的”位置对应的隐藏状态
        return self.fc(h)


# ------------------------------------------------------------------
# CRF 基线（sklearn-crfsuite 序列标注）
# ------------------------------------------------------------------
def _crf_sample_features(words, poss, de_pos):
    """整窗序列的特征（重建的刘秋慧等[8]模板：词/词性 ±1、±2 上下文，
    词性三元组，与“的”的距离等）。返回 [dict,...] × 17 位。"""
    feats = []
    for i in range(len(words)):
        f = {
            'w[0]=%s' % words[i],
            'p[0]=%s' % poss[i],
            'w[-1]=%s' % (words[i - 1] if i > 0 else '<B>'),
            'p[-1]=%s' % (poss[i - 1] if i > 0 else '<B>'),
            'w[+1]=%s' % (words[i + 1] if i + 1 < len(words) else '<E>'),
            'p[+1]=%s' % (poss[i + 1] if i + 1 < len(words) else '<E>'),
            'p[-2]=%s' % (poss[i - 2] if i > 1 else '<B2>'),
            'p[+2]=%s' % (poss[i + 2] if i + 2 < len(words) else '<E2>'),
            'w[-1]w[0]=%s|%s' % (words[i - 1] if i > 0 else '<B>', words[i]),
            'w[0]w[+1]=%s|%s' % (words[i], words[i + 1] if i + 1 < len(words) else '<E>'),
            'p[-1]p[0]=%s|%s' % (poss[i - 1] if i > 0 else '<B>', poss[i]),
            'p[0]p[+1]=%s|%s' % (poss[i], poss[i + 1] if i + 1 < len(words) else '<E>'),
            'p[-1]p[0]p[+1]=%s|%s|%s' % (
                poss[i - 1] if i > 0 else '<B>', poss[i],
                poss[i + 1] if i + 1 < len(words) else '<E>'),
            'is_de=%d' % (1 if i == de_pos else 0),
            'dist=%d' % (i - de_pos),
            'p[0]&dist=%s|%d' % (poss[i], i - de_pos),
        }
        feats.append(f)
    return feats


class CRFBaseline:
    """序列标注式 CRF：窗口内除“的”位外全为 O，“的”位标省略/非省略。"""

    def __init__(self):
        self.model = None

    def _to_seq(self, samples):
        X, y = [], []
        for s in samples:
            words, poss, de_pos = s['window_words'], s['window_poss'], s['de_pos']
            feats = _crf_sample_features(words, poss, de_pos)
            tags = ['O'] * len(words)
            tags[de_pos] = 'ELL' if s['label'] == 1 else 'NELL'
            X.append(feats)
            y.append(tags)
        return X, y

    def fit(self, samples):
        import sklearn_crfsuite
        X, y = self._to_seq(samples)
        self.model = sklearn_crfsuite.CRF(
            algorithm='lbfgs', c1=0.1, c2=0.001,
            max_iterations=200, all_possible_transitions=True)
        self.model.fit(X, y)
        return self

    def predict(self, samples):
        X, _ = self._to_seq(samples)
        preds = []
        for tags in self.model.predict(X):
            for t in tags:
                if t != 'O':
                    preds.append(1 if t == 'ELL' else 0)
                    break
        return preds
