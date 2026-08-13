# -*- coding: utf-8 -*-
"""论文模型：组合神经网络（输入模块 + 内存模块 + 抽取模块 + 输出模块）。

架构（史冰清等 2019，公式编号同论文）：
- 输入模块：词语向量（word2vec 100d，冻结）+ 词性向量（20d，可训练）；
  UNK 用随机初始化的特殊向量。
- 内存模块：词语支路单层 Bi-LSTM(64)、词性支路双层 Bi-LSTM(32)；
  位置信息：u_i = |i - index_de| / i_max  (1)，weight_i = 1 - u_i  (2)，
  内存单元 m_i = [weight_i ⊙ m_i*; u_i]，m_i* = [h_i^→; h_i^←]。
- 抽取模块（二选一）：
  * Max-pooling：extract_de = max_i m_i (10)，后接一层 FNN → 16 维；
  * GRU + 3 层多注意力（各层共享 W_att/b_att）：
      g_j^t = W_att [m_j; e_{t-1}; v_de; u_j] + b_att  (3)
      a_j^t = softmax(g^t)  (4)；i^t = Σ_j a_j^t m_j  (5)；e_t = GRU(i^t, e_{t-1})  (6-9)
  * None：直接连接“的”位置的前、后向内存片段 m_de*；
  * Att：单层注意力（无 GRU），输出 i^1。
- 输出模块：p(d) = softmax(W_s [extract_de_w; extract_de_p] + b_s)  (11)。
"""
import torch
import torch.nn as nn

from config import (
    WIN, DE_POS, WORD_DIM, POS_DIM, WORD_LSTM_HIDDEN, POS_LSTM_HIDDEN,
    MAXPOOL_OUT, WORD_GRU_HIDDEN, POS_GRU_HIDDEN, N_ATT, DROPOUT,
    FREEZE_WORD_EMB,
)

# 位置特征（窗口固定 17、“的”恒在第 10 位，故 u/weight 为常量，按论文公式计算）
_POS_IDX = torch.arange(WIN, dtype=torch.float32)
_U = torch.abs(_POS_IDX - DE_POS) / WIN          # u_i = |i - index_de| / i_max
_W = 1.0 - _U                                    # weight_i = 1 - u_i


class MemoryEncoder(nn.Module):
    """单条支路（词语或词性）：输入嵌入 → Bi-LSTM → 位置加权内存。

    pos_formula 选择位置加权方式（论文 2.2 节消融）：
      'chen'  Chen 等[14]/论文公式(1)(2)：weight_i = 1 - u_i，u_i=|i-index_de|/i_max
      'tang1' Tang 等[13] MemNet Model 1（其公式 5）：向量权重
              v_i^k = (1-l_i/n) - (k/d)(1-2·l_i/n)，k=1..d 为向量元素下标
              （MemNet 原式中 k 是 hop 序号，本文无 hop，按元素下标适用）
      'tang2' Tang 等[13] MemNet Model 2（其公式 6）：标量 v_i = 1 - l_i/n
              （与 chen 数学等价，仅来源不同）
      'tang3' Tang 等[13] MemNet Model 3（其公式 7）：m_i = e_i + v_i，
              位置向量按距离 l_i 查学习表
      'tang4' Tang 等[13] MemNet Model 4（其公式 8）：m_i = e_i ⊙ σ(v_i)，
              学习门控
    其中 l_i=|i-index_de|、n=窗口长度 17（对应论文 i_max）；所有变体都保留
    论文“显性放入位置 u_i”的设计（m_i 末尾拼接 u_i），仅替换加权方式。
    """

    def __init__(self, vocab_size, emb_dim, lstm_hidden, lstm_layers,
                 freeze_emb, pos_formula='chen'):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.bilstm = nn.LSTM(emb_dim, lstm_hidden, num_layers=lstm_layers,
                              bidirectional=True, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.pos_formula = pos_formula
        if freeze_emb:
            self.embedding.weight.requires_grad_(False)
        star = 2 * lstm_hidden
        if pos_formula == 'tang1':
            k = torch.arange(1, star + 1, dtype=torch.float32) / star  # k/d
            self.register_buffer(
                '_pos_w',
                ((1.0 - _U).view(-1, 1) - k * (1.0 - 2.0 * _U).view(-1, 1)),
                persistent=False)                                      # (WIN, star)
        elif pos_formula in ('tang3', 'tang4'):
            self.pos_emb = nn.Parameter(torch.randn(WIN, star) * 0.1)
            self.register_buffer('_l_idx',
                                 torch.abs(_POS_IDX - DE_POS).long(),
                                 persistent=False)
        elif pos_formula in ('chen', 'tang2'):
            self.register_buffer('_pos_w', 1.0 - _U, persistent=False)  # (WIN,)
        else:
            raise ValueError('未知位置公式: %s' % pos_formula)

    @property
    def mem_dim(self):
        return 2 * self.bilstm.hidden_size + 1   # m_i = [位置加权 m_i*; u_i]

    @property
    def star_dim(self):
        return 2 * self.bilstm.hidden_size       # m_i* = [h^→; h^←]

    def forward(self, ids):
        """ids: (B, T)。返回 m (B,T,2H+1), m_star (B,T,2H)。"""
        emb = self.embedding(ids)                    # (B,T,E)
        out, _ = self.bilstm(emb)                    # (B,T,2H)
        m_star = self.drop(out)
        b, _, star = m_star.size()
        u = _U.to(ids.device).view(1, WIN, 1)
        if self.pos_formula in ('chen', 'tang2'):
            w = self._pos_w.view(1, WIN, 1)
            m = torch.cat([m_star * w, u.expand(b, WIN, 1)], dim=-1)
        elif self.pos_formula == 'tang1':
            w = self._pos_w.view(1, WIN, star)
            m = torch.cat([m_star * w, u.expand(b, WIN, 1)], dim=-1)
        elif self.pos_formula == 'tang3':
            m = torch.cat([m_star + self.pos_emb[self._l_idx],
                           u.expand(b, WIN, 1)], dim=-1)
        else:  # 'tang4'
            m = torch.cat([m_star * torch.sigmoid(self.pos_emb[self._l_idx]),
                           u.expand(b, WIN, 1)], dim=-1)
        return m, m_star

    def v_de(self, de_ids):
        """“的”字的向量 v_de（该支路嵌入表中“的”对应的向量）。"""
        return self.embedding(de_ids)


class MaxPoolExtractor(nn.Module):
    """Max-pooling 抽取：extract_de = max_i m_i，后接一层 FNN → out_dim。"""

    def __init__(self, in_dim, out_dim=MAXPOOL_OUT):
        super().__init__()
        self.fnn = nn.Sequential(nn.Linear(in_dim, out_dim), nn.Tanh())

    def forward(self, m):
        x = m.max(dim=1).values          # (B, in_dim)
        return self.fnn(x)


class GruAttExtractor(nn.Module):
    """基于 GRU 的多注意力层抽取模块（3 层，W_att/b_att 各层共享）。"""

    def __init__(self, m_dim, gru_hidden, vde_dim, n_att=N_ATT):
        super().__init__()
        self.gru_hidden = gru_hidden
        self.n_att = n_att
        self.att_w = nn.Linear(m_dim + gru_hidden + vde_dim + 1, 1)  # 共享
        self.gru = nn.GRUCell(m_dim, gru_hidden)                      # 共享
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, m, v_de):
        """m: (B,T,m_dim)；v_de: (B,vde_dim)。返回组织后的省略特征 (B,gru_hidden)。"""
        b, t, _ = m.size()
        e = torch.zeros(b, self.gru_hidden, device=m.device)
        u = _U.to(m.device).view(1, WIN, 1).expand(b, WIN, 1)
        v = v_de.unsqueeze(1).expand(b, WIN, v_de.size(1))
        for _ in range(self.n_att):
            x = torch.cat([m, e.unsqueeze(1).expand(b, WIN, self.gru_hidden),
                           v, u], dim=-1)                    # (B,T,·)
            g = self.att_w(x).squeeze(-1)                    # (B,T)
            a = torch.softmax(g, dim=1)                      # (4)
            i_t = (a.unsqueeze(-1) * m).sum(dim=1)           # (5)
            e = self.gru(i_t, e)                             # (6)-(9)
        return self.drop(e)


class AttExtractor(nn.Module):
    """单层注意力（无 GRU），输出 i^1 = Σ_j a_j m_j。"""

    def __init__(self, m_dim, vde_dim):
        super().__init__()
        self.att_w = nn.Linear(m_dim + vde_dim + 1, 1)

    def forward(self, m, v_de):
        b, t, _ = m.size()
        u = _U.to(m.device).view(1, WIN, 1).expand(b, WIN, 1)
        v = v_de.unsqueeze(1).expand(b, WIN, v_de.size(1))
        g = self.att_w(torch.cat([m, v, u], dim=-1)).squeeze(-1)
        a = torch.softmax(g, dim=1)
        return (a.unsqueeze(-1) * m).sum(dim=1)


class DeStructureModel(nn.Module):
    """组合神经网络。extraction ∈ {'maxpool', 'gru_att', 'att', 'none'}；
    word_layers/pos_layers 对应内存模块 L1/L2 设置（M1/M2/M3）。"""

    def __init__(self, word_vocab_size, pos_vocab_size,
                 extraction='maxpool',
                 word_layers=1, pos_layers=2,
                 word_lstm_hidden=WORD_LSTM_HIDDEN,
                 pos_lstm_hidden=POS_LSTM_HIDDEN,
                 pos_formula='chen'):
        super().__init__()
        self.extraction = extraction
        self.word_enc = MemoryEncoder(word_vocab_size, WORD_DIM,
                                      word_lstm_hidden, word_layers,
                                      freeze_emb=FREEZE_WORD_EMB,
                                      pos_formula=pos_formula)
        self.pos_enc = MemoryEncoder(pos_vocab_size, POS_DIM,
                                     pos_lstm_hidden, pos_layers,
                                     freeze_emb=False,
                                     pos_formula=pos_formula)
        w_m, p_m = self.word_enc.mem_dim, self.pos_enc.mem_dim
        w_s, p_s = self.word_enc.star_dim, self.pos_enc.star_dim
        if extraction == 'maxpool':
            self.word_ext = MaxPoolExtractor(w_m, MAXPOOL_OUT)
            self.pos_ext = MaxPoolExtractor(p_m, MAXPOOL_OUT)
            out_dim = 2 * MAXPOOL_OUT
        elif extraction == 'gru_att':
            self.word_ext = GruAttExtractor(w_m, WORD_GRU_HIDDEN, WORD_DIM)
            self.pos_ext = GruAttExtractor(p_m, POS_GRU_HIDDEN, POS_DIM)
            out_dim = WORD_GRU_HIDDEN + POS_GRU_HIDDEN
        elif extraction == 'att':
            self.word_ext = AttExtractor(w_m, WORD_DIM)
            self.pos_ext = AttExtractor(p_m, POS_DIM)
            out_dim = w_m + p_m
        elif extraction == 'none':
            self.word_ext = self.pos_ext = None
            out_dim = w_s + p_s
        else:
            raise ValueError(extraction)
        self.drop = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(out_dim, 2)

    def forward(self, w_ids, p_ids):
        m_w, star_w = self.word_enc(w_ids)
        m_p, star_p = self.pos_enc(p_ids)
        if self.extraction == 'none':
            # 直接连接“的”位置上的前向、后向内存片段
            x_w = star_w[:, DE_POS]
            x_p = star_p[:, DE_POS]
        elif self.extraction in ('maxpool',):
            x_w = self.word_ext(m_w)
            x_p = self.pos_ext(m_p)
        else:  # gru_att / att 需要 v_de
            v_w = self.word_enc.v_de(w_ids[:, DE_POS])
            v_p = self.pos_enc.v_de(p_ids[:, DE_POS])
            x_w = self.word_ext(m_w, v_w)
            x_p = self.pos_ext(m_p, v_p)
        x = self.drop(torch.cat([x_w, x_p], dim=-1))
        return self.fc(x)
