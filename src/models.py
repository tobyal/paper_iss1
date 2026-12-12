"""
Modular vulnerability detection architectures on top of RoBERTa/UniXcoder/CodeBERT encoders:
1. UniXcoderBaseline: exact official PrimeVul baseline ([CLS] + RobertaClassificationHead).
2. DualEvidenceVulNet: Multi-window hierarchical encoder + Token-Level Dual-Evidence
   (Hazard vs. Guard) Causal Residual pooling. Strictly single-function input at inference.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class RobertaClsHead(nn.Module):
    def __init__(self, hidden_size, dropout=0.1):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_size, 1)

    def forward(self, cls_feat):
        x = self.dropout(cls_feat)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x).squeeze(-1)


class UniXcoderBaseline(nn.Module):
    """Exact PrimeVul (ICSE 2025) baseline: single 512-token window, [CLS] head."""

    def __init__(self, model_dir, dropout=0.1):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_dir)
        self.encoder = AutoModel.from_pretrained(model_dir, config=self.config)
        self.head = RobertaClsHead(self.config.hidden_size, dropout=dropout)

    def forward(self, input_ids, attention_mask, return_emb=False):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_h = out.last_hidden_state[:, 0, :]
        logits = self.head(cls_h)
        if return_emb:
            return logits, cls_h
        return logits


class DualEvidenceVulNet(nn.Module):
    """
    Causal Dual-Evidence (Hazard vs. Guard) Multi-Window Vulnerability Detector.
    - Handles 1..K overlapping 512-token windows per function with zero wasted compute on short funcs.
    - Decomposes function score into:
        z(f) = z_ctx(f) + gain_u * U_haz(f) - gain_g * G_grd(f)
      where U_haz and G_grd are length-invariant Top-k / attention pooled token-level
      Hazard and Guard evidence scores (supervised ONLY on train_paired diffs during training!).
    - At inference time, takes ONLY standalone single-function token IDs.
    """

    def __init__(
        self,
        model_dir,
        dropout=0.1,
        use_dual_evidence=True,
        topk_tokens=8,
        use_ctx_head=True,
        aux_diff_only=False,
    ):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_dir)
        self.encoder = AutoModel.from_pretrained(model_dir, config=self.config)
        d = self.config.hidden_size
        self.use_dual_evidence = use_dual_evidence
        self.topk_tokens = topk_tokens
        self.use_ctx_head = use_ctx_head
        self.aux_diff_only = aux_diff_only
        self.attn_res_gate = nn.Parameter(torch.tensor(0.0))

        # Token-level Dual-Evidence heads (Hazard vs. Guard)
        if use_dual_evidence:
            self.haz_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d, d // 2),
                nn.GELU(),
                nn.Linear(d // 2, 1),
            )
            self.grd_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d, d // 2),
                nn.GELU(),
                nn.Linear(d // 2, 1),
            )
            # Token salience fusion into attention pooling
            self.tok_attn = nn.Sequential(
                nn.Linear(d, d // 4),
                nn.Tanh(),
                nn.Linear(d // 4, 1),
            )
            self.salience_mix = nn.Parameter(torch.tensor([0.5, 0.5]))
            # Strictly positive gains via softplus (initialized modestly so early training is stable)
            self.raw_gain_u = nn.Parameter(torch.tensor(-0.5))
            self.raw_gain_g = nn.Parameter(torch.tensor(-0.5))
            self.win_proj = nn.Sequential(
                nn.Linear(2 * d, d),
                nn.LayerNorm(d),
                nn.GELU(),
            )
        else:
            self.tok_attn = nn.Sequential(
                nn.Linear(d, d // 4),
                nn.Tanh(),
                nn.Linear(d // 4, 1),
            )
            self.win_proj = nn.Sequential(
                nn.Linear(2 * d, d),
                nn.LayerNorm(d),
                nn.GELU(),
            )

        # Window-level attention pooling across multiple windows of the same function
        self.win_attn = nn.Sequential(
            nn.Linear(d, d // 4),
            nn.Tanh(),
            nn.Linear(d // 4, 1),
        )
        self.ctx_head = RobertaClsHead(d, dropout=dropout)

    def forward(
        self,
        win_input_ids,
        win_attention_mask,
        win_code_mask,
        func_win_counts,
        return_token_logits=False,
    ):
        """
        Args:
            win_input_ids: (W_tot, L) token IDs for all windows in batch
            win_attention_mask: (W_tot, L) 1 for non-pad
            win_code_mask: (W_tot, L) bool/float mask for actual code tokens (excl <s>, </s>, <pad>)
            func_win_counts: list[int] number of windows for each function i in batch (sum == W_tot)
        """
        out = self.encoder(input_ids=win_input_ids, attention_mask=win_attention_mask)
        H = out.last_hidden_state  # (W_tot, L, d)
        cls_h = H[:, 0, :]  # (W_tot, d)

        code_mask_b = win_code_mask.bool()  # (W_tot, L)
        base_attn = self.tok_attn(H).squeeze(-1)  # (W_tot, L)

        if self.use_dual_evidence:
            haz_logits = self.haz_head(H).squeeze(-1)  # (W_tot, L)
            grd_logits = self.grd_head(H).squeeze(-1)  # (W_tot, L)
            # Security-guided token attention: focus representation on hazard & guard tokens!
            tok_scores = (
                base_attn
                + F.softplus(self.salience_mix[0]) * F.softplus(haz_logits)
                + F.softplus(self.salience_mix[1]) * F.softplus(grd_logits)
            )
        else:
            haz_logits = None
            grd_logits = None
            tok_scores = base_attn

        tok_scores = tok_scores.masked_fill(~code_mask_b, -1e4)
        tok_weights = torch.softmax(tok_scores, dim=-1)  # (W_tot, L)
        attn_h = torch.bmm(tok_weights.unsqueeze(1), H).squeeze(1)  # (W_tot, d)
        win_vec = cls_h + torch.tanh(self.attn_res_gate) * self.win_proj(torch.cat([cls_h, attn_h], dim=-1)) if self.aux_diff_only else self.win_proj(torch.cat([cls_h, attn_h], dim=-1))  # (W_tot, d)
        win_score = self.win_attn(win_vec).squeeze(-1)  # (W_tot,)

        # Pool across windows belonging to each function i
        B = len(func_win_counts)
        func_vecs = []
        u_scores = []
        g_scores = []
        gain_u = F.softplus(self.raw_gain_u) if self.use_dual_evidence else None
        gain_g = F.softplus(self.raw_gain_g) if self.use_dual_evidence else None

        offset = 0
        for wc in func_win_counts:
            sl = slice(offset, offset + wc)
            offset += wc
            if wc == 1:
                fv = win_vec[sl].squeeze(0)
            else:
                ws = torch.softmax(win_score[sl], dim=0)
                fv = (ws.unsqueeze(-1) * win_vec[sl]).sum(dim=0)
            func_vecs.append(fv)

            if self.use_dual_evidence:
                # Flatten valid code tokens across all windows of function i
                cm = code_mask_b[sl].reshape(-1)
                hl = haz_logits[sl].reshape(-1)[cm]
                gl = grd_logits[sl].reshape(-1)[cm]
                if hl.numel() == 0:
                    u_scores.append(win_vec.new_zeros(()))
                    g_scores.append(win_vec.new_zeros(()))
                else:
                    k = min(self.topk_tokens, hl.numel())
                    # Smooth length-invariant top-k softplus evidence
                    u_val = F.softplus(torch.topk(hl, k=k).values).mean()
                    g_val = F.softplus(torch.topk(gl, k=k).values).mean()
                    u_scores.append(u_val)
                    g_scores.append(g_val)

        func_vecs = torch.stack(func_vecs, dim=0)  # (B, d)
        z_ctx = self.ctx_head(func_vecs) if self.use_ctx_head else func_vecs.new_zeros((B,))

        if self.use_dual_evidence:
            u_vec = torch.stack(u_scores, dim=0)
            g_vec = torch.stack(g_scores, dim=0)
            logits = z_ctx if self.aux_diff_only else (z_ctx + gain_u * u_vec - gain_g * g_vec)
        else:
            u_vec = None
            g_vec = None
            logits = z_ctx

        out_dict = {
            "logits": logits,
            "z_ctx": z_ctx,
            "func_emb": func_vecs,
            "u_score": u_vec,
            "g_score": g_vec,
        }
        if return_token_logits and self.use_dual_evidence:
            out_dict["haz_logits"] = haz_logits
            out_dict["grd_logits"] = grd_logits
        return out_dict
