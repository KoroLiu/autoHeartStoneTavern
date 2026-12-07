"""Entity Transformer policy and 245-action Pointer Head for Hearthstone Battlegrounds (TavernGym)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


@dataclass
class ModelConfig:
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1536
    dropout: float = 0.0
    text_emb_dim: int = 384
    use_text_emb: bool = True
    # Factored action head: P(action_type) * P(target | action_type) over the 14 action groups.
    # Prevents 42 legal Move slots on a full board from swamping single-slot actions (EndTurn/Upgrade/Buy).
    factored: bool = True
    # Reversible no-op mask filter rules applied identically in training rollouts and evaluation.
    move_cap: int = 6
    no_refreeze: bool = True
    cancel_cap: int = 2
    no_immediate_move_undo: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


class _TransformerBlock(nn.Module):
    """Pre-LN Transformer block backed by `F.scaled_dot_product_attention` (compile-safe)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        attn = attn.transpose(1, 2).reshape(bsz, seqlen, dim)
        x = x + self.proj(attn)

        h2 = self.norm2(x)
        x = x + self.ff2(F.gelu(self.ff1(h2)))
        return x


class _CardEncoder(nn.Module):
    """Three-part card representation: IdentityEmb + StaticMeta projection + FrozenRuleText projection."""

    def __init__(self, d_model: int, static_meta: np.ndarray, text_emb: np.ndarray) -> None:
        super().__init__()
        n_cards, static_dim = static_meta.shape
        text_dim = text_emb.shape[1]
        self.id_emb = nn.Embedding(n_cards, d_model, padding_idx=0)
        self.register_buffer("static_meta", torch.from_numpy(np.asarray(static_meta, dtype=np.float32)))
        self.register_buffer("text_emb", torch.from_numpy(np.asarray(text_emb, dtype=np.float32)))
        self.static_proj = nn.Linear(static_dim, d_model, bias=False)
        self.text_proj = nn.Linear(text_dim, d_model, bias=False)

    def forward(self, card_ids: torch.Tensor) -> torch.Tensor:
        valid = (card_ids > 0).unsqueeze(-1)
        out = (
            self.id_emb(card_ids)
            + self.static_proj(self.static_meta[card_ids])
            + self.text_proj(self.text_emb[card_ids])
        )
        return out * valid.to(out.dtype)


class EntityTransformerPolicy(nn.Module):
    """Entity Transformer with 245-action Pointer Head (optional factored type head), Value & Placement Heads."""

    N_ACTIONS = 245
    N_POS = 8
    MASK_FILL = -1e9
    # 14 contiguous action-type groups covering [0, 245), exact match to crates/taverngym/src/actions.rs:
    # EndTurn, Refresh, Freeze, Upgrade, HeroPower(0..1), DarkGift, Cancel,
    # Buy(0..7), Sell(0..6), Activate(0..6), Choose(0..15), Play(0..79), Magnetize(0..69), Move(0..48)
    ACTION_GROUPS: tuple[tuple[int, int], ...] = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 6),
        (6, 7),
        (7, 8),
        (8, 16),
        (16, 23),
        (23, 30),
        (30, 46),
        (46, 126),
        (126, 196),
        (196, 245),
    )

    def __init__(
        self,
        cfg: ModelConfig,
        obs_dims: Mapping[str, int],
        static_meta: np.ndarray,
        text_emb: np.ndarray,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.obs_dims = dict(obs_dims)
        d = cfg.d_model

        self.n_board = self.obs_dims["n_board"]  # 7
        self.n_hand = self.obs_dims["n_hand"]  # 10
        self.n_shop = self.obs_dims["n_shop"]  # 8
        self.n_choice = self.obs_dims["n_choice"]  # 16
        self.n_opp = self.obs_dims["n_opp"]  # 7
        self.n_trinkets = self.obs_dims["n_trinkets"]  # 8

        self.card_enc = _CardEncoder(d, static_meta, text_emb)

        # Token 0 (global)
        self.global_float_proj = nn.Sequential(
            nn.Linear(self.obs_dims["global_floats"], d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.global_token_bias = nn.Parameter(torch.zeros(1, 1, d))

        # Tokens 1..56 (entities)
        self.entity_float_proj = nn.Sequential(
            nn.Linear(self.obs_dims["entity_floats"], d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.entity_type_emb = nn.Embedding(6, d)
        self.entity_slot_emb = nn.Embedding(16, d)

        # Opponent known-board minion encoder pooled into opponent tokens
        self.opp_minion_proj = nn.Linear(self.obs_dims["minion_f"], d)

        # Transformer trunk (57 tokens)
        self.blocks = nn.ModuleList(
            [_TransformerBlock(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        # --- 245-Action Pointer Head (exact match to crates/taverngym/src/actions.rs) ---
        # 0..7: EndTurn, Refresh, Freeze, Upgrade, HeroPower(0..1), DarkGift, Cancel
        self.global_action_head = nn.Linear(d, 8)
        # 8..15: Buy(shop 0..7)
        self.buy_head = nn.Linear(d, 1)
        # 16..22: Sell(board 0..6)
        self.sell_head = nn.Linear(d, 1)
        # 23..29: Activate(board 0..6)
        self.activate_head = nn.Linear(d, 1)
        # 30..45: Choose(option 0..15)
        self.choose_head = nn.Linear(d, 1)

        # 46..125: Play(hand 0..9, pos 0..7) -> 80 logits via hand-to-position bilinear dot product
        self.play_hand_q = nn.Linear(d, d, bias=False)
        self.play_pos_keys = nn.Parameter(torch.randn(self.N_POS, d) * (1.0 / math.sqrt(d)))
        self.play_global_bias = nn.Linear(d, self.N_POS)

        # 126..195: Magnetize(hand 0..9, board 0..6) -> 70 logits
        self.mag_hand_q = nn.Linear(d, d, bias=False)
        self.mag_board_k = nn.Linear(d, d, bias=False)

        # 196..244: Move(board from 0..6, to 0..6) -> 49 logits (asymmetric Q/K)
        self.move_from_q = nn.Linear(d, d, bias=False)
        self.move_to_k = nn.Linear(d, d, bias=False)

        # Factored action-type head over the 14 action groups (conditions on [global, mean_tokens])
        if cfg.factored:
            self.action_type_head = nn.Linear(2 * d, len(self.ACTION_GROUPS))
            nn.init.normal_(self.action_type_head.weight, std=0.01)
            nn.init.zeros_(self.action_type_head.bias)
            for head in (
                self.global_action_head,
                self.buy_head,
                self.sell_head,
                self.activate_head,
                self.choose_head,
                self.play_global_bias,
            ):
                nn.init.normal_(head.weight, std=0.01)
                if head.bias is not None:
                    nn.init.zeros_(head.bias)
        else:
            self.action_type_head = None

        # Value & 8-class Placement auxiliary heads
        self.value_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.placement_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 8),
        )

        self._inv_sqrt_d = 1.0 / math.sqrt(d)

    def _encode_tokens(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        # Global token [B, 1, d]
        g_float = self.global_float_proj(batch["global_floats"])
        g_card_ids = batch["global_cards"]
        g_card_emb = self.card_enc(g_card_ids)
        g_valid = (g_card_ids > 0).to(g_card_emb.dtype).unsqueeze(-1)
        g_card_pool = g_card_emb.sum(dim=1) / g_valid.sum(dim=1).clamp_min(1.0)
        global_tok = (g_float + g_card_pool).unsqueeze(1) + self.global_token_bias

        # 56 Entity tokens [B, 56, d]
        ent = (
            self.entity_float_proj(batch["entity_floats"])
            + self.card_enc(batch["entity_cards"])
            + self.entity_type_emb(batch["entity_type_ids"])
            + self.entity_slot_emb(batch["entity_slot_ids"])
        )

        # Pool opponents' last-seen 7-minion boards into opponent tokens (indices 41..47)
        opp_b_f = batch["opp_board_floats"]  # [B, 7, 7, minion_f]
        opp_b_c = batch["opp_board_cards"]  # [B, 7, 7]
        opp_m_emb = self.opp_minion_proj(opp_b_f) + self.card_enc(opp_b_c)
        opp_m_valid = (opp_b_f[..., 0] > 0.5).to(opp_m_emb.dtype).unsqueeze(-1)
        opp_b_pool = (opp_m_emb * opp_m_valid).sum(dim=2) / opp_m_valid.sum(dim=2).clamp_min(1.0)

        opp_start = self.n_board + self.n_hand + self.n_shop + self.n_choice
        opp_end = opp_start + self.n_opp
        # Out-of-place slice addition for clean autograd and torch.compile
        ent = torch.cat(
            [ent[:, :opp_start], ent[:, opp_start:opp_end] + opp_b_pool, ent[:, opp_end:]],
            dim=1,
        )

        return torch.cat([global_tok, ent], dim=1)

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._encode_tokens(batch)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)

        # Keep all policy, value, and placement head matmuls and masked factorization strictly in FP32
        # even under BF16 autocast (only the Transformer trunk runs in BF16).
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            g_tok = x[:, 0]  # [B, d]
            p = 1
            board_tok = x[:, p : p + self.n_board]
            p += self.n_board
            hand_tok = x[:, p : p + self.n_hand]
            p += self.n_hand
            shop_tok = x[:, p : p + self.n_shop]
            p += self.n_shop
            choice_tok = x[:, p : p + self.n_choice]

            # Build 245 raw logits
            l_global = self.global_action_head(g_tok)  # [B, 8]
            l_buy = self.buy_head(shop_tok).squeeze(-1)  # [B, 8]
            l_sell = self.sell_head(board_tok).squeeze(-1)  # [B, 7]
            l_activate = self.activate_head(board_tok).squeeze(-1)  # [B, 7]
            l_choose = self.choose_head(choice_tok).squeeze(-1)  # [B, 16]

            play_q = self.play_hand_q(hand_tok)  # [B, 10, d]
            l_play = (
                torch.einsum("bhd,pd->bhp", play_q, self.play_pos_keys) * self._inv_sqrt_d
                + self.play_global_bias(g_tok).unsqueeze(1)
            ).reshape(-1, self.n_hand * self.N_POS)  # [B, 80]

            l_mag = (
                torch.einsum("bhd,bmd->bhm", self.mag_hand_q(hand_tok), self.mag_board_k(board_tok))
                * self._inv_sqrt_d
            ).reshape(-1, self.n_hand * self.n_board)  # [B, 70]

            l_move = (
                torch.einsum("bid,bjd->bij", self.move_from_q(board_tok), self.move_to_k(board_tok))
                * self._inv_sqrt_d
            ).reshape(-1, self.n_board * self.n_board)  # [B, 49]

            raw_logits = torch.cat(
                [l_global, l_buy, l_sell, l_activate, l_choose, l_play, l_mag, l_move], dim=-1
            ).float()

            mask_bool = action_mask.bool()
            if self.action_type_head is not None:
                pooled = torch.cat([g_tok, x.mean(dim=1)], dim=-1)
                type_logits = self.action_type_head(pooled).float()
                masked_logits = self._factor_logits(raw_logits, type_logits, mask_bool)
            else:
                masked_logits = raw_logits.masked_fill(~mask_bool, self.MASK_FILL)
            value = self.value_head(g_tok).squeeze(-1).float()
            placement_logits = self.placement_head(g_tok).float()
            return masked_logits, value, placement_logits

    @classmethod
    def _factor_logits(
        cls,
        raw_logits: torch.Tensor,
        type_logits: torch.Tensor,
        mask_bool: torch.Tensor,
    ) -> torch.Tensor:
        """Reparameterize 245 logits as log P(type) + log P(target | type) over legal actions.

        For groups with 0 legal actions in a row, feeds 0.0 into `log_softmax` before masking
        the result back to `MASK_FILL`, guaranteeing finite forward/backward gradients with zero
        `-inf - (-inf)` NaNs while keeping every head connected in the DDP autograd graph.
        """
        parts: list[torch.Tensor] = []
        for k, (start, end) in enumerate(cls.ACTION_GROUPS):
            x = raw_logits[:, start:end]
            g_mask = mask_bool[:, start:end]
            has_legal = g_mask.any(dim=-1, keepdim=True)
            fill = torch.full_like(x, cls.MASK_FILL)
            safe_x = torch.where(g_mask, x, fill)
            safe_x = torch.where(has_legal, safe_x, torch.zeros_like(x))
            log_p_target = F.log_softmax(safe_x, dim=-1)
            g_logits = log_p_target + type_logits[:, k : k + 1]
            parts.append(torch.where(g_mask, g_logits, fill))
        return torch.cat(parts, dim=-1)

    @classmethod
    def decompose_entropy(
        cls,
        logits: torch.Tensor,
        mask_bool: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decompose joint policy entropy into H(type) + sum_g P(type=g) * H(target | type=g).

        Both outputs are `[B]` fp32 tensors whose sum equals `Categorical(logits).entropy()`.
        """
        mask_b = mask_bool.bool()
        safe_logits = logits.float().masked_fill(~mask_b, cls.MASK_FILL)
        log_p_all = F.log_softmax(safe_logits, dim=-1)
        p_all = log_p_all.exp().masked_fill(~mask_b, 0.0)

        type_probs_list: list[torch.Tensor] = []
        cond_ent = torch.zeros(logits.shape[0], dtype=torch.float32, device=logits.device)
        for start, end in cls.ACTION_GROUPS:
            g_mask = mask_b[:, start:end]
            p_g = p_all[:, start:end]
            p_type = p_g.sum(dim=-1)  # [B]
            type_probs_list.append(p_type)

            # Conditional entropy H(target | type=g) = -sum_{a in g} (p_a / p_type) log(p_a / p_type)
            p_cond = p_g / p_type.unsqueeze(-1).clamp_min(1e-12)
            log_p_cond = torch.where(g_mask & (p_cond > 0.0), p_cond.clamp_min(1e-12).log(), torch.zeros_like(p_cond))
            h_g = -(p_cond * log_p_cond).sum(dim=-1)
            cond_ent = cond_ent + p_type * h_g

        type_probs = torch.stack(type_probs_list, dim=-1)  # [B, 14]
        log_type_probs = torch.where(type_probs > 0.0, type_probs.clamp_min(1e-12).log(), torch.zeros_like(type_probs))
        type_ent = -(type_probs * log_type_probs).sum(dim=-1)
        return type_ent, cond_ent

    @classmethod
    def masked_kl_divergence(
        cls,
        ref_logits: torch.Tensor,
        cur_logits: torch.Tensor,
        mask_bool: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact forward KL D_KL(pi_ref || pi_cur) over legal 245 actions plus type/target decomposition.

        Applies masked `F.log_softmax` over all 245 legal actions in FP32 FIRST so unnormalized
        `type_logits` offsets from `_factor_logits` cancel identically (Review Focus 1).
        Returns `(kl_total, kl_type, kl_target)` FP32 `[B]` tensors satisfying
        `kl_total == kl_type + kl_target` and `>= 0`, with finite gradients w.r.t. `cur_logits`.
        """
        with torch.amp.autocast(device_type=cur_logits.device.type, enabled=False):
            mask_b = mask_bool.bool()
            has_any = mask_b.any(dim=-1, keepdim=True)
            ref_f = ref_logits.float()
            cur_f = cur_logits.float()
            fill = torch.full_like(cur_f, cls.MASK_FILL)
            zeros = torch.zeros_like(cur_f)

            ref_safe = torch.where(has_any, torch.where(mask_b, ref_f, fill), zeros)
            cur_safe = torch.where(has_any, torch.where(mask_b, cur_f, fill), zeros)

            log_p_ref = F.log_softmax(ref_safe, dim=-1)
            log_p_cur = F.log_softmax(cur_safe, dim=-1)
            p_ref = torch.where(mask_b, log_p_ref.exp(), zeros)

            diff_all = torch.where(mask_b, log_p_ref - log_p_cur, zeros)
            kl_total = (p_ref * diff_all).sum(dim=-1).clamp_min(0.0)

            bsz = cur_f.shape[0]
            zero_b = torch.zeros(bsz, dtype=torch.float32, device=cur_f.device)
            kl_type = torch.zeros(bsz, dtype=torch.float32, device=cur_f.device)
            kl_target = torch.zeros(bsz, dtype=torch.float32, device=cur_f.device)

            for start, end in cls.ACTION_GROUPS:
                g_mask = mask_b[:, start:end]
                has_g = g_mask.any(dim=-1)
                g_fill = fill[:, start:end]
                g_zeros = zeros[:, start:end]

                ref_g_safe = torch.where(has_g.unsqueeze(-1), torch.where(g_mask, log_p_ref[:, start:end], g_fill), g_zeros)
                cur_g_safe = torch.where(has_g.unsqueeze(-1), torch.where(g_mask, log_p_cur[:, start:end], g_fill), g_zeros)
                log_p_ref_g = torch.where(has_g, torch.logsumexp(ref_g_safe, dim=-1), zero_b)
                log_p_cur_g = torch.where(has_g, torch.logsumexp(cur_g_safe, dim=-1), zero_b)

                p_ref_slice = p_ref[:, start:end]
                p_ref_g = p_ref_slice.sum(dim=-1)
                kl_type = kl_type + torch.where(has_g, p_ref_g * (log_p_ref_g - log_p_cur_g), zero_b)

                diff_cond = (log_p_ref[:, start:end] - log_p_ref_g.unsqueeze(-1)) - (
                    log_p_cur[:, start:end] - log_p_cur_g.unsqueeze(-1)
                )
                diff_cond = torch.where(g_mask, diff_cond, g_zeros)
                kl_target = kl_target + (p_ref_slice * diff_cond).sum(dim=-1)

            kl_type = kl_type.clamp_min(0.0)
            kl_target = kl_target.clamp_min(0.0)
            return kl_total, kl_type, kl_target

    @classmethod
    def hierarchical_argmax(cls, logits: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        """Select action type with highest total probability, then argmax legal target within that type."""
        mask_b = mask_bool.bool()
        if not bool(mask_b.any(dim=-1).all()):
            raise ValueError("hierarchical_argmax received an all-False action_mask row")
        neg_inf_logits = logits.float().masked_fill(~mask_b, float("-inf"))
        probs = torch.softmax(neg_inf_logits, dim=-1).masked_fill(~mask_b, 0.0)
        bsz = neg_inf_logits.shape[0]

        group_probs = torch.stack(
            [probs[:, start:end].sum(dim=-1) for start, end in cls.ACTION_GROUPS],
            dim=-1,
        )  # [B, 14]
        best_group = group_probs.argmax(dim=-1)  # [B]

        # Build [B, 14] per-group argmax indices (global action id) using -inf for illegal entries
        group_best_actions = torch.stack(
            [neg_inf_logits[:, start:end].argmax(dim=-1) + start for start, end in cls.ACTION_GROUPS],
            dim=-1,
        )  # [B, 14]
        return group_best_actions[torch.arange(bsz, device=logits.device), best_group]

    def act(
        self,
        batch: Mapping[str, torch.Tensor],
        action_mask: torch.Tensor,
        deterministic: bool = False,
        greedy_mode: str = "joint",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, _ = self.forward(batch, action_mask)
        # Always construct distribution in fp32
        dist = torch.distributions.Categorical(logits=logits.float())
        if deterministic:
            if greedy_mode == "hierarchical":
                action = self.hierarchical_argmax(logits, action_mask)
            elif greedy_mode == "joint":
                action = logits.argmax(dim=-1)
            else:
                raise ValueError(f"Unsupported greedy_mode: {greedy_mode!r} (expected 'joint' or 'hierarchical')")
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action).float()
        return action, log_prob, value

    def evaluate_actions(
        self,
        batch: Mapping[str, torch.Tensor],
        action_mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, placement_logits = self.forward(batch, action_mask)
        dist = torch.distributions.Categorical(logits=logits.float())
        log_prob = dist.log_prob(actions).float()
        entropy = dist.entropy().float()
        return log_prob, entropy, value, placement_logits
