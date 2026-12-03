"""Toy masked-action PPO correctness regression test (proves PPO + GAE + mask converges cleanly)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from autotavern_rl.episode_buffer import RolloutBatch, finalize_episode
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step


class _ToyMaskedPolicy(nn.Module):
    """Minimal 245-action masked policy with identical API to EntityTransformerPolicy."""

    def __init__(self, obs_dim: int = 8, n_actions: int = 245) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.pi = nn.Linear(64, n_actions)
        self.vf = nn.Linear(64, 1)
        self.pl = nn.Linear(64, 8)

    def forward(self, batch, action_mask):
        h = self.net(batch["x"])
        logits = self.pi(h).float().masked_fill(~action_mask.bool(), -1e9)
        return logits, self.vf(h).squeeze(-1).float(), self.pl(h).float()

    def act(self, batch, action_mask, deterministic=False):
        logits, val, _ = self.forward(batch, action_mask)
        dist = torch.distributions.Categorical(logits=logits)
        act = logits.argmax(dim=-1) if deterministic else dist.sample()
        return act, dist.log_prob(act).float(), val

    def evaluate_actions(self, batch, action_mask, actions):
        logits, val, pl = self.forward(batch, action_mask)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(actions).float(), dist.entropy().float(), val, pl


class _IdentityAdapter:
    def encode_batch(self, features, cards, device=None):
        t = torch.from_numpy(np.asarray(features, dtype=np.float32))
        if device is not None:
            t = t.to(device)
        return {"x": t}


def _collect_toy_batch(model, rng: np.random.Generator, n_episodes: int = 128) -> RolloutBatch:
    """2-step masked choice game: legal actions are {0, 1, 2, 3}; optimal action equals obs context id."""
    feats, masks, acts, lps, vals, rets, advs, pls, has_pls = [], [], [], [], [], [], [], [], []
    total_r = 0.0
    for _ in range(n_episodes):
        ctx = int(rng.integers(0, 4))
        ep_f, ep_m, ep_a, ep_lp, ep_v, ep_r = [], [], [], [], [], []
        score = 0.0
        for step in range(2):
            x = np.zeros(8, dtype=np.float32)
            x[ctx] = 1.0
            x[4 + step] = 1.0
            m = np.zeros(245, dtype=bool)
            m[:4] = True
            with torch.no_grad():
                a_t, lp_t, v_t = model.act(
                    {"x": torch.from_numpy(x[None])},
                    torch.from_numpy(m[None]),
                )
            a = int(a_t.item())
            if a == ctx:
                score += 1.0
            ep_f.append(x)
            ep_m.append(m)
            ep_a.append(a)
            ep_lp.append(float(lp_t.item()))
            ep_v.append(float(v_t.item()))
            ep_r.append(0.0)
        # Distinct optimal values per context so Var(returns) > 0 even after policy converges
        ctx_win = (0.4, 0.6, 0.8, 1.0)[ctx]
        term_r = ctx_win if score == 2.0 else (-1.0 if score == 0.0 else 0.0)
        placement = (4 - ctx) if score == 2.0 else (8 if score == 0.0 else 6)
        ep_r[-1] = term_r
        total_r += 1.0 if score == 2.0 else 0.0
        fin = finalize_episode(np.asarray(ep_r, np.float32), np.asarray(ep_v, np.float32), placement)
        feats.append(np.stack(ep_f))
        masks.append(np.stack(ep_m))
        acts.append(np.asarray(ep_a, np.int64))
        lps.append(np.asarray(ep_lp, np.float32))
        vals.append(np.asarray(ep_v, np.float32))
        rets.append(fin["returns"])
        advs.append(fin["advantages"])
        pls.append(fin["placements"])
        has_pls.append(fin["has_placement"])

    return RolloutBatch(
        features=np.concatenate(feats),
        cards=np.zeros((len(feats) * 2, 1), dtype=np.int32),
        action_mask=np.concatenate(masks),
        actions=np.concatenate(acts),
        old_log_probs=np.concatenate(lps),
        values=np.concatenate(vals),
        returns=np.concatenate(rets),
        advantages=np.concatenate(advs),
        placements=np.concatenate(pls),
        has_placement=np.concatenate(has_pls),
        stats={"mean_reward": total_r / n_episodes},
    )


def test_ppo_converges_on_masked_toy_env():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = _ToyMaskedPolicy()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    adapter = _IdentityAdapter()
    cfg = TrainConfig(
        minibatch_size=256,
        micro_batch_size=128,
        epochs=2,
        entropy_coef=0.005,
        value_coef=0.5,
        aux_coef=0.1,
        target_kl=0.1,
        kl_abort_mult=5.0,
    )

    last_metrics = {}
    last_reward = -1.0
    for _ in range(35):
        batch = _collect_toy_batch(model, rng, n_episodes=128)
        last_reward = batch.stats["mean_reward"]
        last_metrics = ppo_update_step(
            model=model,
            optimizer=opt,
            batch=batch,
            adapter=adapter,
            cfg=cfg,
            device=torch.device("cpu"),
            rank=0,
            world_size=1,
        )

    assert last_reward > 0.85, f"PPO failed to converge on toy env: mean_reward={last_reward}"
    assert last_metrics["explained_variance"] > 0.5
    assert last_metrics["placement_acc"] > 0.85
    assert last_metrics["first_mb_ratio_max_err"] < 1e-4
