import pytest
import torch
import taverngym

from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter


def test_param_counts_small_and_paper():
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    adapter = ObsAdapter(taverngym.layout())
    small = EntityTransformerPolicy(
        ModelConfig.from_yaml("configs/model_small.yaml"),
        adapter.dims,
        static_meta,
        text_emb,
    )
    paper = EntityTransformerPolicy(
        ModelConfig.from_yaml("configs/model_paper.yaml"),
        adapter.dims,
        static_meta,
        text_emb,
    )
    n_small = sum(p.numel() for p in small.parameters() if p.requires_grad)
    n_paper = sum(p.numel() for p in paper.parameters() if p.requires_grad)
    assert 2_000_000 <= n_small <= 6_000_000, f"small params={n_small}"
    assert 14_000_000 <= n_paper <= 22_000_000, f"paper params={n_paper}"


def test_mask_zero_leak_single_legal_and_ratio_unity():
    env = taverngym.BatchEnv(n_games=8, seed=1, controlled=(0,), threads=2)
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(
        ModelConfig.from_yaml("configs/model_small.yaml"),
        adapter.dims,
        static_meta,
        text_emb,
    )
    model.eval()
    obs = env.observe()
    batch = adapter.encode_batch(obs["features"], obs["cards"])
    mask = torch.from_numpy(obs["action_mask"])
    # Edge case: single legal action (Review Focus #1)
    mask[0] = False
    mask[0, 0] = True
    # Edge case: all-zero obs row with single legal action
    for k in batch:
        batch[k][1] = 0
    mask[1] = False
    mask[1, 3] = True

    logits, val, pl = model(batch, mask)
    assert logits.shape == (8, 245) and logits.dtype == torch.float32
    assert val.shape == (8,) and val.dtype == torch.float32
    assert pl.shape == (8, 8) and pl.dtype == torch.float32
    probs = torch.softmax(logits, dim=-1)
    assert torch.all(probs[~mask] == 0.0)
    assert torch.isclose(probs[0, 0], torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(probs[1, 3], torch.tensor(1.0), atol=1e-6)

    with torch.no_grad():
        actions, old_lp, _ = model.act(batch, mask)
    new_lp, ent, _, _ = model.evaluate_actions(batch, mask, actions)
    ratio = torch.exp(new_lp - old_lp)
    assert torch.max(torch.abs(ratio - 1.0)).item() < 1e-4
    assert torch.isfinite(ent).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for amp_bf16 parity test")
def test_cuda_amp_bf16_rollout_evaluate_ratio_unity():
    device = torch.device("cuda")
    env = taverngym.BatchEnv(n_games=8, seed=2, controlled=(0,), threads=2)
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(
        ModelConfig.from_yaml("configs/model_small.yaml"),
        adapter.dims,
        static_meta,
        text_emb,
    ).to(device)
    model.eval()
    obs = env.observe()
    batch = adapter.encode_batch(obs["features"], obs["cards"], device=device)
    mask = torch.from_numpy(obs["action_mask"]).to(device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        actions, old_lp, _ = model.act(batch, mask)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        new_lp, ent, _, _ = model.evaluate_actions(batch, mask, actions)
    assert old_lp.dtype == torch.float32 and new_lp.dtype == torch.float32
    ratio = torch.exp(new_lp - old_lp)
    assert torch.max(torch.abs(ratio - 1.0)).item() < 1e-4
    assert torch.isfinite(ent).all()
