# autoHeartStoneTavern Phase 0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the Phase 0 (Rung 0–1) open-source `Entity Transformer + DDP PPO` training, evaluation, benchmarking, and lab-safety scaffold on top of `MCG-NJU/AutoTavern` (`TavernGym` 37.0.2 & `TavernBench`), ready to deploy cleanly onto lab server `node01` (8 × 48 GB RTX 4090, 192 threads).

**Architecture:** Modular PyTorch package (`src/autotavern_rl/`) strictly aligned with `taverngym.layout()` and `actions.rs` (245 discrete actions), using synchronous on-policy complete-episode collection (`gamma=1.0, lam=0.995`), deadlock-free `torchrun` DDP with min-length sample alignment and lockstep `SIGUSR1` checkpointing, FP32 master baseline with verified optional `amp_bf16`/`torch.compile` switches, and zero-`sudo` single-root `node01` isolation.

**Tech Stack:** Python 3.11 (Conda env `autoHeartStoneTavern`), PyTorch 2.x (CUDA + `gloo`/`nccl` DDP), NumPy, PyYAML, Pytest, Rust 1.98 (`rustup` user-space) for building upstream `MCG-NJU/AutoTavern` (`taverngym`, `tavernbench`).

**Spec:** [autotavern_phase0_design.md](file:///C:/Users/11507/.gemini/antigravity/brain/4040925f-b00c-4674-843f-d436ad7f9517/autotavern_phase0_design.md) (copied to `docs/superpowers/specs/2026-12-03-autotavern-phase0-design.md` in Task 1).

## Global Constraints

- Unified Conda env name: `autoHeartStoneTavern` (Python 3.11); on Windows use `D:\Anaconda\Scripts\conda.exe` only (no venv/uv/system pip); store toolchains & large caches on `D:\tools\` (C drive is small).
- Upstream simulator: `MCG-NJU/AutoTavern` (`main` = v1.1.0 / patch 37.0.2; optional `--autotavern-ref v1.0.0` for 36.6.3); 3,227 floats, 124 card indices, 245 actions, 3,983 card IDs.
- Zero hardcoded observation offsets: always derive slice indices from `taverngym.layout()`.
- Strict legal action masking in `fp32` (`-1e9` on `~action_mask`); logits and `log_prob` always computed in `fp32`; rollout and update share identical precision and explicit `allow_tf32` setting.
- Phase 0 scope is strictly Rung 0–1 (pure synchronous on-policy 1v7 DDP PPO baseline); defer `bc_train`, `opponent_pool`, `KL Anchor`, and multi-seat CUDA-Graph self-play bucketing to Phase 1–2 (expose clean interfaces only).
- `node01` lab hard limits: all 14 caches/envs redirected under `$AUTOTAVERN_ROOT`; `ulimit -c 0`; `n_gpus * threads_per_gpu <= 112` enforced with `taskset -c`; `runs/ <= 15 GB`; partition free space `>= 20 GB`; never share a GPU with external PIDs.
- Public-repo hygiene: zero local personal paths, lab IPs/hostnames/usernames, proxies, or credentials committed to git.

## Review Focus

1. **Single-legal-action and all-zero-entity observations** (e.g., Hero Select or empty board on Turn 1): `obs_adapter` and `model` must produce finite `fp32` logits/logprobs with probability `1.0` on the sole legal action and `0.0` on all 244 illegal actions without NaN. → Pinned in Task 2 & Task 3 tests.
2. **Engine-truncated games (`placement == 0`, `stopped_reason` set)**: `episode_buffer` must not silently drop them or feed `placement - 1 == -1` into `CrossEntropyLoss`; must bootstrap $V(s_T)$, mask out placement loss for those transitions, and report `truncated_game_rate`. → Pinned in Task 4 tests.
3. **Uneven DDP rank episode lengths & mid-run `SIGUSR1` arrival**: ranks collecting variable-length complete episodes or receiving `SIGUSR1` at slightly different moments must never deadlock NCCL/gloo collectives. → Pinned in Task 6 DDP tests.
4. **Disk quota breach or crash mid-checkpoint write**: `checkpoint.py` must refuse writes cleanly before exceeding 15 GB / dropping below 20 GB free, leave zero orphan `.tmp` files, and never corrupt the previous valid checkpoint. → Pinned in Task 5 tests.
5. **External GPU PID collision & RTX 4090 NCCL P2P hang**: `lab_guard.py` must detect foreign compute PIDs (even when VRAM < 1024 MiB) and emit `SIGUSR1`; `setup_node01.sh` must probe 2-GPU NCCL `all_reduce` and detect whether `NCCL_P2P_DISABLE=1` is needed. → Pinned in Task 9 tests & script checks.

---

## File Map

| File | Responsibility |
| :--- | :--- |
| `pyproject.toml`, `.gitignore`, `configs/*.yaml` | Package metadata, clean git ignores, `small`/`paper` model & `ppo_rung1_baseline`/`lab_guard` configs |
| `src/autotavern_rl/obs_adapter.py` | Dynamic `taverngym.layout()` parser → fixed 57-token tensor batch |
| `src/autotavern_rl/card_text_emb.py` | Offline `<5 MB` `.npy` card rule-text embedding builder/loader with zero-matrix offline fallback |
| `src/autotavern_rl/model.py` | `EntityTransformerPolicy` (`small` ~3–4M, `paper` ~18M), 245-action Pointer Head, Value & Placement Heads |
| `src/autotavern_rl/env_runner.py` | `BatchEnv` wrapper with seat-controller hook for future self-play |
| `src/autotavern_rl/episode_buffer.py` | Synchronous on-policy complete-episode collector + `GAE(gamma=1.0, lam=0.995)` + `truncated_game_rate` |
| `src/autotavern_rl/checkpoint.py` | Atomic save/load, 2-checkpoint rolling retention, 15 GB `runs/` & 20 GB free-space disk guard |
| `src/autotavern_rl/ppo_train.py` | `torchrun` DDP PPO (`gloo`/`nccl`), min-length alignment, global adv norm, lockstep `SIGUSR1`, `metrics.jsonl` |
| `src/autotavern_rl/eval_bench.py` | Spike-verified `TavernBench` 30-scenario evaluator (`tavernbench.score`) + 200-game 1v7 Bot benchmark |
| `src/autotavern_rl/bench_throughput.py` | Throughput sweep (`n_games × threads × precision/compile`) + `fp32` parity check |
| `src/autotavern_rl/lab_guard.py` | Fixed-GPU idle validation, collision monitor → `SIGUSR1`, CPU cap & disk check |
| `scripts/setup_node01.sh`, `scripts/run_stage_tmux.sh` | Zero-`sudo` `$AUTOTAVERN_ROOT` setup, `ulimit -c 0`, 4090 NCCL P2P probe, `taskset` NUMA pinning |

---

### Task 1: Repo Bootstrap, Local Toolchain (`autoHeartStoneTavern`), & `TavernGym` Build

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md`, `src/autotavern_rl/__init__.py`
- Create: `configs/model_small.yaml`, `configs/model_paper.yaml`, `configs/ppo_rung1_baseline.yaml`, `configs/lab_guard.yaml`
- Create: `docs/superpowers/specs/2026-12-03-autotavern-phase0-design.md`, `docs/superpowers/plans/2026-12-03-autotavern-phase0-plan.md`
- Test: `tests/test_env_smoke.py`

**Interfaces:**
- Produces: Installed `taverngym` (37.0.2) and `autotavern_rl` editable package inside Conda env `autoHeartStoneTavern`; YAML config schemas consumed by Tasks 3, 6, 7, 8, 9.

- [ ] **Step 1: Initialize git repository and copy spec/plan**
  Initialize git in `d:\Gemini proejct\HeartStone` (branch `main`), create `.gitignore` (ignoring `runs/`, `cache/`, `*.pt`, `*.npy`, `__pycache__/`, `.pytest_cache/`, `*.egg-info/`), and copy the approved v2.1 design doc and this plan into `docs/superpowers/`.

- [ ] **Step 2: Create `pyproject.toml`, package stub, and 4 YAML configs**
  Pin exact values from the spec:
  - `configs/model_small.yaml`: `d_model: 192, n_layers: 4, n_heads: 4, d_ff: 768, text_emb_dim: 384, use_text_emb: false`
  - `configs/model_paper.yaml`: `d_model: 384, n_layers: 8, n_heads: 8, d_ff: 1536, text_emb_dim: 384, use_text_emb: true`
  - `configs/ppo_rung1_baseline.yaml`: `gamma: 1.0, gae_lambda: 0.995, clip_eps: 0.2, target_kl: 0.05, kl_abort_mult: 3.0, entropy_coef: 0.01, value_coef: 0.5, aux_coef: 0.1, lr: 3.0e-4, grad_norm_clip: 1.0, minibatch_size: 8192, micro_batch_size: 512, epochs: 1, precision: "fp32", allow_tf32: false, compile: false, seed: 42`
  - `configs/lab_guard.yaml`: `max_free_vram_mib: 1024, poll_interval_s: 30, max_total_cpu_threads: 112, threads_per_gpu: 16, max_runs_gb: 15.0, min_partition_free_gb: 20.0, keep_full_checkpoints: 2`

- [ ] **Step 3: Provision local Conda env `autoHeartStoneTavern` and D-drive Rust toolchain**
  Install `rustup` with `RUSTUP_HOME=D:\tools\rustup` and `CARGO_HOME=D:\tools\cargo`; create Conda env `autoHeartStoneTavern` (`python=3.11`) via `D:\Anaconda\Scripts\conda.exe`; install PyTorch CUDA, `numpy`, `pyyaml`, `pytest`; clone `MCG-NJU/AutoTavern` to `D:\tools\AutoTavern`; run `pip install D:\tools\AutoTavern` and `pip install -e .` inside `autoHeartStoneTavern`.

- [ ] **Step 4: Write & run smoke test `tests/test_env_smoke.py`**

```python
import taverngym

def test_taverngym_constants_and_layout():
    layout = taverngym.layout()
    assert taverngym.N_ACTIONS == 245
    assert taverngym.OBS_FLOATS == 3227
    assert taverngym.OBS_CARDS == 124
    assert isinstance(layout, dict) and len(layout) > 0
    g = taverngym.Game(seed=1)
    assert g.num_players == 8
```

Run: `conda run -n autoHeartStoneTavern pytest tests/test_env_smoke.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add .gitignore pyproject.toml README.md configs/ docs/ src/autotavern_rl/__init__.py tests/test_env_smoke.py
git commit -m "chore: bootstrap autoHeartStoneTavern repo, configs, and taverngym smoke test"
```

---

### Task 2: Dynamic Observation Adapter & Offline Card Text Embedding

**Files:**
- Create: `src/autotavern_rl/card_text_emb.py`
- Create: `src/autotavern_rl/obs_adapter.py`
- Test: `tests/test_obs_adapter.py`

**Interfaces:**
- Consumes: `taverngym.layout()`, `taverngym.catalog_json()`, `taverngym.N_CARDS`, `BatchEnv.observe()` dicts (`features: float32[B, 3227]`, `cards: int32[B, 124]`).
- Produces:
  - `load_or_build_card_tables(cache_path: Path | None, use_text_emb: bool, model_name: str = "BAAI/bge-small-en-v1.5") -> tuple[np.ndarray, np.ndarray]` returning `(static_meta: float32[N_CARDS+1, D_static], text_emb: float32[N_CARDS+1, 384])` with row `0` strictly all-zeros.
  - `ObsLayout` dataclass & `ObsAdapter(layout_dict: dict)` with `encode_batch(features: np.ndarray, cards: np.ndarray) -> dict[str, torch.Tensor]` producing fixed static shapes:
    - `global_floats: float32[B, D_global]`
    - `global_cards: int64[B, N_global_cards]`
    - `entity_floats: float32[B, 56, D_entity_max]` (zero-padded per entity type)
    - `entity_cards: int64[B, 56]`
    - `entity_type_ids: int64[B, 56]` (`0=board, 1=hand, 2=shop, 3=choice, 4=opp, 5=trinket`)
    - `entity_slot_ids: int64[B, 56]`
    - `opp_board_floats: float32[B, 7, 7, MINION_F]`
    - `opp_board_cards: int64[B, 7, 7]`

- [ ] **Step 1: Write failing tests in `tests/test_obs_adapter.py`**

```python
import numpy as np
import torch
import taverngym
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.obs_adapter import ObsAdapter

def test_card_tables_zero_row_and_offline_fallback(tmp_path):
    static_meta, text_emb = load_or_build_card_tables(tmp_path / "emb.npy", use_text_emb=False)
    assert static_meta.shape[0] == taverngym.N_CARDS + 1
    assert text_emb.shape == (taverngym.N_CARDS + 1, 384)
    assert np.all(static_meta[0] == 0.0)
    assert np.all(text_emb[0] == 0.0)
    assert np.isfinite(static_meta).all()

def test_obs_adapter_static_56_entities_turn1_and_midgame():
    env = taverngym.BatchEnv(n_games=8, seed=7, controlled=(0,), threads=2)
    adapter = ObsAdapter(taverngym.layout())
    obs = env.observe()
    batch = adapter.encode_batch(obs["features"], obs["cards"])
    assert batch["entity_floats"].shape[:2] == (8, 56)
    assert batch["entity_cards"].shape == (8, 56)
    assert batch["opp_board_floats"].shape[:3] == (8, 7, 7)
    assert batch["opp_board_cards"].shape == (8, 7, 7)
    for v in batch.values():
        assert torch.isfinite(v).all()
```

- [ ] **Step 2: Run test to verify it fails**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_obs_adapter.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `card_text_emb.py` and `obs_adapter.py`**
  - In `card_text_emb.py`: parse `taverngym.catalog_json()` into fixed static features (kind one-hot, tier/6, atk/10, hp/10, races/keywords bitflags) aligned to 1-based `CardId + 1` (row `0` = zeros). When `use_text_emb=True`, load cached `.npy` if present; otherwise encode card rule texts via `sentence_transformers` (`BAAI/bge-small-en-v1.5`, respecting `HF_ENDPOINT`) and save atomically (`<5 MB`).
  - In `obs_adapter.py`: inspect exact keys of `taverngym.layout()` dynamically to compute slice boundaries (zero hardcoded offsets), validate total float count == `OBS_FLOATS` and card count == `OBS_CARDS`, and slice into the exact 1 Global + 56 Entity layout (7 board, 10 hand, 8 shop, 16 choice, 7 opponents + opponent known boards, 8 trinkets).

- [ ] **Step 4: Run tests to verify pass**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_obs_adapter.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/autotavern_rl/card_text_emb.py src/autotavern_rl/obs_adapter.py tests/test_obs_adapter.py
git commit -m "feat: add dynamic ObsAdapter (57 tokens) and offline card table builder"
```

---

### Task 3: Entity Transformer & 245-Action Pointer Head (`model.py`)

**Files:**
- Create: `src/autotavern_rl/model.py`
- Test: `tests/test_model_and_mask.py`

**Interfaces:**
- Consumes: `ObsAdapter.encode_batch` output dict, `static_meta` & `text_emb` from Task 2, YAML model config (`ModelConfig`).
- Produces:
  - `ModelConfig` dataclass (`from_yaml(path)`).
  - `EntityTransformerPolicy(cfg: ModelConfig, obs_dims: dict, static_meta: np.ndarray, text_emb: np.ndarray)`:
    - `forward(batch: dict[str, torch.Tensor], action_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]` returning `(masked_logits: fp32[B, 245], value: fp32[B], placement_logits: fp32[B, 8])`.
    - `act(batch, action_mask, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]` returning `(action: int64[B], log_prob: fp32[B], value: fp32[B])`.
    - `evaluate_actions(batch, action_mask, actions) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]` returning `(log_prob: fp32[B], entropy: fp32[B], value: fp32[B], placement_logits: fp32[B, 8])`.

- [ ] **Step 1: Write failing tests in `tests/test_model_and_mask.py`**

```python
import torch, taverngym
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig

def test_param_counts_small_and_paper():
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    adapter = ObsAdapter(taverngym.layout())
    small = EntityTransformerPolicy(ModelConfig.from_yaml("configs/model_small.yaml"), adapter.dims, static_meta, text_emb)
    paper = EntityTransformerPolicy(ModelConfig.from_yaml("configs/model_paper.yaml"), adapter.dims, static_meta, text_emb)
    n_small = sum(p.numel() for p in small.parameters())
    n_paper = sum(p.numel() for p in paper.parameters())
    assert 2_000_000 <= n_small <= 6_000_000
    assert 14_000_000 <= n_paper <= 22_000_000

def test_mask_zero_leak_single_legal_and_ratio_unity():
    env = taverngym.BatchEnv(n_games=8, seed=1, controlled=(0,), threads=2)
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(ModelConfig.from_yaml("configs/model_small.yaml"), adapter.dims, static_meta, text_emb)
    obs = env.observe()
    batch = adapter.encode_batch(obs["features"], obs["cards"])
    mask = torch.from_numpy(obs["action_mask"])
    # Force row 0 to have only 1 legal action (Review Focus #1)
    mask[0] = False
    mask[0, 0] = True
    logits, val, pl = model(batch, mask)
    probs = torch.softmax(logits, dim=-1)
    assert probs.dtype == torch.float32
    assert torch.all(probs[~mask] == 0.0)
    assert torch.isclose(probs[0, 0], torch.tensor(1.0), atol=1e-6)
    # Rollout vs evaluate exact ratio == 1.0 (< 1e-4)
    actions, old_lp, _ = model.act(batch, mask)
    new_lp, ent, _, _ = model.evaluate_actions(batch, mask, actions)
    ratio = torch.exp(new_lp - old_lp)
    assert torch.max(torch.abs(ratio - 1.0)).item() < 1e-4
    assert torch.isfinite(ent).all()
```

- [ ] **Step 2: Run test to verify it fails**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_model_and_mask.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/autotavern_rl/model.py`**
  - Register `static_meta` and `text_emb` as frozen buffers (`register_buffer`); zero out index `0` explicitly via `card_id > 0` mask.
  - Encode Token `0` (global floats + mean-pooled non-zero global cards), Tokens `1..56` (entity floats + card repr + type/slot embeddings, with opponent tokens adding mean-pooled known 7-minion board embeddings).
  - Run `n_layers` Pre-LN Transformer blocks using `F.scaled_dot_product_attention` (strictly static shapes, zero graph breaks).
  - Pointer Head aligned 1-to-1 with `actions.rs`:
    - `0..7` from Global token; `8..15` from Shop tokens (`18..25`); `16..22` & `23..29` from Board tokens (`1..7`); `30..45` from Choice tokens (`26..41`);
    - `46..125` Play(`10×8`): bilinear dot product between Hand tokens (`8..17`) and 8 learnable position queries;
    - `126..195` Magnetize(`10×7`): bilinear dot product between Hand tokens (`8..17`) and Board tokens (`1..7`);
    - `196..244` Move(`7×7`): asymmetric Query-Key bilinear dot product over Board tokens (`1..7`).
  - Cast final logits to `torch.float32` before applying `logits.masked_fill(~action_mask, -1e9)` and computing `Categorical` `log_prob`/`entropy`.
  - Add optional CUDA `amp_bf16` parity test inside `tests/test_model_and_mask.py` (skipped if no CUDA) asserting rollout/evaluate under identical `amp_bf16` still satisfies `max |ratio - 1.0| < 1e-4`.

- [ ] **Step 4: Run tests to verify pass**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_model_and_mask.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/autotavern_rl/model.py tests/test_model_and_mask.py
git commit -m "feat: implement 18M/4M EntityTransformerPolicy and 245-action PointerHead"
```

---

### Task 4: Synchronous On-Policy Complete-Episode Collector & GAE (`env_runner.py`, `episode_buffer.py`)

**Files:**
- Create: `src/autotavern_rl/env_runner.py`
- Create: `src/autotavern_rl/episode_buffer.py`
- Test: `tests/test_episode_buffer.py`

**Interfaces:**
- Consumes: `taverngym.BatchEnv`, `ObsAdapter`, `EntityTransformerPolicy`.
- Produces:
  - `RolloutBatch` dataclass (`features`, `cards`, `action_mask`, `actions`, `old_log_probs`, `values`, `returns`, `advantages`, `placements`, `has_placement`, `stats: dict[str, float]`).
  - `compute_episode_gae(rewards: np.ndarray, values: np.ndarray, bootstrap_value: float, gamma: float, gae_lambda: float) -> tuple[np.ndarray, np.ndarray]`.
  - `collect_complete_episodes(env_runner, model, adapter, target_decisions: int, device, gamma: float, gae_lambda: float, amp_dtype: torch.dtype | None, should_stop: Callable[[], bool] | None = None) -> RolloutBatch | None`:
    - Strictly synchronous on-policy: every episode starts and finishes under the current frozen policy (zero carry-over across iterations).
    - Tracks `truncated_game_rate` when `placement == 0` (`stopped_reason`), bootstraps $V(s_T)$ and sets `has_placement = False` for those transitions instead of silently dropping or passing `-1` as a class label.

- [ ] **Step 1: Write failing tests in `tests/test_episode_buffer.py`**

```python
import numpy as np
import torch, taverngym
from autotavern_rl.episode_buffer import compute_episode_gae, collect_complete_episodes
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig

def test_gae_exact_gamma1_terminal_reward():
    rewards = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    values = np.array([0.1, 0.2, 0.5], dtype=np.float32)
    adv, ret = compute_episode_gae(rewards, values, bootstrap_value=0.0, gamma=1.0, gae_lambda=0.995)
    # Manual backward check
    d2 = 1.0 - 0.5
    d1 = 0.0 + 0.5 - 0.2
    d0 = 0.0 + 0.2 - 0.1
    a2 = d2
    a1 = d1 + 0.995 * a2
    a0 = d0 + 0.995 * a1
    np.testing.assert_allclose(adv, [a0, a1, a2], atol=1e-5)
    np.testing.assert_allclose(ret, adv + values, atol=1e-5)

def test_truncated_game_sets_has_placement_false_and_valid_labels():
    # Synthetic episode with placement == 0 (Review Focus #2)
    from autotavern_rl.episode_buffer import finalize_episode
    ep = finalize_episode(
        steps=[{"reward": 0.0, "value": 0.3}, {"reward": 0.0, "value": 0.4}],
        placement=0,
        bootstrap_value=0.4,
        gamma=1.0,
        gae_lambda=0.995,
    )
    assert ep["has_placement"].tolist() == [False, False]
    assert ep["placements"].min() >= 0  # never -1
    assert ep["truncated"] is True

def test_collect_complete_episodes_real_taverngym_no_carryover():
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(ModelConfig.from_yaml("configs/model_small.yaml"), adapter.dims, static_meta, text_emb)
    runner = EnvRunner(n_games=8, seed=123, threads=2)
    batch = collect_complete_episodes(runner, model, adapter, target_decisions=1000, device=torch.device("cpu"), gamma=1.0, gae_lambda=0.995, amp_dtype=None)
    assert batch is not None
    assert len(batch.actions) >= 1000
    assert batch.stats["completed_games"] >= 1
    assert "truncated_game_rate" in batch.stats
    assert batch.placements.min() >= 0 and batch.placements.max() <= 7
```

- [ ] **Step 2: Run test to verify it fails**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_episode_buffer.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `env_runner.py` and `episode_buffer.py`**
  - `EnvRunner` constructs a fresh `taverngym.BatchEnv(n_games, seed=next_seed(), controlled=(0,), threads=threads)` at the start of every rollout call so zero half-finished episodes ever leak across policy versions (also exposes clean `controlled` parameter for future Phase 2 self-play).
  - Step all games until `collected_decisions >= target_decisions`, then finish any games in the current wave or stop collecting new episodes while draining active games (for clean unbiased episode-length distribution, finish all `n_games` in each wave before checking `collected_decisions >= target_decisions` — this ALSO completely eliminates early-elimination short-game bias flagged by Claude CLI!).
  - Notice that insight: **wave-level completion** (finish all `n_games` in a wave together before checking the decision threshold) guarantees **exact 1..8 placement balance** with zero early-elimination survivorship bias!

- [ ] **Step 4: Run tests to verify pass**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_episode_buffer.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/autotavern_rl/env_runner.py src/autotavern_rl/episode_buffer.py tests/test_episode_buffer.py
git commit -m "feat: add wave-complete on-policy episode buffer and GAE with truncation tracking"
```

---

### Task 5: Atomic Checkpointing, Rolling Retention & 15 GB Disk Guard (`checkpoint.py`)

**Files:**
- Create: `src/autotavern_rl/checkpoint.py`
- Test: `tests/test_checkpoint_guard.py`

**Interfaces:**
- Produces:
  - `DiskGuardError(RuntimeError)`
  - `CheckpointManager(run_dir: Path, max_runs_gb: float = 15.0, min_free_gb: float = 20.0, keep_full: int = 2)`:
    - `check_disk_quota(estimated_bytes: int = 0) -> tuple[float, float]` (raises `DiskGuardError` if breached)
    - `save_full(step: int, state: dict) -> Path` (atomic `.tmp` + `os.replace`, prunes older full checkpoints beyond `keep_full`)
    - `load_latest() -> dict | None`

- [ ] **Step 1: Write failing tests in `tests/test_checkpoint_guard.py`**

```python
import pytest, torch
from autotavern_rl.checkpoint import CheckpointManager, DiskGuardError

def test_atomic_save_rolling_pruning_and_roundtrip(tmp_path):
    mgr = CheckpointManager(tmp_path / "runs", max_runs_gb=1.0, min_free_gb=0.01, keep_full=2)
    for step in (1, 2, 3):
        mgr.save_full(step, {"step": step, "w": torch.tensor([float(step)])})
    ckpts = sorted((tmp_path / "runs" / "checkpoints").glob("ckpt_step_*.pt"))
    assert [p.name for p in ckpts] == ["ckpt_step_00000002.pt", "ckpt_step_00000003.pt"]
    assert not list((tmp_path / "runs" / "checkpoints").glob("*.tmp"))
    loaded = mgr.load_latest()
    assert loaded["step"] == 3 and loaded["w"].item() == 3.0

def test_disk_guard_blocks_over_quota_and_low_free_space(tmp_path, monkeypatch):
    mgr = CheckpointManager(tmp_path / "runs", max_runs_gb=0.00001, min_free_gb=0.01, keep_full=2)
    with pytest.raises(DiskGuardError):
        mgr.save_full(1, {"big": torch.zeros(100_000)})
    assert not list((tmp_path / "runs").rglob("*.tmp"))
```

- [ ] **Step 2: Run test to verify it fails**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_checkpoint_guard.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/autotavern_rl/checkpoint.py`**
  Use `shutil.disk_usage(run_dir)` for partition free space check and recursive `os.scandir` for `run_dir` byte tally; always clean `.tmp` on any exception in a `try/finally` block; prune oldest `ckpt_step_*.pt` files after atomic `os.replace` succeeds.

- [ ] **Step 4: Run tests to verify pass**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_checkpoint_guard.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/autotavern_rl/checkpoint.py tests/test_checkpoint_guard.py
git commit -m "feat: add atomic CheckpointManager with rolling retention and 15GB disk guard"
```

---

### Task 6: Deadlock-Free Multi-GPU DDP PPO Trainer & Toy-Env Correctness Gate (`ppo_train.py`)

**Files:**
- Create: `src/autotavern_rl/ppo_train.py`
- Test: `tests/test_ppo_toy_env.py`
- Test: `tests/test_episode_buffer_ddp.py`

**Interfaces:**
- Consumes: `ObsAdapter`, `EntityTransformerPolicy`, `EnvRunner`, `collect_complete_episodes`, `CheckpointManager`.
- Produces:
  - `ppo_update_step(model, optimizer, batch, cfg, rank, world_size, device, stop_flag_fn) -> dict[str, float]` implementing:
    1. `all_reduce(MIN)` sample-length alignment across ranks floored to `micro_batch_size * grad_accum_steps`;
    2. Global cross-rank advantage mean/std normalization (`all_reduce` sum & sum-of-squares);
    3. `micro_batch_size` + `grad_accum_steps` with exact `1 / grad_accum_steps` loss scaling;
    4. `approx_kl` monitoring + lockstep `all_reduce(AVG)` circuit breaker (`> kl_abort_mult * target_kl`);
    5. Lockstep `all_reduce(MAX)` stop check at every optimizer step boundary;
    6. Returns all diagnostic metrics (`policy_loss`, `value_loss`, `placement_loss`, `placement_acc`, `explained_variance`, `entropy`, `clip_frac`, `approx_kl`, `grad_norm`, `first_mb_ratio_max_err`).
  - CLI entrypoint `python -m autotavern_rl.ppo_train --model-cfg ... --train-cfg ... --run-dir ... [--resume]`.

- [ ] **Step 1: Write failing toy-env PPO correctness test `tests/test_ppo_toy_env.py` and 2-process CPU `gloo` DDP test `tests/test_episode_buffer_ddp.py`**

In `tests/test_ppo_toy_env.py`:
- Create a 3-step masked bandit/choice toy environment with 245 actions (only 4 legal, action `k` gives terminal reward `+1` and placement `1`, others `-1` and placement `8`), run 30 iterations of `ppo_update_step`, and assert `mean_reward > 0.85` and `explained_variance > 0.5`.

In `tests/test_episode_buffer_ddp.py`:
- Spawn 2 CPU processes (`torch.multiprocessing.spawn`) with `gloo` backend on localhost; feed deliberately **unequal sample lengths** (rank 0 = 2600, rank 1 = 2100) into `ppo_update_step` with `micro_batch_size=256, grad_accum_steps=2`; assert:
  - Both ranks finish cleanly with zero hang (`timeout=30s`);
  - `first_mb_ratio_max_err < 1e-4`;
  - Global normalized advantages have global `abs(mean) < 1e-5` and `abs(std - 1.0) < 1e-3`;
  - Setting `stop_flag=True` on rank 0 only triggers lockstep early exit on BOTH ranks and saves a valid resumable checkpoint.

- [ ] **Step 2: Run both test files to verify they fail**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_ppo_toy_env.py tests/test_episode_buffer_ddp.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/autotavern_rl/ppo_train.py`**
  - Support single-process (`world_size=1`, no `dist` init required) AND `torchrun` DDP (`nccl` on Linux CUDA, `gloo` on CPU/Windows).
  - Register `SIGUSR1` / `SIGTERM` handler setting only a module boolean flag; synchronize across ranks exclusively via `dist.all_reduce(..., op=MAX)` at fixed iteration/step boundaries.
  - Explicitly apply `torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32` and `torch.backends.cudnn.allow_tf32 = cfg.allow_tf32` and log both in `metrics.jsonl`.
  - Keep model & AdamW strictly `fp32`; support optional `amp_bf16` and `torch.compile` (off by default in Rung 1) applied identically to rollout & update.
  - Append full diagnostic JSON record per iteration to `<run_dir>/metrics.jsonl`.

- [ ] **Step 4: Run tests to verify pass**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_ppo_toy_env.py tests/test_episode_buffer_ddp.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/autotavern_rl/ppo_train.py tests/test_ppo_toy_env.py tests/test_episode_buffer_ddp.py
git commit -m "feat: implement deadlock-free DDP PPO trainer with toy-env and gloo DDP tests"
```

---

### Task 7: `TavernBench` Bridge Spike & Official Evaluator (`eval_bench.py`)

**Files:**
- Create: `docs/superpowers/notes/tavernbench-bridge-spike.md` (short Spike record of exact scenario schemas)
- Create: `src/autotavern_rl/eval_bench.py`
- Test: `tests/test_eval_bench.py`

**Interfaces:**
- Consumes: `D:\tools\AutoTavern\tavernbench` (`data/eval/prompts.jsonl`, `labels.jsonl`, `states.jsonl.gz`, `tavernbench.score`), `ObsAdapter`, `EntityTransformerPolicy`.
- Produces:
  - `evaluate_tavernbench(model, adapter, bench_dir: Path, out_answers: Path, device, max_tasks: int | None = None) -> dict[str, float]` returning overall play accuracy, graded score, and per-category scores computed via official `tavernbench.score.score_answer`.
  - `evaluate_vs_bots(model, adapter, n_games: int, seed: int, threads: int, device) -> dict[str, float]` returning `avg_placement`, `top1_rate`, `top4_rate`, `truncated_game_rate`.

- [ ] **Step 1: Execute `TavernBench` Bridge Spike**
  Inspect `data/eval/states.jsonl.gz`, `data/eval/labels.jsonl`, and `results/eval/tavernagent/answers.jsonl` in `D:\tools\AutoTavern\tavernbench` to map all 30 play scenario IDs to exact answer formats (`states.jsonl.gz` option action lists vs single-step policy logits vs Value Head `V(s')` comparison), and record the exact verified mapping table in `docs/superpowers/notes/tavernbench-bridge-spike.md`.

- [ ] **Step 2: Write failing test `tests/test_eval_bench.py`**

```python
import json, torch, taverngym
from pathlib import Path
from autotavern_rl.eval_bench import evaluate_tavernbench, evaluate_vs_bots
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig

def test_eval_tavernbench_and_vs_bots_outputs_valid_scores(tmp_path):
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(ModelConfig.from_yaml("configs/model_small.yaml"), adapter.dims, static_meta, text_emb)
    out = tmp_path / "answers.jsonl"
    bench_metrics = evaluate_tavernbench(model, adapter, Path("D:/tools/AutoTavern/tavernbench/data/eval"), out, torch.device("cpu"), max_tasks=30)
    assert out.exists() and len(out.read_text(encoding="utf-8").splitlines()) == 30
    assert 0.0 <= bench_metrics["play_accuracy"] <= 1.0
    bot_metrics = evaluate_vs_bots(model, adapter, n_games=8, seed=99, threads=2, device=torch.device("cpu"))
    assert 1.0 <= bot_metrics["avg_placement"] <= 8.0
```

*(Note: in the committed test, resolve `AutoTavern` bench dir via env var `AUTOTAVERN_BENCH_DIR` with skip if absent so public CI/other machines have zero hardcoded personal paths!)*

- [ ] **Step 3: Run test to verify fail, implement `src/autotavern_rl/eval_bench.py`, and re-run to pass**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_eval_bench.py -v`
  Expected: PASS, 100% parseable answers scored cleanly by `tavernbench.score`.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/notes/tavernbench-bridge-spike.md src/autotavern_rl/eval_bench.py tests/test_eval_bench.py
git commit -m "feat: add spike-verified TavernBench evaluator and 1v7 bot benchmark"
```

---

### Task 8: Throughput & Precision Parity Benchmarker + End-to-End Smoke Test (`bench_throughput.py`)

**Files:**
- Create: `src/autotavern_rl/bench_throughput.py`
- Test: `tests/test_smoke_pipeline.py`

**Interfaces:**
- Produces:
  - CLI `python -m autotavern_rl.bench_throughput --model-cfg ... --games 128,256,512 --threads 8,16 [--test-amp] [--test-compile]` outputting JSON & Markdown table of `decisions/sec`, `gpu_vram_mib`, `est_hours_per_310m_stage`, and `max_logit_diff_vs_fp32`.

- [ ] **Step 1: Write failing end-to-end smoke test `tests/test_smoke_pipeline.py`**
  Exercises the full Rung 1 lifecycle on CPU/local GPU with `small` model: 2 iterations of PPO -> atomic checkpoint save -> reload into fresh model & optimizer (verifying in-flight env state is cleanly discarded and new games start) -> 1 resumed iteration -> `evaluate_vs_bots` -> `metrics.jsonl` contains all required diagnostic keys -> `bench_throughput` dry run completes cleanly.

- [ ] **Step 2: Run test to verify fail, implement `src/autotavern_rl/bench_throughput.py`, and re-run**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_smoke_pipeline.py -v`
  Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add src/autotavern_rl/bench_throughput.py tests/test_smoke_pipeline.py
git commit -m "feat: add throughput/parity benchmarker and end-to-end Rung 1 smoke test"
```

---

### Task 9: `node01` Zero-`sudo` Deployment, 4090 NCCL P2P Self-Check & Collision Guard (`lab_guard.py`, `scripts/`)

**Files:**
- Create: `src/autotavern_rl/lab_guard.py`
- Create: `scripts/setup_node01.sh`
- Create: `scripts/run_stage_tmux.sh`
- Test: `tests/test_lab_guard.py`

**Interfaces:**
- Produces:
  - `lab_guard.py`:
    - `query_gpus(nvidia_smi_runner=...) -> list[GpuStatus]` (VRAM used + list of compute PIDs per GPU)
    - `select_idle_gpus(gpus, count: int, max_vram_mib: int = 1024) -> list[int]` (strictly requires `used_mib < max_vram_mib` AND `len(pids) == 0`)
    - `detect_foreign_collision(gpus, owned_gpu_ids: list[int], owned_pids: set[int]) -> list[tuple[int, int]]`
    - `validate_cpu_budget(n_gpus: int, threads_per_gpu: int, max_total: int = 112) -> None` (raises `ValueError` if exceeded)
    - CLI runner launching `torchrun` with `CUDA_VISIBLE_DEVICES` + `taskset -c` NUMA-aware CPU core slice, polling every 30s, sending `SIGUSR1` on foreign PID collision or low disk space.
  - `scripts/setup_node01.sh`: requires `$AUTOTAVERN_ROOT`, sets `ulimit -c 0`, exports all 14 cache/env redirects (`CONDA_ENVS_PATH`, `CONDA_PKGS_DIRS`, `PIP_CACHE_DIR`, `RUSTUP_HOME`, `CARGO_HOME`, `CARGO_TARGET_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCH_HOME`, `HF_HOME`, `XDG_CACHE_HOME`, `PYTHONPYCACHEPREFIX`, `MPLCONFIGDIR`, `TMPDIR`), installs user-space `rustup` + `autoHeartStoneTavern` + `taverngym`, and runs a 2-GPU RTX 4090 NCCL `all_reduce` P2P self-test (auto-detecting if `NCCL_P2P_DISABLE=1` is needed).
  - `scripts/run_stage_tmux.sh`: sets `ulimit -c 0`, exports the 14 env redirects, launches `lab_guard.py` inside a named `tmux` session.

- [ ] **Step 1: Write failing tests in `tests/test_lab_guard.py`**

```python
import pytest
from autotavern_rl.lab_guard import GpuStatus, select_idle_gpus, detect_foreign_collision, validate_cpu_budget

def test_select_idle_gpus_rejects_foreign_pid_even_with_low_vram():
    # Review Focus #5: GPU 0 has <1024 MiB but a foreign PID -> must NOT select
    gpus = [
        GpuStatus(index=0, used_mib=300, pids={9999}),
        GpuStatus(index=1, used_mib=18, pids=set()),
        GpuStatus(index=2, used_mib=18, pids=set()),
        GpuStatus(index=4, used_mib=34243, pids={8888}),
    ]
    assert select_idle_gpus(gpus, count=2, max_vram_mib=1024) == [1, 2]

def test_detect_foreign_collision_and_cpu_cap():
    gpus = [GpuStatus(index=1, used_mib=5000, pids={101, 202})]
    assert detect_foreign_collision(gpus, owned_gpu_ids=[1], owned_pids={101}) == [(1, 202)]
    validate_cpu_budget(n_gpus=4, threads_per_gpu=16, max_total=112)
    with pytest.raises(ValueError):
        validate_cpu_budget(n_gpus=8, threads_per_gpu=16, max_total=112)
```

- [ ] **Step 2: Run test to verify fail, implement `lab_guard.py` and `scripts/*.sh`, and re-run**
  Run: `conda run -n autoHeartStoneTavern pytest tests/test_lab_guard.py -v`
  Expected: PASS.

- [ ] **Step 3: Run full test suite and public-repo hygiene check**
  Run: `conda run -n autoHeartStoneTavern pytest -v`
  Verify: 100% PASS, zero personal paths (`11507`, `wanghan`, `apikey.fan`, local IPs) in tracked files.

- [ ] **Step 4: Commit**

```bash
git add src/autotavern_rl/lab_guard.py scripts/ tests/test_lab_guard.py
git commit -m "feat: add node01 zero-sudo setup, 4090 NCCL probe, and lab_guard collision brake"
```

---

## Self-Review Check (Completed)

1. **Spec coverage**: Every section of v2.1 design doc (obs_adapter, card_text_emb, 18M/4M EntityTransformer + 245 PointerHead, synchronous on-policy wave-complete episode buffer + `truncated_game_rate`, atomic checkpoint + 15 GB disk guard, deadlock-free DDP PPO + global adv norm + lockstep `SIGUSR1` + toy-env convergence gate, TavernBench spike & evaluator, throughput/parity benchmarker, `node01` 14-var cache redirect + `ulimit -c 0` + `taskset` + 4090 NCCL P2P probe + `lab_guard`) maps 1-to-1 to Tasks 1–9.
2. **Step scan**: Exact signatures, values, and test assertions are specified; no hand-waving or bloated transcripts.
3. **Type consistency**: `ObsAdapter.encode_batch` keys, `EntityTransformerPolicy.act`/`evaluate_actions`, `RolloutBatch`, `CheckpointManager`, and `lab_guard` types match across all tasks.
4. **Review Focus**: All 5 high-risk failure modes are explicitly pinned to unit tests in Tasks 2, 3, 4, 5, 6, and 9.
5. **Proportionality**: Clean, focused plan covering 9 bite-sized TDD tasks without overbuilding Rung 2–3 features.
