"""Run and evaluation provenance manifest with allowlisted metadata and active text-emb audit."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import socket
import subprocess
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import taverngym

from autotavern_rl.model import EntityTransformerPolicy

# Strict field allowlists: manifests record only model/training hyperparameters and
# structured eval descriptors — never file paths, URLs, credentials, or environment variables.
MODEL_CFG_ALLOWLIST: frozenset[str] = frozenset(
    {
        "d_model",
        "n_layers",
        "n_heads",
        "d_ff",
        "dropout",
        "text_emb_dim",
        "use_text_emb",
        "factored",
        "move_cap",
        "no_refreeze",
        "cancel_cap",
        "no_immediate_move_undo",
    }
)

TRAIN_CFG_ALLOWLIST: frozenset[str] = frozenset(
    {
        "seed",
        "mode",
        "learner_seats",
        "n_games_per_rank",
        "threads_per_rank",
        "target_decisions_per_iter",
        "max_aligned_decisions_per_iter",
        "total_iterations",
        "turn_action_caps",
        "dashboard_every_iters",
        "gamma",
        "gae_lambda",
        "clip_eps",
        "target_kl",
        "kl_abort_mult",
        "entropy_coef",
        "entropy_mode",
        "value_coef",
        "aux_coef",
        "lr",
        "lr_warmup_iters",
        "lr_warmup_start",
        "lr_decay_start_iter",
        "lr_min",
        "grad_norm_clip",
        "minibatch_size",
        "micro_batch_size",
        "epochs",
        "precision",
        "allow_tf32",
        "compile",
        "env_preset",
        "rollout_mode",
        "rollout_steps",
        "strict_text_emb",
        "min_text_emb_coverage",
        "text_emb_sha256",
        "checkpoint_every_iters",
        "eval_every_iters",
        "eval_bot_games",
        "eval_bench_max_per_scenario",
        "eval_combat_rollouts",
        "watchdog_enabled",
        "watchdog_cooldown_s",
        "rollout_max_wave_steps",
        "rollout_max_consecutive_rejected",
        "rollout_hang_dump_s",
        "max_runs_gb",
        "min_partition_free_gb",
        "keep_full_checkpoints",
        "diag_sample_frac",
        "slim_every_iters",
        "keep_slim",
        "timing_breakdown",
    }
)

EXTRA_ALLOWLIST: frozenset[str] = frozenset(
    {
        "label",
        "split",
        "mode",
        "tb_mode",
        "value_readout",
        "lookahead_sims",
        "combat_rollouts",
        "max_per_scenario",
        "bot_games",
        "tier",
        "decoding",
        "n_games",
        "n_tables",
        "curve_source",
        "no_immediate_move_undo",
        "no_immediate_move_undo_override",
        "seedset_name",
        "iteration",
        "step",
        "ckpt_name",  # file name only (never a path)
        "ckpt_sha256",
        "init_from_name",  # file name only (never a path)
        "init_from_sha256",
        "kl_anchor_coef",
        "kl_anchor_hold_iters",
        "kl_anchor_end_iters",
        "kl_anchor_ref_name",  # file name only (never a path)
        "kl_anchor_ref_sha256",
        "mix_learners",
        "mix_snapshots",
        "mix_bots",
        "mix_library",
        "mix_max_active",
        "mix_register_every_iters",
        "mix_wave_max_snapshots",
        "mix_snapshot_precision",
        "library_name",  # file name only (never a path)
        "library_sha256",
        "snapshot_library_name",  # file name only (never a path)
        "snapshot_library_sha256",
        "curves_name",  # file name only (never a path)
        "curves_sha256",
        "mix_library_initial_rung",
        "mix_library_step_size",
        "mix_library_window_tables",
        "mix_library_consecutive_windows",
        "mix_library_target_low",
        "mix_library_target_high",
        "mix_library_k_nearest",
        "mix_library_sigma",
        "mix_library_rung_mix",
        "env_preset",
        "library_backend",
        "r2_compat_note",
        "r3_cross_rules_note",
        "rust_lib_seats",
        "rust_lib_rung_mix",
        "rust_lib_pool_size",
        "rust_lib_late",
        "rust_lib_sigma",
        "rust_lib_extras",
        "rust_lib_k_nearest",
        "rust_lib_max_rung",
        "rust_lib_frac_scale_clipped",
        "rust_lib_realized_summary",
        "reward_scheme",
        "reward_start_decisions",
        "reward_end_decisions",
        "reward_standardize",
        "reward_target_table",
    }
)


def _filter_allowlist(obj: Any, allowlist: frozenset[str]) -> dict[str, Any] | None:
    """Keep only allowlisted keys with plain JSON-safe scalar or flat-list values."""
    if obj is None:
        return None
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        raw: Mapping[str, Any] = dataclasses.asdict(obj)
    elif isinstance(obj, Mapping):
        raw = obj
    else:
        raise TypeError(f"Expected mapping, dataclass, or None; got {type(obj).__name__}")

    out: dict[str, Any] = {}
    for k, v in raw.items():
        ks = str(k)
        if ks not in allowlist:
            continue
        if v is None or isinstance(v, (bool, int, float, str)):
            out[ks] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (bool, int, float, str)) for x in v):
            out[ks] = list(v)
    return out


def text_emb_report(model: EntityTransformerPolicy) -> dict[str, Any]:
    """Inspect the active `card_enc.text_emb` buffer on a model (not an external file)."""
    raw = model.module if hasattr(model, "module") else model
    buf = raw.card_enc.text_emb.detach().cpu().numpy()
    arr = np.ascontiguousarray(buf, dtype="<f4")
    rows = int(arr.shape[0])
    nonzero_rows = int(np.count_nonzero(np.any(arr != 0.0, axis=1))) if rows > 0 else 0
    coverage = float(nonzero_rows / rows) if rows > 0 else 0.0
    digest = hashlib.sha256(arr.tobytes()).hexdigest()
    return {
        "rows": rows,
        "nonzero_rows": nonzero_rows,
        "coverage": coverage,
        "sha256": digest,
        "effective": "real" if nonzero_rows > 0 else "zero",
    }


def _default_repo_dir() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists():
            return parent
    return None


def _git_info(repo_dir: Path | None = None) -> tuple[str, bool | None]:
    cwd = repo_dir if repo_dir is not None else _default_repo_dir()
    if cwd is None:
        return "unknown", None
    commit = "unknown"
    dirty: bool | None = None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            commit = res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            dirty = bool(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass

    return commit, dirty


def _sim_version() -> str:
    if hasattr(taverngym, "game_version"):
        return str(taverngym.game_version())
    return "unknown"


def _sim_source_hash() -> str | None:
    if hasattr(taverngym, "source_hash"):
        h = taverngym.source_hash()
        if h:
            return str(h)
    if hasattr(taverngym, "build_info"):
        info = taverngym.build_info()
        if isinstance(info, dict) and info.get("source_hash"):
            return str(info["source_hash"])
    return None


def _sim_catalog_sha256() -> str | None:
    if hasattr(taverngym, "catalog_json"):
        raw = taverngym.catalog_json()
        return hashlib.sha256(str(raw).encode("utf-8")).hexdigest()
    return None


def build_manifest(
    *,
    kind: str,
    model_cfg: Any,
    train_cfg: Any | None,
    model: EntityTransformerPolicy | None,
    seedset: int | None,
    n_gpus: int | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable provenance manifest containing only allowlisted fields."""
    git_commit, git_dirty = _git_info()
    hostname_hash = hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:12]
    manifest: dict[str, Any] = {
        "kind": str(kind),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "sim_version": _sim_version(),
        "sim_source_hash": _sim_source_hash(),
        "sim_catalog_sha256": _sim_catalog_sha256(),
        "model_cfg": _filter_allowlist(model_cfg, MODEL_CFG_ALLOWLIST),
        "train_cfg": _filter_allowlist(train_cfg, TRAIN_CFG_ALLOWLIST),
        "text_emb": text_emb_report(model) if model is not None else None,
        "seedset": int(seedset) if seedset is not None else None,
        "n_gpus": int(n_gpus) if n_gpus is not None else None,
        "hostname_hash": hostname_hash,
    }
    if extra is not None:
        manifest["extra"] = _filter_allowlist(extra, EXTRA_ALLOWLIST)
    return manifest


def write_manifest(path: Path | str, manifest: Mapping[str, Any]) -> None:
    """Atomically write a provenance manifest JSON file via a unique temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
