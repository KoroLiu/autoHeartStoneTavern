"""Evaluation suite: R1 / R2 / R3 for one checkpoint (or every new slim checkpoint in watch mode).

Output `evals/<name>/`: `manifest.json`, `r1_<tier>_<decoding>.json` + `_games.jsonl`,
`r2_<mode>.json` + `_items.jsonl`, `r3.json` + `_tables.jsonl`, `summary.json`.

Resume (Review Focus 4): every finished subtask is written atomically (data file first, then its
JSON) and listed in `summary.json`; a restart skips it. Inside a subtask, R1 runs in chunks of games
and R3 in chunks of tables (persisted under `.parts/`), R2 appends one line per answered question.
On SIGTERM the run stops at the next game step / question: finished chunks and questions are kept,
the partial chunk is dropped, and the process exits with `EXIT_INTERRUPTED` so a side worker can
restart the same command later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from autotavern_rl import artifact_sync
from autotavern_rl.arena import HELD_OUT, load_policy, play_tables, rate
from autotavern_rl.env_runner import assert_env_preset_supported, taverngym_capabilities
from autotavern_rl.eval_bench import EvalInterrupted, evaluate_tavernbench
from autotavern_rl.eval_r1 import DEFAULT_TIERS, LIBRARY_BACKENDS, TIERS, _write_jsonl_atomic, evaluate_r1, merge_r1
from autotavern_rl.provenance import build_manifest, write_manifest
from autotavern_rl.stats import SEEDSET_ACCEPT, SEEDSET_FINAL, SEEDSET_SELECT, SEEDSET_SMOKE

SEEDSETS = {"accept": SEEDSET_ACCEPT, "final": SEEDSET_FINAL, "select": SEEDSET_SELECT, "smoke": SEEDSET_SMOKE}
EXIT_INTERRUPTED = 75  # EX_TEMPFAIL: stopped on request, safe to rerun the same command
_SLIM_RE = re.compile(r"^slim_step_(\d{8})\.pt$")
_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")
_SHA_CACHE: dict[str, tuple[tuple[int, ...], str]] = {}


def _after_subtask(key: str) -> None:
    """Test hook, called after each subtask is committed."""


class _Stop:
    def __init__(self) -> None:
        self.flag = False

    def set(self, *_: Any) -> None:
        self.flag = True

    def is_set(self) -> bool:
        return self.flag


def _sha256(path: Path) -> str:
    """sha256 of a file, cached by (size, mtime_ns) so watch polls do not re-hash unchanged checkpoints."""
    st = Path(path).stat()
    key, sig = str(Path(path).resolve()), (st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns)
    hit = _SHA_CACHE.get(key)
    if hit is not None and hit[0] == sig:
        return hit[1]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    _SHA_CACHE[key] = (sig, h.hexdigest())
    return h.hexdigest()


def _safe_name(name: str) -> str:
    if not _NAME_RE.match(name or "") or name in (".", ".."):
        raise SystemExit(f"eval_suite: --name must be a single file name of [A-Za-z0-9_.-] (got {name!r})")
    return name


def _write_json(path: Path, obj: Any) -> None:
    write_manifest(path, obj)  # atomic temp-file + os.replace JSON writer


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    """Strict reader for atomically committed files: any unreadable line is an error."""
    out = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{Path(path).name}: unreadable line {i + 1}") from exc
    return out


def _load_progress(path: Path) -> list[dict]:
    """Append-only progress file: keep every complete record and cut a torn tail (killed writer)
    off the file, so the next append starts on a clean line."""
    data = Path(path).read_bytes()
    good = data.rfind(b"\n") + 1  # bytes after the last newline are an unterminated (torn) tail
    recs = []
    for line in data[:good].splitlines():
        if line.strip():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[eval_suite] {Path(path).name}: skipping an unreadable progress line", flush=True)
    if good != len(data):
        with open(path, "r+b") as f:
            f.truncate(good)
    return recs


def _pool_paths(spec: str | None) -> list[Path]:
    if not spec:
        return []
    p = Path(spec)
    if p.is_dir():
        return sorted(q for q in p.iterdir() if q.is_file() and q.suffix == ".pt")
    return [Path(x) for x in spec.split(",") if x.strip()]


_INVARIANT_CFG_KEYS: frozenset[str] = frozenset(
    {
        "ckpt_sha256",
        "seedset",
        "r1_games",
        "r1_chunk",
        "r2_max_per_scenario",
        "lookahead_sims",
        "r3_tables",
        "r3_chunk",
        "env_preset",
        "r1_backend",
        "r1_rust_pool_size",
        "r1_rust_late",
        "sim_source_hash",
    }
)
_ADDITIVE_HASH_KEYS: frozenset[str] = frozenset({"library_sha256", "curves_sha256", "bench_sha256"})
_ADDITIVE_LIST_KEYS: frozenset[str] = frozenset({"r1_tiers", "decoding", "r2"})


def _additive_config_incompatible_keys(old_cfg: dict[str, Any], new_cfg: dict[str, Any]) -> list[str]:
    """Return config keys that violate pure additive subtask extension (`old_cfg` -> `new_cfg`).

    Empty list means `new_cfg` only adds new subtasks (tiers/decoding/r2/r3) while keeping the
    checkpoint, simulator, seedset, and all previously completed subtask inputs strictly unchanged.
    """
    bad: list[str] = []
    all_keys = sorted(set(old_cfg) | set(new_cfg))
    for k in all_keys:
        ov, nv = old_cfg.get(k), new_cfg.get(k)
        if ov == nv:
            continue
        if k in _INVARIANT_CFG_KEYS:
            bad.append(k)
        elif k in _ADDITIVE_HASH_KEYS:
            # Allowed only when previously unused (None) and now bound for newly added subtasks
            if ov is not None:
                bad.append(k)
        elif k in _ADDITIVE_LIST_KEYS:
            if not (isinstance(ov, list) and isinstance(nv, list) and set(ov).issubset(set(nv))):
                bad.append(k)
        elif k == "r3_pool":
            if isinstance(ov, dict) and ov:
                bad.append(k)
            elif not isinstance(nv, dict):
                bad.append(k)
        else:
            bad.append(k)
    return bad


def _subtasks(args: argparse.Namespace) -> list[str]:
    keys = [f"r1_{t}_{d}" for t in args.r1_tiers for d in args.decoding]
    keys += [f"r2_{m}" for m in args.r2]
    if args.r3_pool:
        keys.append("r3")
    return keys


def _shard_bucket(step: int, *, step_stride: int, shard_total: int) -> int:
    """Stable shard owner for a checkpoint step, independent of directory mutations/pruning.

    - With `step_stride > 0`: `((step // step_stride) - 1) % shard_total` gives exact balanced
      round-robin ownership across stride multiples while staying invariant when earlier steps
      are pruned or restored.
    - With `step_stride == 0`: deterministic `blake2b(step) % shard_total` stays invariant even
      across arbitrary/irregular step spacings.
    """
    if step_stride > 0:
        return ((step // step_stride) - 1) % shard_total
    digest = hashlib.blake2b(f"step:{step}".encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % shard_total


def select_watch_checkpoints(
    ckpt_dir: Path,
    *,
    step_stride: int = 0,
    shard_index: int = 0,
    shard_total: int = 1,
) -> list[tuple[int, str, Path]]:
    """Return sorted `(step_int, step_str, path)` slim checkpoints assigned to this watch worker.

    When `step_stride > 0`, only checkpoints with `step % step_stride == 0` are retained.
    When `shard_total > 1`, each checkpoint is assigned deterministically by its own `step`
    (`_shard_bucket`), so pruning or adding other checkpoints never shifts ownership.
    """
    if step_stride < 0:
        raise SystemExit(f"eval_suite: --step-stride must be >= 0 (got {step_stride})")
    if shard_total < 1:
        raise SystemExit(f"eval_suite: --shard-total must be >= 1 (got {shard_total})")
    if not (0 <= shard_index < shard_total):
        raise SystemExit(
            f"eval_suite: --shard-index must satisfy 0 <= shard_index < shard_total "
            f"(got {shard_index}/{shard_total})"
        )
    if not ckpt_dir.is_dir():
        return []
    found: list[tuple[int, str, Path]] = []
    for p in ckpt_dir.iterdir():
        m = _SLIM_RE.match(p.name)
        if not m or not p.is_file():
            continue
        step_str = m.group(1)
        step = int(step_str)
        if step_stride > 0 and (step % step_stride) != 0:
            continue
        if shard_total > 1 and _shard_bucket(step, step_stride=step_stride, shard_total=shard_total) != shard_index:
            continue
        found.append((step, step_str, p))
    found.sort(key=lambda item: item[0])
    return found


class _Suite:
    def __init__(self, args: argparse.Namespace, stop: _Stop) -> None:
        self.args = args
        self.stop = stop
        self.device = torch.device(args.device)
        self.seedset = SEEDSETS[args.seedset]
        self.env_preset = assert_env_preset_supported(getattr(args, "env_preset", None))
        self.r1_backend = str(getattr(args, "r1_backend", "auto"))
        self.r1_rust_pool_size = int(getattr(args, "r1_rust_pool_size", 256))
        self.r1_rust_late = int(getattr(args, "r1_rust_late", 20))
        self._snapshot_inputs()

    def _snapshot_inputs(self) -> None:
        """Read / hash every external input once per evaluated checkpoint (a long watch picks up replaced
        files for the next checkpoint and records the digests of what it actually used)."""
        args = self.args
        self.curves, self.curve_meta, self.curves_sha = None, {}, None
        if args.curves:
            raw = Path(args.curves).read_bytes()
            self.curves_sha = hashlib.sha256(raw).hexdigest()
            obj = json.loads(raw)
            self.curves = {t: {int(k): float(v) for k, v in c.items()} for t, c in obj["curves"].items()}
            self.curve_meta = {k: v for k, v in obj.items() if k != "curves"}
            if not self.curve_meta.get("curve_source"):
                raise SystemExit("eval_suite: the --curves file has no curve_source; reports must name it")
        self.library_sha = _sha256(Path(args.library)) if args.library else None
        self.bench_sha = self._bench_sha() if args.r2 else None
        self.pool = _pool_paths(args.r3_pool)
        stems: dict[str, str] = {}
        for p_ in self.pool:
            sha = _sha256(p_)
            if stems.setdefault(p_.stem, sha) != sha:
                raise SystemExit(f"eval_suite: two different R3 pool checkpoints are both named {p_.stem!r}")
        self.pool_sha = stems

    def _bench_sha(self) -> str | None:
        """Content digest of the TavernBench split R2 answers (labels + states), bound into the config so
        resumed questions are never mixed with answers to a different question set."""
        if not self.args.bench_root:
            return None
        set_dir = Path(self.args.bench_root) / "data" / "eval"
        h = hashlib.sha256()
        for fn in ("labels.jsonl", "states.jsonl.gz"):
            h.update(fn.encode())
            h.update(bytes.fromhex(_sha256(set_dir / fn)))
        return h.hexdigest()

    def _check_inputs_unchanged(self) -> None:
        """Called before and after every chunk: an input replaced mid-subtask aborts before the chunk commits."""
        changed = []
        if self.args.library and _sha256(Path(self.args.library)) != self.library_sha:
            changed.append("R1 library")
        if self.bench_sha is not None and self._bench_sha() != self.bench_sha:
            changed.append("TavernBench split")
        if any(_sha256(p) != self.pool_sha.get(p.stem) for p in self.pool):
            changed.append("R3 pool")
        if changed:
            raise SystemExit(f"eval_suite: {', '.join(changed)} changed during the run; restart with a new --name")

    # ---------------------------------------------------------------- config / bookkeeping
    def _config(self, ckpt_sha: str) -> dict[str, Any]:
        a = self.args
        cfg: dict[str, Any] = {
            "ckpt_sha256": ckpt_sha,
            "seedset": a.seedset,
            "r1_tiers": list(a.r1_tiers),
            "r1_games": a.r1_games,
            "r1_chunk": a.r1_chunk,
            "r2": list(a.r2),
            "r2_max_per_scenario": a.r2_max_per_scenario,
            "lookahead_sims": a.lookahead_sims,
            "r3_pool": dict(self.pool_sha),
            "r3_tables": a.r3_tables,
            "r3_chunk": a.r3_chunk,
            "decoding": list(a.decoding),
            "library_sha256": self.library_sha,
            "curves_sha256": self.curves_sha,
            "bench_sha256": self.bench_sha,
        }
        if self.env_preset is not None or self.r1_backend != "auto":
            cfg["env_preset"] = self.env_preset
            cfg["r1_backend"] = self.r1_backend
            cfg["r1_rust_pool_size"] = self.r1_rust_pool_size
            cfg["r1_rust_late"] = self.r1_rust_late
            cfg["sim_source_hash"] = taverngym_capabilities().get("source_hash")
        return cfg

    def _upload(self, d: Path, name: str, files: list[Path]) -> None:
        if not self.args.push_run or not artifact_sync.is_configured():
            return
        for f in files:
            ok = artifact_sync.upload_file(f, self.args.push_run, "evals", remote_name=f"{name}__{f.name}")
            print(f"[eval_suite] upload {name}__{f.name}: {'OK' if ok else 'FAILED (kept locally)'}", flush=True)

    # ---------------------------------------------------------------- subtasks
    def _r1(self, model, adapter, d: Path, key: str) -> dict:
        _, tier, decoding = key.split("_")
        a = self.args
        parts_dir = d / ".parts" / key
        parts_dir.mkdir(parents=True, exist_ok=True)
        parts, rows = [], []
        for c, k0 in enumerate(range(0, a.r1_games, a.r1_chunk)):
            pj, pg = parts_dir / f"chunk_{c:04d}.json", parts_dir / f"chunk_{c:04d}_games.jsonl"
            if not (pj.exists() and pg.exists()):
                if self.stop.is_set():
                    raise EvalInterrupted("stop requested")
                self._check_inputs_unchanged()
                preset_tag = f"/preset:{self.env_preset}" if self.env_preset else ""
                if tier == "T0":
                    cond_str = f"bots{preset_tag}"
                else:
                    eff_be = (
                        "rust"
                        if (
                            self.r1_backend == "rust"
                            or (
                                self.r1_backend == "auto"
                                and self.env_preset == "37.2"
                                and taverngym_capabilities()["has_library_spec"]
                            )
                        )
                        else "python"
                    )
                    be_tag = (
                        f"/be:rust:p{self.r1_rust_pool_size}:l{self.r1_rust_late}"
                        if eff_be == "rust"
                        else ""
                    )
                    cond_str = (
                        f"lib:{(self.library_sha or '-')[:12]}/curves:{(self.curves_sha or '-')[:12]}"
                        f"{preset_tag}{be_tag}"
                    )
                res = evaluate_r1(
                    model,
                    adapter,
                    tier=tier,
                    library_path=Path(a.library) if a.library else None,
                    curves=self.curves,
                    n_games=min(a.r1_chunk, a.r1_games - k0),
                    seedset=self.seedset,
                    decoding=decoding,
                    device=self.device,
                    threads=a.threads,
                    out_games=pg,
                    curve_source=self.curve_meta.get("curve_source"),
                    k_offset=k0,
                    should_stop=self.stop.is_set,
                    condition=cond_str,
                    env_preset=self.env_preset,
                    library_backend=self.r1_backend,
                    rust_pool_size=self.r1_rust_pool_size,
                    rust_late=self.r1_rust_late,
                )
                try:
                    self._check_inputs_unchanged()
                except SystemExit:
                    pg.unlink(missing_ok=True)  # never commit a chunk played against replaced inputs
                    raise
                _write_json(pj, res)
            parts.append(_read_json(pj))
            rows += _read_jsonl(pg)
        merged = merge_r1(parts, rows)
        merged.pop("diag_state", None)
        _write_jsonl_atomic(d / f"{key}_games.jsonl", sorted(rows, key=lambda r: r["k"]))
        _write_json(d / f"{key}.json", merged)
        return {
            "avg_placement": merged["avg_placement"],
            "top4": merged["top4"]["rate"],
            "top1": merged["top1"]["rate"],
            "n": merged["n"],
            "truncated": merged["truncated"],
            "sec_per_game": merged["timing"]["sec_per_game"],
        }

    def _r2(self, model, adapter, d: Path, key: str) -> dict:
        mode = key.split("_", 1)[1]
        a = self.args
        if not a.bench_root:
            raise SystemExit("R2 needs --bench-root or AUTOTAVERN_BENCH_ROOT")
        (d / ".parts").mkdir(parents=True, exist_ok=True)
        progress = d / ".parts" / f"{key}.progress.jsonl"
        done = {r["id"]: r for r in _load_progress(progress)} if progress.exists() else {}
        with open(progress, "a", encoding="utf-8") as fp:

            def _on_item(rec: dict) -> None:
                fp.write(json.dumps(rec) + "\n")
                fp.flush()

            res = evaluate_tavernbench(
                model,
                adapter,
                Path(a.bench_root),
                device=self.device,
                max_per_scenario=a.r2_max_per_scenario,
                mode=mode,
                lookahead_sims=a.lookahead_sims,
                out_items=d / f"{key}_items.jsonl",
                resume=done,
                on_item=_on_item,
                should_stop=self.stop.is_set,
            )
        self._check_inputs_unchanged()
        compat_note = "cross_patch_37_0_2_tasks" if self.env_preset == "37.2" else None
        if compat_note is not None:
            res["r2_compat_note"] = compat_note
            if isinstance(res.get("manifest"), dict):
                res["manifest"].setdefault("extra", {})["r2_compat_note"] = compat_note
        _write_json(d / f"{key}.json", res)
        head_r2: dict[str, Any] = {
            "decision_accuracy": res["decision_accuracy"],
            "groups": {g: v["acc"] for g, v in res["groups"].items()},
            "fallback_count": res["fallback_count"],
        }
        if compat_note is not None:
            head_r2["r2_compat_note"] = compat_note
        return head_r2

    def _r3(self, model, name: str, info: dict, d: Path) -> dict:
        a = self.args
        policies = {name: model}
        pol_info = {name: info}
        for p in self.pool:
            if p.stem == name:
                continue  # the candidate itself (same bytes; checked in run_one)
            m, _, i = load_policy(p, self.device)
            policies[p.stem], pol_info[p.stem] = m, i
        decoding = a.decoding[0]  # primary decoding (sample unless overridden)
        parts_dir = d / ".parts" / "r3"
        parts_dir.mkdir(parents=True, exist_ok=True)
        tables: list[dict] = []
        for c, k0 in enumerate(range(0, a.r3_tables, a.r3_chunk)):
            pt = parts_dir / f"chunk_{c:04d}_tables.jsonl"
            if not pt.exists():
                if self.stop.is_set():
                    raise EvalInterrupted("stop requested")
                self._check_inputs_unchanged()  # pool weights loaded above must still match the recorded digests
                play_tables(
                    policies,
                    n_tables=min(a.r3_chunk, a.r3_tables - k0),
                    seedset=self.seedset,
                    decoding=decoding,
                    device=self.device,
                    threads=a.threads,
                    out_tables=pt,
                    k_offset=k0,
                    should_stop=self.stop.is_set,
                    env_preset=self.env_preset,
                )
            tables += _read_jsonl(pt)
        tables.sort(key=lambda t: t["k"])
        ratings = rate(tables)
        held = {}
        for ref in HELD_OUT:
            if ref in ratings and ref != name and name in ratings:
                diff = ratings[name]["conservative"] - ratings[ref]["conservative"]
                held[ref] = {
                    "ref_conservative": ratings[ref]["conservative"],
                    "candidate_conservative": ratings[name]["conservative"],
                    "candidate_minus_ref": diff,
                    "candidate_above_ref": diff > 0,
                }
        cross_rules_note = (
            "contains_legacy_held_out_names_under_37_2"
            if (self.env_preset == "37.2" and bool(set(policies) & set(HELD_OUT)))
            else None
        )
        out = {
            "candidate": name,
            "decoding": decoding,
            "env_preset": self.env_preset,
            "seedset": self.seedset,
            "n_tables": len(tables),
            "truncated": sum(1 for t in tables if t["truncated"]),
            "pool": sorted(policies),
            "ratings": ratings,
            "held_out": held,
            "policies": pol_info,
            "manifest": build_manifest(
                kind="eval_r3",
                model_cfg=getattr(model, "cfg", None),
                train_cfg=None,
                model=model,
                seedset=self.seedset,
                n_gpus=1 if self.device.type == "cuda" else 0,
                extra={
                    "label": name,
                    "decoding": decoding,
                    "env_preset": self.env_preset,
                    "r3_cross_rules_note": cross_rules_note,
                    "n_tables": len(tables),
                },
            ),
        }
        _write_jsonl_atomic(d / "r3_tables.jsonl", tables)
        _write_json(d / "r3.json", out)
        return {"candidate": ratings.get(name), "held_out": held, "n_tables": len(tables)}

    # ---------------------------------------------------------------- one checkpoint
    def run_one(self, ckpt: Path, name: str) -> int:
        d = Path(self.args.out) / _safe_name(name)
        self._snapshot_inputs()
        ckpt_sha = _sha256(ckpt)
        if name in self.pool_sha and self.pool_sha[name] != ckpt_sha:
            raise SystemExit(f"eval_suite: candidate name {name!r} collides with a different R3 pool checkpoint")
        d.mkdir(parents=True, exist_ok=True)
        cfg = self._config(ckpt_sha)
        summ_path = d / "summary.json"
        summary = _read_json(summ_path) if summ_path.exists() else {"name": name, "completed": [], "results": {}}
        if "config" in summary and summary["config"] != cfg:
            allow_add = bool(getattr(self.args, "allow_add_subtasks", False))
            if allow_add:
                incompat = _additive_config_incompatible_keys(summary["config"], cfg)
                if incompat:
                    raise SystemExit(
                        f"eval_suite: {d.name} cannot extend subtasks because non-additive config keys changed "
                        f"({', '.join(incompat)}); use a new --name or delete that directory"
                    )
            else:
                changed = sorted(k for k in (set(cfg) | set(summary["config"])) if summary["config"].get(k) != cfg.get(k))
                raise SystemExit(
                    f"eval_suite: {d.name} was started with a different config ({', '.join(changed)}); "
                    "use a new --name or delete that directory (or pass --allow-add-subtasks for pure additive backfill)"
                )
        summary["config"] = cfg
        keys = _subtasks(self.args)
        model, adapter, info = load_policy(ckpt, self.device)
        if not (d / "manifest.json").exists():
            man = build_manifest(
                kind="eval_suite",
                model_cfg=model.cfg,
                train_cfg=None,
                model=model,
                seedset=self.seedset,
                n_gpus=1 if self.device.type == "cuda" else 0,
                extra={
                    "label": name,
                    "seedset_name": self.args.seedset,
                    "env_preset": self.env_preset,
                    "library_backend": self.r1_backend,
                    "ckpt_name": ckpt.name,
                    "ckpt_sha256": ckpt_sha,
                },
            )
            _write_json(d / "manifest.json", man)
            self._upload(d, name, [d / "manifest.json"])
        for key in keys:
            if key in summary["completed"]:
                continue
            summary.update(status="running", pending=[k for k in keys if k not in summary["completed"]])
            _write_json(summ_path, summary)
            t0 = time.perf_counter()
            try:
                if self.stop.is_set():
                    raise EvalInterrupted("stop requested")
                if key.startswith("r1_"):
                    head = self._r1(model, adapter, d, key)
                    files = [d / f"{key}.json", d / f"{key}_games.jsonl"]
                elif key.startswith("r2_"):
                    head = self._r2(model, adapter, d, key)
                    files = [d / f"{key}.json", d / f"{key}_items.jsonl"]
                else:
                    head = self._r3(model, name, info, d)
                    files = [d / "r3.json", d / "r3_tables.jsonl"]
            except EvalInterrupted:
                summary.update(status="interrupted", pending=[k for k in keys if k not in summary["completed"]])
                _write_json(summ_path, summary)
                print(f"[eval_suite] {name}: stopped during {key}; rerun the same command to resume", flush=True)
                return EXIT_INTERRUPTED
            head["wall_s"] = round(time.perf_counter() - t0, 3)
            summary["completed"].append(key)
            summary["results"][key] = head
            summary["pending"] = [k for k in keys if k not in summary["completed"]]
            _write_json(summ_path, summary)
            # recovery data goes only after the completion mark is committed
            shutil.rmtree(d / ".parts" / ("r3" if key == "r3" else key), ignore_errors=True)
            (d / ".parts" / f"{key}.progress.jsonl").unlink(missing_ok=True)
            print(f"[eval_suite] {name}: {key} done in {head['wall_s']:.1f}s", flush=True)
            self._upload(d, name, files + [summ_path])
            _after_subtask(key)
            if self.stop.is_set() and summary["pending"]:
                summary["status"] = "interrupted"
                _write_json(summ_path, summary)
                return EXIT_INTERRUPTED
        summary["status"] = "complete"
        _write_json(summ_path, summary)
        self._upload(d, name, [summ_path])
        shutil.rmtree(d / ".parts", ignore_errors=True)
        return 0

    # ---------------------------------------------------------------- watch mode
    def watch(self, ckpt_dir: Path, prefix: str) -> int:
        polls = 0
        step_stride = int(getattr(self.args, "step_stride", 0))
        shard_index = int(getattr(self.args, "shard_index", 0))
        shard_total = int(getattr(self.args, "shard_total", 1))
        while not self.stop.is_set():
            self._snapshot_inputs()
            selected = select_watch_checkpoints(
                ckpt_dir,
                step_stride=step_stride,
                shard_index=shard_index,
                shard_total=shard_total,
            )
            for _, step_str, p in selected:
                name = f"{prefix}_step{step_str}"
                summ = Path(self.args.out) / name / "summary.json"
                if summ.exists():
                    prev = _read_json(summ)
                    if prev.get("status") == "complete" and prev.get("config") == self._config(_sha256(p)):
                        continue
                rc = self.run_one(p, name)  # refuses (SystemExit) if the step was re-written or the config changed
                if rc != 0:
                    return rc
            polls += 1
            if self.args.max_polls and polls >= self.args.max_polls:
                return 0
            for _ in range(int(self.args.poll_s)):
                if self.stop.is_set():
                    break
                time.sleep(1)
        return EXIT_INTERRUPTED


def _csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="R1/R2/R3 evaluation suite for a checkpoint (resumable)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", help="Checkpoint to evaluate")
    src.add_argument("--watch", help="<run>/checkpoints: evaluate every slim checkpoint as it appears")
    ap.add_argument("--every-slim", action="store_true", help="With --watch: evaluate every slim_step_*.pt")
    ap.add_argument("--name", required=True, help="Eval label (watch mode: prefix; `<name>_stepNNNNNNNN`)")
    ap.add_argument("--out", required=True, help="Output root, e.g. <run>/evals")
    ap.add_argument("--seedset", choices=sorted(SEEDSETS), default="accept")
    ap.add_argument("--env-preset", default=None, help="Optional TavernGym RulesConfig preset (e.g. '37.2')")
    ap.add_argument("--r1-tiers", type=_csv, default=list(DEFAULT_TIERS))
    ap.add_argument("--r1-games", type=int, default=512)
    ap.add_argument("--r1-chunk", type=int, default=64, help="Games per resumable R1 chunk")
    ap.add_argument(
        "--r1-backend",
        choices=LIBRARY_BACKENDS,
        default="auto",
        help="R1 library injection backend ('auto': rust for preset=37.2, else python)",
    )
    ap.add_argument("--r1-rust-pool-size", type=int, default=256, help="Entries per round in Rust R1 LibrarySpec")
    ap.add_argument("--r1-rust-late", type=int, default=20, help="Extrapolated late turn in Rust R1 LibrarySpec")
    ap.add_argument("--r2", type=_csv, default=["network", "lookahead"])
    ap.add_argument("--r2-max-per-scenario", type=int, default=None, help="Smoke only; default = all 288 tasks")
    ap.add_argument("--lookahead-sims", type=int, default=256)
    ap.add_argument("--bench-root", default=os.environ.get("AUTOTAVERN_BENCH_ROOT"))
    ap.add_argument("--r3-pool", default=None, help="Directory of .pt files or comma list; names = file stems")
    ap.add_argument("--r3-tables", type=int, default=256)
    ap.add_argument("--r3-chunk", type=int, default=16, help="Tables per resumable R3 chunk")
    ap.add_argument("--decoding", type=_csv, default=["sample", "greedy"], help="First one is the primary (R3 uses it)")
    ap.add_argument("--library", default=None, help="R1 exam library (.jsonl.gz, split=exam)")
    ap.add_argument("--curves", default=None, help="R1 curves JSON from firestone_curves")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--push-run", default=None, help="Upload results to the VPS under this run (category evals)")
    ap.add_argument("--poll-s", type=int, default=60)
    ap.add_argument("--max-polls", type=int, default=0, help="Watch mode: stop after N polls (0 = forever)")
    ap.add_argument(
        "--step-stride",
        type=int,
        default=0,
        help="Watch mode: evaluate only slim checkpoints where step %% stride == 0 (0 = all)",
    )
    ap.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Watch mode: 0-based worker shard index for parallel multi-GPU evaluation",
    )
    ap.add_argument(
        "--shard-total",
        type=int,
        default=1,
        help="Watch mode: total number of parallel shards (>= 1)",
    )
    ap.add_argument(
        "--allow-add-subtasks",
        action="store_true",
        help=(
            "Allow purely additive subtask extension on an existing eval dir (e.g. backfilling --r2 network "
            "or adding greedy/T5 onto an existing quick-curve dir) while keeping all invariant hashes unchanged"
        ),
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bad = [t for t in args.r1_tiers if t not in TIERS] + [x for x in args.decoding if x not in ("sample", "greedy")]
    bad += [m for m in args.r2 if m not in ("network", "lookahead")]
    if bad:
        raise SystemExit(f"eval_suite: unknown tier/decoding/r2 mode: {bad}")
    if any(t != "T0" for t in args.r1_tiers) and not (args.library and args.curves):
        raise SystemExit("eval_suite: R1 tiers T1-T4 need --library (exam split) and --curves")
    if args.watch and not args.every_slim:
        raise SystemExit("eval_suite: --watch needs --every-slim")
    if min(args.r1_chunk, args.r3_chunk) < 1:
        raise SystemExit("eval_suite: chunk sizes must be >= 1")
    if args.step_stride < 0:
        raise SystemExit(f"eval_suite: --step-stride must be >= 0 (got {args.step_stride})")
    if args.shard_total < 1:
        raise SystemExit(f"eval_suite: --shard-total must be >= 1 (got {args.shard_total})")
    if not (0 <= args.shard_index < args.shard_total):
        raise SystemExit(
            f"eval_suite: --shard-index must satisfy 0 <= shard_index < shard_total "
            f"(got {args.shard_index}/{args.shard_total})"
        )
    _safe_name(args.name)
    stop = _Stop()
    handlers: dict[int, Callable] = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        handlers[sig] = signal.signal(sig, stop.set)
    try:
        suite = _Suite(args, stop)
        if args.watch:
            return suite.watch(Path(args.watch), args.name)
        return suite.run_one(Path(args.ckpt), args.name)
    finally:
        for sig, h in handlers.items():
            signal.signal(sig, h)


if __name__ == "__main__":
    sys.exit(main())
