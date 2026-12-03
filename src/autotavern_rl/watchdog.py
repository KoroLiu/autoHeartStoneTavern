"""PPO training watchdog, TavernGym action breakdown, normalized entropy, and WeChat notifications."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch

RUN_STATUSES: tuple[str, ...] = (
    "running",
    "waiting_gpu",
    "completed",
    "halted_anomaly",
    "failed",
)

# Exact 245-action partition matching EntityTransformerPolicy (model.py) and crates/taverngym/src/actions.rs
ACTION_GROUPS: tuple[tuple[str, int, int], ...] = (
    ("end_turn", 0, 1),          # 0: EndTurn
    ("refresh", 1, 2),           # 1: Refresh
    ("freeze", 2, 3),            # 2: Freeze
    ("upgrade", 3, 4),           # 3: Upgrade
    ("hero_other", 4, 8),        # 4..7: HeroPower(0..1), DarkGift, Cancel
    ("buy", 8, 16),              # 8..15: Buy(shop 0..7)
    ("sell", 16, 23),            # 16..22: Sell(board 0..6)
    ("activate_choose", 23, 46), # 23..45: Activate(board 0..6) + Choose(option 0..15)
    ("play_mag", 46, 196),       # 46..195: Play(hand 0..9, pos 0..7) + Magnetize(hand 0..9, board 0..6)
    ("move", 196, 245),          # 196..244: Move(board from 0..6, to 0..6)
)
ACTION_GROUP_NAMES: tuple[str, ...] = tuple(name for name, _, _ in ACTION_GROUPS)
N_ACTIONS = 245


def _build_action_lut() -> np.ndarray:
    lut = np.full(N_ACTIONS, -1, dtype=np.int64)
    for idx, (_, lo, hi) in enumerate(ACTION_GROUPS):
        lut[lo:hi] = idx
    assert int((lut < 0).sum()) == 0, "ACTION_GROUPS must cover 0..244 completely"
    return lut


_ACTION_GROUP_LUT = _build_action_lut()


def count_action_groups(actions: np.ndarray | Sequence[int]) -> np.ndarray:
    """Count actions per TavernGym action group in O(N) using a precomputed 245-entry LUT."""
    arr = np.asarray(actions, dtype=np.int64).ravel()
    if arr.size == 0:
        return np.zeros(len(ACTION_GROUPS), dtype=np.int64)
    valid = (arr >= 0) & (arr < N_ACTIONS)
    if not bool(valid.all()):
        arr = arr[valid]
    if arr.size == 0:
        return np.zeros(len(ACTION_GROUPS), dtype=np.int64)
    group_ids = _ACTION_GROUP_LUT[arr]
    return np.bincount(group_ids, minlength=len(ACTION_GROUPS)).astype(np.int64)


def action_counts_to_fracs(counts: np.ndarray | Sequence[float]) -> dict[str, float]:
    """Convert group counts into normalized action fractions."""
    arr = np.asarray(counts, dtype=np.float64)
    total = float(arr.sum())
    if total <= 0.0:
        return {name: 0.0 for name in ACTION_GROUP_NAMES}
    return {name: round(float(arr[i]) / total, 6) for i, name in enumerate(ACTION_GROUP_NAMES)}


def compute_action_fracs(actions: np.ndarray | Sequence[int]) -> dict[str, float]:
    """Compute TavernGym action-group fractions directly from integer action indices."""
    return action_counts_to_fracs(count_action_groups(actions))


def compute_normalized_entropy(
    dist_entropy: torch.Tensor,
    action_mask: torch.Tensor,
) -> tuple[float, int]:
    """Compute sum(H / ln(K_valid)) and eligible sample count on steps with K_valid >= 2."""
    valid_k = action_mask.bool().sum(dim=-1)
    elig = valid_k >= 2
    n_elig = int(elig.sum().item())
    if n_elig == 0:
        return 0.0, 0
    ent = dist_entropy.float()[elig]
    denom = torch.log(valid_k[elig].float())
    norm_h = (ent / denom).clamp(0.0, 1.0)
    return float(norm_h.sum().item()), n_elig


def build_dashboard_url(
    run_name: str,
    public_base_url: str | None = None,
    view_token: str | None = None,
) -> str:
    """Build a direct browser link to a run's live dashboard if public/push URL is configured."""
    base = (public_base_url or os.environ.get("AUTOTAVERN_DASHBOARD_PUBLIC_URL", "")).strip()
    if not base:
        push_url = os.environ.get("AUTOTAVERN_DASHBOARD_PUSH_URL", "").strip()
        if push_url:
            base = push_url[:-7] if push_url.endswith("/upload") else push_url.rsplit("/", 1)[0]
    if not base:
        return ""
    tok = (
        view_token
        if view_token is not None
        else os.environ.get("AUTOTAVERN_VIEW_TOKEN", "")
    ).strip()
    qs = f"?key={urllib.parse.quote(tok, safe='')}" if tok else ""
    return f"{base.rstrip('/')}/runs/{urllib.parse.quote(run_name, safe='')}.html{qs}"


def _build_http_opener() -> urllib.request.OpenerDirector:
    no_proxy = os.environ.get("AUTOTAVERN_NOTIFY_NO_PROXY", "1").strip().lower() not in ("0", "false", "no")
    return (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if no_proxy
        else urllib.request.build_opener()
    )


def send_wechat_notification(
    title: str,
    content_md: str,
    *,
    dashboard_url: str = "",
    timeout_s: float = 8.0,
) -> dict[str, bool | None]:
    """Best-effort WeChat push via WxPusher (primary) and/or ServerChan (compatible). Never raises."""
    results: dict[str, bool | None] = {"wxpusher": None, "serverchan": None}
    opener = _build_http_opener()

    full_md = content_md
    if dashboard_url and dashboard_url not in full_md:
        full_md = f"{full_md}\n\n[查看实时看板]({dashboard_url})"

    # Channel 1: WxPusher (free 500/day, no real-name verification required)
    wx_token = os.environ.get("WXPUSHER_APP_TOKEN", "").strip()
    wx_uid_raw = os.environ.get("WXPUSHER_UID", "").strip()
    if wx_token and wx_uid_raw:
        uids = [u.strip() for u in wx_uid_raw.split(",") if u.strip()]
        if uids:
            wx_url = os.environ.get(
                "WXPUSHER_API_URL", "https://wxpusher.zjiecode.com/api/send/message"
            ).strip()
            payload: dict[str, Any] = {
                "appToken": wx_token,
                "content": full_md,
                "summary": title[:100],
                "contentType": 3,  # Markdown
                "uids": uids,
            }
            if dashboard_url:
                payload["url"] = dashboard_url[:1000]
            req = urllib.request.Request(
                wx_url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            try:
                with opener.open(req, timeout=timeout_s) as resp:
                    ok = 200 <= int(resp.status) < 300
                    body_txt = resp.read().decode("utf-8", errors="replace")
                    if ok and body_txt:
                        try:
                            data = json.loads(body_txt)
                            if "code" in data:
                                ok = int(data["code"]) == 1000
                        except (ValueError, TypeError):
                            pass
                    results["wxpusher"] = ok
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                print(f"[watchdog] WxPusher notification failed (non-fatal): {type(exc).__name__}", flush=True)
                results["wxpusher"] = False

    # Channel 2: ServerChan (compatible fallback)
    sc_key = os.environ.get("SERVERCHAN_SENDKEY", "").strip()
    if sc_key:
        sc_base = os.environ.get("SERVERCHAN_API_BASE", "https://sctapi.ftqq.com").strip().rstrip("/")
        sc_url = f"{sc_base}/{urllib.parse.quote(sc_key, safe='')}.send"
        sc_payload = {
            "title": title[:32],
            "desp": full_md,
        }
        req = urllib.request.Request(
            sc_url,
            data=json.dumps(sc_payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                ok = 200 <= int(resp.status) < 300
                body_txt = resp.read().decode("utf-8", errors="replace")
                if ok and body_txt:
                    try:
                        data = json.loads(body_txt)
                        if "code" in data:
                            ok = int(data["code"]) == 0
                    except (ValueError, TypeError):
                        pass
                results["serverchan"] = ok
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[watchdog] ServerChan notification failed (non-fatal): {type(exc).__name__}", flush=True)
            results["serverchan"] = False

    return results


@dataclass
class WatchdogConfig:
    dpg_halt_threshold: float = 1500.0
    dpg_halt_streak: int = 3

    move_freeze_warn_threshold: float = 0.55
    move_freeze_warn_streak: int = 5
    end_turn_warn_threshold: float = 0.50
    end_turn_warn_streak: int = 5

    norm_entropy_warn_threshold: float = 0.12
    kl_abort_warn_streak: int = 5

    ratio_err_warn_fp32: float = 1e-3
    ratio_err_warn_bf16: float = 0.05
    truncated_rate_warn_threshold: float = 0.02

    fps_drop_ratio: float = 0.30
    fps_window: int = 20
    fps_min_history: int = 5

    ev_warn_min_iter: int = 80
    ev_warn_threshold: float = 0.0

    milestones: tuple[float, ...] = (5.0, 4.0, 3.5)
    cooldown_s: float = 1800.0


@dataclass
class WatchdogAlert:
    level: str  # "halt" | "warn" | "milestone"
    code: str
    title: str
    message: str
    suggestion: str

    def to_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "code": self.code,
            "title": self.title,
            "message": self.message,
            "suggestion": self.suggestion,
        }


@dataclass
class WatchdogReport:
    health: str  # "HEALTHY" | "WARNING" | "HALTED"
    should_halt: bool
    alerts: list[WatchdogAlert] = field(default_factory=list)
    alerts_to_notify: list[WatchdogAlert] = field(default_factory=list)


def _is_finite_number(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


class PPOWatchdog:
    """Domain-specific PPO anomaly detector with red-line halting, cooled yellow alerts, and milestones."""

    _FINITE_KEYS = (
        "policy_loss",
        "value_loss",
        "placement_loss",
        "entropy",
        "approx_kl",
        "grad_norm",
    )

    def __init__(self, cfg: WatchdogConfig | None = None) -> None:
        self.cfg = cfg or WatchdogConfig()
        self.high_dpg_streak = 0
        self.move_freeze_streak = 0
        self.end_turn_streak = 0
        self.kl_abort_streak = 0
        self.fps_history: deque[float] = deque(maxlen=max(1, self.cfg.fps_window))
        self.reached_milestones: set[float] = set()
        self.last_notified_at: dict[str, float] = {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "high_dpg_streak": self.high_dpg_streak,
            "move_freeze_streak": self.move_freeze_streak,
            "end_turn_streak": self.end_turn_streak,
            "kl_abort_streak": self.kl_abort_streak,
            "fps_history": list(self.fps_history),
            "reached_milestones": sorted(self.reached_milestones),
            "last_notified_at": dict(self.last_notified_at),
        }

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None:
        if not state:
            return
        self.high_dpg_streak = int(state.get("high_dpg_streak", 0))
        self.move_freeze_streak = int(state.get("move_freeze_streak", 0))
        self.end_turn_streak = int(state.get("end_turn_streak", 0))
        self.kl_abort_streak = int(state.get("kl_abort_streak", 0))
        self.fps_history = deque(
            (float(v) for v in state.get("fps_history", ()) if _is_finite_number(v) and float(v) > 0.0),
            maxlen=max(1, self.cfg.fps_window),
        )
        self.reached_milestones = {float(v) for v in state.get("reached_milestones", ())}
        self.last_notified_at = {
            str(k): float(v)
            for k, v in (state.get("last_notified_at") or {}).items()
            if _is_finite_number(v)
        }

    def evaluate(self, rec: Mapping[str, Any], now: float | None = None) -> WatchdogReport:
        ts = time.time() if now is None else float(now)
        alerts: list[WatchdogAlert] = []
        should_halt = False

        # --- RED LINE 1: NaN / Inf in loss or grad ---
        bad_fields: list[str] = []
        if bool(rec.get("nan_detected")):
            bad_fields.append("nan_detected")
        for key in self._FINITE_KEYS:
            if key in rec and not _is_finite_number(rec[key]):
                bad_fields.append(key)
        if bad_fields:
            should_halt = True
            alerts.append(
                WatchdogAlert(
                    level="halt",
                    code="halt_nan_inf",
                    title="数值爆炸熔断 (NaN/Inf)",
                    message=f"检测到非有限数值：{', '.join(bad_fields)}，已触发红线熔断并保住上一安全断点。",
                    suggestion="检查学习率 lr、grad_norm_clip、AMP 精度或异常观测值，确认后从上一安全 checkpoint 恢复。",
                )
            )

        # --- RED LINE 2: Severe action-loop explosion (dec/g > 1500 for 3 consecutive iters) ---
        dpg = rec.get("decisions_per_game")
        if _is_finite_number(dpg) and float(dpg) > self.cfg.dpg_halt_threshold:
            self.high_dpg_streak += 1
        else:
            self.high_dpg_streak = 0
        if self.high_dpg_streak >= self.cfg.dpg_halt_streak:
            should_halt = True
            alerts.append(
                WatchdogAlert(
                    level="halt",
                    code="halt_dpg_loop",
                    title="单局步数暴涨熔断 (dec/g 刷动作)",
                    message=(
                        f"dec/g={float(dpg):.0f} 已连续 {self.high_dpg_streak} 轮超过红线 "
                        f"{self.cfg.dpg_halt_threshold:.0f}，疑似陷入刷动作死循环，已自动熔断。"
                    ),
                    suggestion="核查 turn_action_caps 是否生效、动作占比中 Move/Freeze 是否异常，并考虑下调 entropy_coef。",
                )
            )

        # --- YELLOW LINE 1 & 2: Action-group distribution anomalies ---
        action_fracs = rec.get("action_fracs")
        if isinstance(action_fracs, Mapping) and action_fracs:
            mf = float(action_fracs.get("move", 0.0)) + float(action_fracs.get("freeze", 0.0))
            if mf > self.cfg.move_freeze_warn_threshold:
                self.move_freeze_streak += 1
            else:
                self.move_freeze_streak = 0
            if self.move_freeze_streak >= self.cfg.move_freeze_warn_streak:
                alerts.append(
                    WatchdogAlert(
                        level="warn",
                        code="warn_move_freeze",
                        title="无意义换位/冻结占比偏高",
                        message=(
                            f"Move+Freeze={mf * 100:.1f}% 已连续 {self.move_freeze_streak} 轮超过 "
                            f"{self.cfg.move_freeze_warn_threshold * 100:.0f}%。"
                        ),
                        suggestion="检查 turn_action_caps 是否偏宽松，或适当降低 entropy_coef 避免模型靠换位/冻结刷熵。",
                    )
                )

            et = float(action_fracs.get("end_turn", 0.0))
            if et > self.cfg.end_turn_warn_threshold:
                self.end_turn_streak += 1
            else:
                self.end_turn_streak = 0
            if self.end_turn_streak >= self.cfg.end_turn_warn_streak:
                alerts.append(
                    WatchdogAlert(
                        level="warn",
                        code="warn_end_turn",
                        title="空过回合占比过高 (疑似摆烂)",
                        message=(
                            f"EndTurn={et * 100:.1f}% 已连续 {self.end_turn_streak} 轮超过 "
                            f"{self.cfg.end_turn_warn_threshold * 100:.0f}%。"
                        ),
                        suggestion="模型可能过早学会跳过回合止损，建议核查 value_loss、lr 与熵正则权重。",
                    )
                )

        # --- YELLOW LINE 3: Normalized entropy collapse ---
        norm_ent = rec.get("norm_entropy")
        norm_ent_samples = int(rec.get("norm_entropy_samples", 1))
        if norm_ent_samples > 0 and _is_finite_number(norm_ent) and float(norm_ent) < self.cfg.norm_entropy_warn_threshold:
            alerts.append(
                WatchdogAlert(
                    level="warn",
                    code="warn_norm_entropy",
                    title="归一化熵过低 (策略坍塌风险)",
                    message=(
                        f"norm_entropy={float(norm_ent):.3f} 低于警戒线 {self.cfg.norm_entropy_warn_threshold:.2f} "
                        f"(仅统计 K_valid>=2 决策步)。"
                    ),
                    suggestion="策略探索严重不足，建议适当增大 entropy_coef 或调低学习率 lr。",
                )
            )

        # --- YELLOW LINE 4: Repeated KL abort ---
        kl_aborted = float(rec.get("kl_aborted", 0.0) or 0.0) > 0.5
        if kl_aborted:
            self.kl_abort_streak += 1
        else:
            self.kl_abort_streak = 0
        if self.kl_abort_streak >= self.cfg.kl_abort_warn_streak:
            alerts.append(
                WatchdogAlert(
                    level="warn",
                    code="warn_kl_abort",
                    title="连续触发 KL 熔断",
                    message=f"已连续 {self.kl_abort_streak} 轮触发 approx_kl 早停，策略更新步幅过大。",
                    suggestion="建议下调学习率 lr（如减半）、检查优势标准化或收紧 clip_eps。",
                )
            )

        # --- YELLOW LINE 5: On-policy ratio parity error ---
        ratio_err = rec.get("first_mb_ratio_max_err")
        precision = str(rec.get("precision", "fp32"))
        ratio_limit = (
            self.cfg.ratio_err_warn_bf16 if precision == "amp_bf16" else self.cfg.ratio_err_warn_fp32
        )
        if _is_finite_number(ratio_err) and float(ratio_err) > ratio_limit:
            alerts.append(
                WatchdogAlert(
                    level="warn",
                    code="warn_ratio_err",
                    title="首个微批 Ratio 一致性越界",
                    message=(
                        f"first_mb_ratio_max_err={float(ratio_err):.5f} 超过 {precision} 阈值 {ratio_limit:g}。"
                    ),
                    suggestion="核查 rollout 与 update 间是否存在 dropout/eval 模式不一致、权重同步问题或 AMP 数值漂移。",
                )
            )

        # --- YELLOW LINE 6: Engine truncated games ---
        trunc = rec.get("truncated_game_rate")
        if _is_finite_number(trunc) and float(trunc) > self.cfg.truncated_rate_warn_threshold:
            alerts.append(
                WatchdogAlert(
                    level="warn",
                    code="warn_truncated",
                    title="引擎截断局率偏高",
                    message=(
                        f"truncated_game_rate={float(trunc) * 100:.2f}% 超过阈值 "
                        f"{self.cfg.truncated_rate_warn_threshold * 100:.1f}%。"
                    ),
                    suggestion="存在大量对局触发引擎回合上限截断，建议检查对局节奏与 turn_action_caps 设置。",
                )
            )

        # --- YELLOW LINE 7: Throughput sudden collapse (<30% rolling mean) ---
        fps = rec.get("decisions_per_sec")
        if _is_finite_number(fps) and float(fps) > 0.0:
            fps_f = float(fps)
            dropped = False
            if len(self.fps_history) >= self.cfg.fps_min_history:
                rolling_mean = sum(self.fps_history) / len(self.fps_history)
                if rolling_mean > 0.0 and fps_f < self.cfg.fps_drop_ratio * rolling_mean:
                    dropped = True
                    alerts.append(
                        WatchdogAlert(
                            level="warn",
                            code="warn_fps_drop",
                            title="训练吞吐骤降",
                            message=(
                                f"当前吞吐 {fps_f:.0f} dec/s 跌破近 {len(self.fps_history)} 轮均值 "
                                f"{rolling_mean:.0f} dec/s 的 {self.cfg.fps_drop_ratio * 100:.0f}%。"
                            ),
                            suggestion="检查宿主机 CPU 线程竞争、GPU 降频、磁盘 I/O 或同机其他任务干扰。",
                        )
                    )
            if not dropped:
                self.fps_history.append(fps_f)

        # --- YELLOW LINE 8: Negative Explained Variance after warmup (iter >= 80) ---
        iteration = int(rec.get("iteration", 0) or 0)
        ev = rec.get("explained_variance")
        if iteration >= self.cfg.ev_warn_min_iter and _is_finite_number(ev) and float(ev) < self.cfg.ev_warn_threshold:
            alerts.append(
                WatchdogAlert(
                    level="warn",
                    code="warn_neg_ev",
                    title="价值网络解释方差为负 (EV < 0)",
                    message=f"iter={iteration} 处 explained_variance={float(ev):.3f} < 0，价值预测差于常数均值。",
                    suggestion="检查 value_coef、GAE (gamma/gae_lambda) 与回报尺度，或降低 lr 稳定 critic 拟合。",
                )
            )

        # --- MILESTONES: First time avg_placement breaks <= 5.0 / 4.0 / 3.5 ---
        avg_pl = rec.get("avg_placement")
        if not should_halt and _is_finite_number(avg_pl):
            avg_pl_f = float(avg_pl)
            for target in sorted(self.cfg.milestones, reverse=True):
                if target not in self.reached_milestones and avg_pl_f <= target:
                    self.reached_milestones.add(target)
                    extra = " (Rung 1 基线验收达标！)" if target <= 3.5 else ""
                    alerts.append(
                        WatchdogAlert(
                            level="milestone",
                            code=f"milestone_place_{target:.1f}",
                            title=f"里程碑突破：平均名次 <= {target:.1f}{extra}",
                            message=f"iter={iteration} 首次突破 avg_placement={avg_pl_f:.2f} (目标 <= {target:.1f})。",
                            suggestion="建议在看板核对 TavernBench 准确率与动作分布，准备推进下一阶段验收。"
                            if target <= 3.5
                            else "训练曲线稳步爬坡，继续观察后续收敛趋势。",
                        )
                    )

        # Filter notifications through per-rule cooldown (halt and milestone bypass cooldown)
        alerts_to_notify: list[WatchdogAlert] = []
        for al in alerts:
            if al.level in ("halt", "milestone"):
                alerts_to_notify.append(al)
                self.last_notified_at[al.code] = ts
            else:
                prev_ts = self.last_notified_at.get(al.code, -1e18)
                if ts - prev_ts >= self.cfg.cooldown_s:
                    alerts_to_notify.append(al)
                    self.last_notified_at[al.code] = ts

        if should_halt:
            health = "HALTED"
        elif any(a.level == "warn" for a in alerts):
            health = "WARNING"
        else:
            health = "HEALTHY"

        return WatchdogReport(
            health=health,
            should_halt=should_halt,
            alerts=alerts,
            alerts_to_notify=alerts_to_notify,
        )


def format_watchdog_notification(
    run_name: str,
    rec: Mapping[str, Any],
    alerts: Sequence[WatchdogAlert],
    dashboard_url: str = "",
) -> tuple[str, str]:
    """Format concise title and Markdown body for WeChat push."""
    levels = {a.level for a in alerts}
    if "halt" in levels:
        prefix = "[红线熔断]"
    elif "warn" in levels:
        prefix = "[训练告警]"
    else:
        prefix = "[训练喜报]"

    first_title = alerts[0].title if alerts else "状态更新"
    title = f"{prefix} {run_name}: {first_title}"

    it = rec.get("iteration", "-")
    place = f"{float(rec['avg_placement']):.2f}" if _is_finite_number(rec.get("avg_placement")) else "-"
    top4 = f"{float(rec['top4_rate']) * 100:.1f}%" if _is_finite_number(rec.get("top4_rate")) else "-"
    dpg = f"{float(rec['decisions_per_game']):.0f}" if _is_finite_number(rec.get("decisions_per_game")) else "-"
    nent = f"{float(rec['norm_entropy']):.3f}" if _is_finite_number(rec.get("norm_entropy")) else "-"
    ev = f"{float(rec['explained_variance']):.3f}" if _is_finite_number(rec.get("explained_variance")) else "-"
    fps = f"{float(rec['decisions_per_sec']):.0f}" if _is_finite_number(rec.get("decisions_per_sec")) else "-"

    lines = [
        f"### {title}",
        f"- **任务**: `{run_name}` | **轮次**: `iter {it}`",
        f"- **核心指标**: 名次 `{place}` | Top4 `{top4}` | dec/g `{dpg}` | norm_ent `{nent}` | EV `{ev}` | fps `{fps}`",
        "",
    ]
    for al in alerts:
        lines.append(f"**{al.title}**")
        lines.append(f"- 现象：{al.message}")
        lines.append(f"- 建议：{al.suggestion}")
        lines.append("")
    if dashboard_url:
        lines.append(f"[点击直达实时看板]({dashboard_url})")
    return title, "\n".join(lines).strip()
