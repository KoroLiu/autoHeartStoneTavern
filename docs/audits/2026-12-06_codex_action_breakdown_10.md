# Codex Red-Team Audit — Full 10-Group Tavern Action Breakdown Dashboard

- **Date**: 2026-12-06
- **Branch**: `agy/action-breakdown-full-10`
- **Files audited**: `src/autotavern_rl/dashboard.py`, `scripts/dashboard_receiver.py`, `tests/test_dashboard_and_caps.py`
- **Auditor**: local `codex exec -s read-only --ephemeral -` (`gpt-6.2-astra`)

## Summary

- **Round 1 Verdict**: `FIX-FIRST` (0 P0, 2 P1, 2 P2).
  1. **P1 #1 (Partial action-data history could mask regression)**: Checking only raw `max(xs)` could allow a 1-row `metrics.jsonl` at `iter 50` to replace a `1..50` embedded chart. -> **Fixed**: check full span over valid action-bearing rows (`min(valid_action_xs) <= min(embedded_iters)` and `max(valid_action_xs) >= max(embedded_iters)`), preserve original chart if an `<svg` card has unreadable iter ticks, and verify every previously-plotted non-`-` series retains >=1 valid data point.
  2. **P1 #2 (Regex `<div>` scanner vulnerable to HTML comments & outer wrapper cards)**: `<!-- </div> -->` or plain non-chart cards could mis-slice or replace unrelated content. -> **Fixed**: replaced with stdlib `html.parser.HTMLParser` (`_find_action_breakdown_card_span`) tracking exact line/column offsets of the innermost `<div class="card">` owning `<h3>Tavern Action Breakdown (%)</h3>` and real `<svg>` / `<div class="empty">` elements.
  3. **P2 #1 & #2**: Added tolerant whitespace tick regex, direct `receiver._ACTION_CHART_SPECS == dashboard._ACTION_CHART_SPECS` equality check, single-point `<circle>` check for skipped out-of-range values, and regression tests for comments, partial history, missing series, unreadable ticks, and plain non-chart cards.
- **Round 2 Verification**:
  - Noted two residual edge cases: raw `'class="empty"' in snippet` could match inside an HTML comment, and a multi-point `<polyline` chart with only 1 parseable tick could pass the span check.
  - **Applied immediately after Round 2**: tracked `has_empty` directly on real `<div class="empty">` elements inside `HTMLParser`, required `len(embedded_iters) >= 2` when `<polyline` is present, and updated the comment regression test.
  - Per `AGENTS.md` §4 (2-round audit cap), no Round 3 was opened.
