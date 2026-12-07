# Codex Red-Team Audit — Stage 3 M1a (37.2 Card Rule-Text Embeddings & Strict Startup Gate)

- **Reviewer**: Local OpenAI Codex CLI (`gpt-6.2-astra`, `read-only` sandbox, stdin diff review)
- **Scope**: `src/autotavern_rl/card_text_emb.py`, `src/autotavern_rl/ppo_train.py`, `src/autotavern_rl/provenance.py`, `scripts/build_card_text_emb.py`, `tests/test_card_text_emb_strict.py`
- **Review Rounds**: 2 (capped per `AGENTS.md` §4)

## Round 1 Findings & Resolution

| Severity | Finding | Resolution |
|---|---|---|
| **P0 #1** | Single-rank failure in DDP (`ppo_train.py`) could hang peer ranks at `dist.barrier()` or subsequent collectives. | Replaced raw `dist.barrier()` with coordinated error exchange across all ranks: strict DDP runs `allow_build=False` on all ranks + `dist.all_gather_object`; non-strict DDP broadcasts rank-0 status via `dist.broadcast_object_list` and gathers non-zero rank errors via `dist.all_gather_object` (finalized after Round 2). |
| **P1 #1** | Stale/mismatched cache with same shape could pass strict validation when `text_emb_sha256=None`. | Added `TEXT_FORMAT_VERSION = "v2_rich_rule_text"` and `_validate_sibling_manifest()`, requiring in strict mode either a complete matching `.manifest.json` (`sha256`, `sim_catalog_sha256`, `text_format_version` all present and equal) or an explicit `expected_sha256` (finalized after Round 2). |
| **P1 #2** | Strict DDP rank 0 still used `allow_build=True`, allowing accidental on-the-fly model download on typo paths. | Strict DDP now passes `allow_build=False` on all ranks (including rank 0). |
| **P1 #3** | `min_nonzero_coverage=0` could allow an all-zero table in strict mode. | Added independent `require_nonzero=strict` check in `validate_text_emb_table()` rejecting `nonzero_rows == 0` regardless of threshold. |
| **P1 #4** | `_encode_card_rule_texts` encoded empty strings `""` into non-zero vectors, inflating coverage if `cid`s were missing. | Changed `_encode_card_rule_texts` to encode only non-empty text rows (`texts[i].strip() != ""`) and scatter back to their original indices, keeping empty/missing rows strictly zero. |
| **P2 #1** | Strict load zeroed `loaded[0] = 0.0` before validation/SHA check, masking corruption in row 0. | Row-0 zeroing is now restricted to non-strict mode; strict mode validates the raw on-disk array verbatim. |
| **P2 #2** | Concurrent builds to the same output path could interleave `.npy` and `.manifest.json`. | Computed `file_sha256` from the temp `.npy` before atomic `os.replace`; full multi-process build locking deferred to `docs/backlog.md` (offline single-shot build tool). |

## Round 2 Verification

- Codex Round 2 confirmed **4/6 fixed** (`P1 #2`, `P1 #3`, `P1 #4`, `P2 #1`) and flagged two remaining edge cases on `P0 #1` (non-strict DDP non-zero rank error coordination) and `P1 #1` (missing or empty `{}` manifest accepted when `expected_sha256=None`).
- Both remaining edge cases were fixed directly after Round 2 and covered by regression unit tests in `tests/test_card_text_emb_strict.py` (`test_codex_review_regressions_row0_zero_threshold_manifest_and_empty_text`) and `tests/test_stage2b_init_and_warmup.py`.
