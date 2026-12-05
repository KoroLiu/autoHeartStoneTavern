# Codex Read-Only Red-Team Audit — Stage 2A Milestone M3

- **Date**: 2026-12-05
- **Scope**: Task 13 (`artifact_sync.py`, `dashboard_receiver.py`, `pull_vps_data.py`, `ppo_train.py` hookup, `checkpoint.py`) and Task 14 (`lab_guard.py`, `configs/lab_guard.yaml`, `scripts/run_side_worker.sh`) + tests
- **Auditor**: OpenAI Codex CLI (`codex exec -s read-only --ephemeral -`, model `gpt-6.2-astra`, reasoning effort `high`), diff via stdin
- **Author**: Claude Code
- **Rounds**: 2 (cap per `AGENTS.md` §4). Round 1 on `7b4d374` (`git diff origin/main...HEAD`). Round 2 only checked the Round-1 fixes (`git diff 7b4d374..157b4bf`), with "no new findings except P0".

## Resolution summary

R1 verdict **FIX-FIRST** (3 P0, 13 P1, 4 P2). R2 verdict **FIX-FIRST**: 9 FIXED, 7 NOT FIXED, no new P0. The 7 NOT FIXED items were fixed after R2 in `2f7d176` without a third Codex round (the cap allows no round 3). Each fix after R1 and after R2 has a test that fails on the pre-fix commit (`7b4d374` and `157b4bf`) and passes after the fix.

| R1 # | Sev | Finding (short) | R1 fix (`d849890`, `157b4bf`) | R2 | After R2 (`2f7d176`) |
|---|---|---|---|---|---|
| 1 | P0 | Crash between file swap and metadata write could confirm wrong bytes | "committed" needs metadata + on-disk size match; metadata dropped before swap | NOT FIXED (same-size corruption) | committed replies re-hash the bytes; failing copy is un-committed and re-uploaded |
| 2 | P0 | Client treats any HTTP 200 as success | status fields, chunk offset echo, commit sha256/size all checked | FIXED | — |
| 3 | P0 | Same-name ckpt with different bytes overwrites the only VPS copy | ckpt immutable on VPS; new bytes stored as `slim_step_N.<sha12>.pt` | NOT FIXED (concurrent duplicate re-commit) | chunk/commit for already-committed bytes never stage or touch the committed file |
| 4 | P1 | Full runs/ quota blocks every later upload retry | retry at startup and on slim `DiskGuardError` | FIXED | — |
| 5 | P1 | Upload setup exception kills rank 0 | setup wrapped, warn only | FIXED | — |
| 6 | P1 | Old worker may mark/prune after drain timeout | `close()` cancels queued jobs; `should_stop` before mark/prune | NOT FIXED (check-then-act window) | `mutation_lock` held around mark/prune and by `close()` |
| 7 | P1 | Growing log never commits on a flaky link | cut-off prefix resumed first | FIXED | — |
| 8 | P1 | No view key → checkpoints public | `/api/files`, `/files/*` return 403 without a view key | FIXED | — |
| 9 | P1 | Concurrent chunks breach 5 GiB floor | in-flight bytes reserved under one lock | FIXED | — |
| 10 | P1 | Idle double-check not on the same GPUs | streak only if the previous pick is still idle | FIXED | — |
| 11 | P1 | Two side workers can over-claim before CUDA shows up | node-local `GpuClaims` (flock), re-check + claim under lock | NOT FIXED (lock-free stale cleanup races a fresh claim) | stale claims deleted only by a reader holding the lock |
| 12 | P1 | `--n-gpus 0` bypasses cap | `1 <= n <= max_gpus_total` enforced | FIXED | — |
| 13 | P1 | Yield waits only for the group leader | wait for the whole process group 120 s, then SIGKILL | NOT FIXED (`yielded` even if group survives) | surviving group → state `failed`, rc 1, no relaunch |
| 14 | P1 | Killing the guard orphans the job | SIGTERM/SIGHUP → SystemExit → job stopped, claim released | NOT FIXED (window before `try`) | `try` starts right after launch |
| 15 | P1 | Side mode ignores `--gpu-ids`, wait flags | `--gpu-ids` rejected; wait flags override yaml | FIXED | — |
| 16 | P1 | Pull treats unreadable listing as empty | per-run listing failure counted, no legacy overwrite | NOT FIXED (`--all` path) | `--all` counts unreadable listing as failure |
| 17 | P2 | Main `--wait-poll-s` default 60 → 30 | plan-mandated, kept → `docs/backlog.md` | — | — |
| 18 | P2 | Chunk cap 10 MiB vs 8 MiB protocol | → `docs/backlog.md` | — | — |
| 19 | P2 | Name regex accepts trailing newline | → `docs/backlog.md` | — | — |
| 20 | P2 | Lock table grows on status queries | → `docs/backlog.md` | — | — |

Nothing is left disputed for Koro. Because the post-R2 fixes did not get a Codex pass, Koro may request one more read-only check of `157b4bf..2f7d176` if wanted.

---

## Round 1 — raw output (verdict FIX-FIRST)

1. [P0] `scripts/dashboard_receiver.py:526` — VPS 可能把错误的文件确认成已提交 — 提交同名新版时，第 606 行先替换文件，再写元数据。如果两步之间进程退出，磁盘上是新版内容和旧版元数据。旧版客户端重试时，`/upload_status` 只检查文件存在及元数据，直接返回成功，本地旧版随后可能被删除。文件被截短也会误报成功 — 将内容按 SHA-256 存为不可变对象，校验后原子切换索引。重复确认和幂等提交都要核实对应对象，不能仅凭旧元数据放行。

2. [P0] `src/autotavern_rl/artifact_sync.py:209` — 客户端把任意 HTTP 200 当成 VPS 校验成功 — 反向代理若把认证失败重定向到返回 200 的登录页，`_request` 会把 HTML 解析成空字典。状态查询继续、分块按默认偏移前进、提交响应正文又被忽略，最终仍会 `mark_uploaded` 并允许删除本地 checkpoint — 严格检查每步响应。分块确认必须返回预期的下一偏移，提交确认必须返回 `committed is True` 以及匹配的 SHA-256 和大小。协议不符即保留本地文件。

3. [P0] `scripts/dashboard_receiver.py:606` — 同名 checkpoint 的成功提交也能覆盖此前唯一的备份 — 两个节点用了相同的 `run_dir.name`，或从旧步数重新训练，都会生成相同的 `run/ckpt/slim_step_*.pt`。第一份经确认并从本地清理后，第二份只要自身校验正确，就能覆盖第一份，两次上传均显示成功 — 对 `ckpt` 实行不可变提交。同名同摘要允许重试，同名不同摘要返回 409，或按摘要保留两个版本。可更新的 metrics 等文件继续按名称发布。

4. [P1] `src/autotavern_rl/ppo_train.py:1108` — 本地配额满后，待上传 checkpoint 可能永远没有重试机会 — VPS 断线期间积累的 slim 使下一次 `save_slim` 抛出 `DiskGuardError`。即使 VPS 随后恢复，后台任务仍只在保存成功后提交，旧文件占着配额，新文件也存不进去。重启同一训练仍可能遇到这个循环 — 在启动时和保存遇到配额错误时，也提交一次去重的待上传扫描。继续只清理已确认的版本。

5. [P1] `src/autotavern_rl/ppo_train.py:1063` — 上传初始化异常会直接打断 rank 0 — `is_configured()` 在训练主线程解析 URL、读取配置文件。格式错误的 URL 或非 UTF-8 的 `.env.vps.local` 都可能抛异常，后台线程创建失败也没有隔离。在 DDP 下，其他 rank 可能继续等 rank 0 — 把端点解析和线程启动放进同一个异常处理边界，失败时告警并让各 rank 继续训练。

6. [P1] `src/autotavern_rl/ppo_train.py:1469` — drain 超时只停止等待，旧 worker 仍能上传、标记和删除文件 — `close()` 把结束标记放在队尾。若调用方在同一 Python 进程里再次调用 `run_training`，上一轮 worker 仍可能处理同一目录，与新一轮保存或清理并发 — 超时后取消排队任务，让执行中的任务在下一块及 `mark_uploaded`、`prune_slim` 之前检查取消状态。返回后应保证旧 worker 不再修改本地 checkpoint。

7. [P1] `src/autotavern_rl/artifact_sync.py:178` — 增长中的日志在断线后无法从原偏移续传 — 每次重试都重新取当前大小并计算摘要。若 metrics 在断线后追加了一行，接收端就把已有 `.part` 判为另一个版本并从零开始。慢链路反复中断时，即使每次都传了大量数据，也可能始终没有一份已提交日志 — 保留待传前缀的大小和摘要，先续完该前缀，再发布后续增长的版本。

8. [P1] `scripts/dashboard_receiver.py:649` — 未配置 view key 时，新接口会公开 checkpoint 和诊断文件 — `_check_view_auth` 在 `view_token` 为空时直接放行。能访问服务的人就能通过 `/api/files` 枚举文件并从 `/files/` 下载权重 — 对这两个新接口强制要求非空 view key。缺少配置时关闭文件查看接口，或在启动时明确报错。

9. [P1] `scripts/dashboard_receiver.py:556` — 并发上传可以突破 5 GiB 磁盘余量下限 — 两个不同文件的分块请求可以同时读到同一份可用空间，各自检查均通过，合计写入后却低于下限，两个请求也都不会返回 507 — 在接收进程内统一预留在途写入字节，检查和预留在同一把锁下完成，写入结束后释放预留。

10. [P1] `src/autotavern_rl/lab_guard.py:124` — 两次确认没有核对同一批 GPU — `candidate` 刚从本轮 `idle` 选出，`set(candidate).issubset(set(idle))` 恒为真。第一次只有 GPU 6 空闲，第二次只有 GPU 7 空闲，仍会增加连续次数 — 用上轮的 `last_selected` 对照本轮空闲集合。原候选有卡变忙就重新选卡，并把新候选从第一次确认算起。

11. [P1] `src/autotavern_rl/lab_guard.py:565` — 四卡预算从观察到启动之间没有预留 — 两个副任务可同时通过最后一次轮询，在对方建立 CUDA 上下文前领取相同的卡。若选卡偏好不同，也可能各取不同的卡，与已有主训练合计超过四卡 — 用节点上同一用户共享的锁和 GPU 预留记录，在锁内复查并登记卡号。预算同时计入可见进程和已领取但尚未出现在 GPU 上的任务。

12. [P1] `src/autotavern_rl/lab_guard.py:676` — `--n-gpus 0` 能绕过四卡预算 — 零张卡会通过数量和预算判断，默认高序号选卡分支的 `idle[-0:]` 却会选中全部空闲卡。反过来，请求数超过固定总上限会一直等待 — 副任务启动前要求 `1 <= n_gpus <= max_gpus_total`，无效请求直接报错。

13. [P1] `src/autotavern_rl/lab_guard.py:600` — 让出时只等待组长退出，可能留下仍占卡的子进程 — 组长收到 SIGTERM 后先退出，而某个子进程忽略信号时，`proc.wait()` 已成功，因此不会执行 SIGKILL。即使硬杀后的第二次等待超时，代码也会记录 `yielded` 并重新排队 — 启动时保存进程组 ID，以整组退出作为让出成功条件。120 秒后对残余进程组发 SIGKILL，确认释放后再记录 `yielded`。

14. [P1] `src/autotavern_rl/lab_guard.py:503` — 停掉守护程序可能留下脱管的副任务 — 子任务在独立会话启动，守护程序没有覆盖其生命周期的退出清理。关闭 tmux 会话或终止 `lab_guard` 后，子任务可能继续占卡，也再无人处理碰撞 — 为守护程序的退出信号及异常路径安装进程组清理，复用让出时的终止和回收逻辑。

15. [P1] `src/autotavern_rl/lab_guard.py:678` — 副任务静默忽略显式选卡和轮询参数 — `--side-worker --gpu-ids …` 仍会从全部空闲卡中选择，`--wait-poll-s` 和 `--wait-confirm-polls` 也没有传入。操作员指定了可用卡范围时，任务可能跑到范围外 — 把参数传给副任务的选卡和等待逻辑。若某个参数只支持主训练，就在副任务模式下明确拒绝。

16. [P1] `scripts/pull_vps_data.py:147` — 拉取端把文件清单读取失败当成清单为空 — `_fetch_bytes` 返回 `None` 时，`list_vps_files` 返回 `[]`。请求 `--what ckpt` 可得到下载零个、失败零个；对 metrics，还可能转而用较旧的 legacy 文件覆盖本地副本 — 区分清单读取失败与成功返回空清单。前者计入失败并保留本地文件，只有后者允许走 legacy 路径。

17. [P2] `src/autotavern_rl/lab_guard.py:467` — 主训练的默认等待间隔也从 60 秒变成了 30 秒 — 已有 `--wait-idle` 启动命令不加覆盖参数时，轮询和第二次确认都会提前。diff 中没有显示主训练默认碰撞策略变成主动让出 — 若要求主训练行为完全保留，应让主训练沿用 60 秒默认值，副任务使用 30 秒。

18. [P2] `scripts/dashboard_receiver.py:738` — 接收端的单块限制与协议不一致 — 客户端和协议限制为 8 MiB，服务端实际使用旧的 10 MiB 请求体上限，提交接口也会读取无用正文。单文件 8 GiB 上限没有弥补这项差异 — 为 `/upload_chunk` 单设 8 MiB 上限，要求 `/upload_commit` 正文为空，并在读取前拒绝超限请求。

19. [P2] `scripts/dashboard_receiver.py:57` — 文件名白名单会接受末尾换行 — Python 正则的 `$` 可以匹配最后一个换行之前的位置，配合 `match()` 会让包含尾随换行的名称通过上传校验，产生难以按正常下载路径取回的文件 — 接收端、上传端和拉取端统一用 `fullmatch()` 校验完整名称。

20. [P2] `scripts/dashboard_receiver.py:461` — 仅查询上传状态就会永久增加锁表条目 — 持有上传令牌的客户端持续查询新的合法文件名时，即使从未写入文件，`file_locks` 也会一直增长。分块和整文件大小上限对此无效 — 使用固定数量的分片锁，或在没有持有者及等待者时回收对应条目。

VERDICT: FIX-FIRST

---

## Round 2 — raw output (verdict FIX-FIRST)

#1: NOT FIXED — scripts/dashboard_receiver.py:77 — `_committed_sha` 只核对文件大小，随后直接返回元数据里的摘要。VPS 文件发生等长损坏时，状态查询和幂等提交仍会确认旧摘要，客户端可能据此删除最后一份完好的本地副本。  
#2: FIXED  
#3: NOT FIXED — scripts/dashboard_receiver.py:651 — 两个客户端并发上传同名同摘要的 checkpoint 时，第一份提交成功后，第二份仍可写入 `.part` 并再次提交。若接收进程在第二次提交删除 `meta` 后退出，后续同名不同摘要的上传就能覆盖已经确认过的备份。  
#4: FIXED  
#5: FIXED  
#6: NOT FIXED — src/autotavern_rl/artifact_sync.py:384 — `close()` 可在取消检查通过后、`mark_uploaded` 或 `prune_slim` 执行前返回，旧线程随后仍能标记或删除本地文件。分块上传循环也没有检查取消状态。  
#7: FIXED  
#8: FIXED  
#9: FIXED  
#10: FIXED  
#11: NOT FIXED — src/autotavern_rl/lab_guard.py:550 — 普通轮询在锁外调用 `active()`，它会删除失效认领。若轮询刚判定旧 PID 已退出，另一守护进程就在锁内为同一张卡写入新认领，前者会把新记录删掉。新任务出现在 GPU 上之前，这张卡就可能被重复认领。  
#12: FIXED  
#13: NOT FIXED — src/autotavern_rl/lab_guard.py:764 — 即使 `_stop_side_job` 返回 `False`，调用方仍记录 `yielded`、释放认领并重新排队。硬杀后仍有进程存活时，会误报让出成功。  
#14: NOT FIXED — src/autotavern_rl/lab_guard.py:732 — 子任务启动后，`_state("running", ...)` 仍在进程组清理的 `try` 之外。此时收到 SIGTERM 或 SIGHUP，外层 `finally` 只释放 GPU 认领，已经启动的子任务会继续运行。  
#15: FIXED  
#16: NOT FIXED — scripts/pull_vps_data.py:283 — `--all` 发现运行目录时仍用 `or []` 把清单读取失败当作空清单。仅存在于文件清单中的运行会被漏掉，这次失败也不会计数。  

VERDICT: FIX-FIRST
