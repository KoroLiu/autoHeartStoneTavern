# 交接文档（任何 Agent 接手开发前先读）

> 每完成一个里程碑更新本文件。最后更新：2026-12-09（**Phase 2 双臂 100 轮门控（`from1000` vs `from1300`）已收官并拦下无效 9 小时训练！** `Arm A (from1000)` 刷出全场最佳 `T4 greedy = 6.39` 与 `R2 Policy-Map = 37.5%`，`Arm B (from1300)` 刷出 `T3 greedy = 2.79` 新高且 `0` 慢轮，但两臂第 12 回合酒馆等级均反降（`1.75→1.37`、`1.61→1.42`）——彻底实证 `T4/T5` 后期仅 `1,806/2,708` 打不过 1 本时空扭曲 `3,139`（活过 T12 反杀吃鸡 `73%`），且 `t_batch_pack_obs`（28.2s vs `1d` 0.015s）100% 实锤单卡拖尾真凶。经跨模型双盲复盘（`docs/audits/2026-12-09_cross_model_p2_breakout.md`）现已交付 **Phase 2B 破局底座**：① `rust_library` 新增多节点真人坡度倍率曲线（`multiplier_knots`，T15 最高 `11.5×` 约 `7,855`）+ 未缩放策略快照库混编（`source: snapshot`）；② `FixedStepRolloutCollector` 双缓冲预分配彻底消灭 28s 打包拖尾；③ 离线快照采集脚本 `scripts/collect_policy_library.py` 与高本参战诊断脚本 `scripts/eval_gate_breakout.py`。下一步：**从 `M3a s200` 跑 35 分钟 Gate 1 → 通过后跑 Gate 2（加原生 T4/T5）→ 达标再放行 9 小时主训**）。
> **新对话冷启动必读顺序**：① 本文件 `docs/HANDOFF.md` → ② `AGENTS.md` → ③ `docs/MODEL_AND_TRAINING_GUIDE.md`（人话全景、全模型列表、演进链与防坑 Playbook） → ④ `docs/PIPELINE_MAP.md`（全链路模块总图与故障排错地图）。

---

## 1. 现在做到哪了

**总目标**：开源一个酒馆战棋 AI，在当前线上版本（37.2+）上靠扎实底座与足够训练规模，最终达到真人高分段（13,000～15,000 MMR）水平，并提供合规只读实战建议。

| 阶段 | 内容 | 状态 |
|---|---|---|
| Stage 1 | 18M 模型在 4v4 mixed bots 里热身（`paper18m_stage1` / `L-600`，8,040 万决策） | 已完成（`docs/EXPERIMENT_LOG.md` §1～§2） |
| Stage 2A | 地基：三把尺子（R1/R2/R3）、全量监控、VPS 回传、4 卡调度、基线复评、耗时剖析 | 已完成（PR #10～#17，`docs/EXPERIMENT_LOG.md` §5） |
| Stage 2B | `fp32_eager` 锁定 + PFSP `2/4/2/0` + KL Anchor 主线 800 轮（5,240 万决策）+ 6 组 small 消融 + 2 组 18M 因果对照 | 已完成并双盲复盘（`docs/EXPERIMENT_LOG.md` §6～§7、§8.3，`docs/audits/2026-12-07_cross_model_stage2b_controls.md`） |
| **Stage 2C** | 校准训练库（`R2C`：`stats` 往返 + 策略轨迹补强）+ `2/2/1/3` 自适应难度控制器 + 800 轮（5,240 万决策） | **已完成并冻结为 37.0.2 官方基线**（`stage2c_run1_paper18m slim_step_00000800.pt`：R1 T3 `2.35/2.23`、T4 `5.25/5.09`、R2 Decision `37.46%`、R3 `+16.01`） |
| Stage 2D | 机制 A（禁立即撤销 Move，128 对离线诊断证伪跳过）；机制 B（`75% T3.25 + 25% T3.75` vs `100% T3.25` 双臂 100 轮，三方同种子外考 + 双盲复盘确认无显著增益，仅轻度压低酒馆等级） | **已完成并正式收官 37.0.2**（`results/stage2d_mB/stage2d_mB_summary.json`、`docs/audits/2026-12-07_cross_model_stage2d_mB.md`、`docs/EXPERIMENT_LOG.md` §8.4～§8.5） |
| **Stage 3（当前焦点）** | **全面转向 Patch 37.2（Season 15）与五块底层底座重建**：① 接入社区 MIT 开源 `PrentendYan/taverngym-37.2`（含 Rust 原生对手库 `LibrarySpec`）；② 打开真实卡牌规则文本向量 `card_text_emb.npy`（彻底告别全 0 文盲）；③ 论文级固定步长大并发（`256 局/卡 × 256 步`）+ 大 `micro_batch=2048` + `TF32/BF16` 压测，把 4 × 48GB 4090 吞吐放大 3～3.85 倍；④ 引入原论文 `TA-3` 思路的 `first-place goal` 冲冠奖励动力学；⑤ 构建合规高质量 37.2 对手库与分段陡峭高本课程 | **S3-M0～S3-M3b（1,300 轮 / 3.41 亿决策）第 1 阶段主线已收官**（`T0=1.16`、`T1=1.08`、`T2=1.37`、`T3=2.91`、`T4=6.53`，零报错）；已彻底查清「一本战神」成因并完成跨模型双盲复盘，落盘 **Stage 3 Phase 2（分段陡峭曲线 + 空商店 `Freeze` 封堵 + `batch_pack` 子计时）**；**当前推进：S3-Phase2 100 轮门控 → 9 小时 1,250 轮冲高本主训** |

---

## 2. 文档地图

| 文件 | 内容 |
|---|---|
| **`docs/MODEL_AND_TRAINING_GUIDE.md`** | **人话全景训练手册、全历史模型档案表（Model Registry）、大小步骤决策链、原论文/社区本地化对照、参数指标词典与防坑 Playbook（Koro 随时查阅）** |
| **`docs/PIPELINE_MAP.md`** | **全局全链路工作流程图、26 个核心模块与 15 个脚本分工总表、「出问题去哪查」排错表与一键命令速查** |
| `docs/STAGE3_BLUEPRINT_37_2.md` | Stage 3（37.2）五大底座升级调研蓝图（原始设计文档） |
| `AGENTS.md` | 项目约定、不变量（§3）、跨模型审阅规则（§4，核心大改默认单轮、小改免审）、合规边界（§5） |
| `docs/EXPERIMENT_LOG.md` | 37.0.2 全流程已核实的训练与评估账本（§1～§8.5） |
| `docs/RESEARCH_AND_ROADMAP.md` | 原论文与社区早期调研笔记 |
| `docs/audits/` | 历次 Codex 红队代码审阅与双盲 `cross-model-review` 综合报告 |
| `docs/backlog.md` | 审阅里的 P2 与非阻塞项 |
| `results/<run>/` | 进 Git 的脱敏小汇总（metrics、eval 汇总） |

---

## 3. 分工与协作方式（2026-12-07 Koro 最新定调）

- **沟通风格**：对 Koro **默认全用大白话中文汇报**，尽量不堆砌未解释的英文缩写和统计黑话；如必须提代号或专业指标，随手在括号里用一句人话说明含义。
- **主力开发、数据分析与设计**：由 **Antigravity** 在本地独立工作树（`<worktree-root>/<repo>-<feature>`，分支 `agy/<feature>`）完成；全仓测试 + 隐私扫描通过后推分支开 PR，**等 Koro 说「合」再用 `gh pr merge` 合并并清理工作树**。
- **`node01` 显卡执行与运维**：**炉石项目已彻底与视频项目拆开，不再使用 `lab_queue` / 方案 A**。涉及 `node01` 跑卡的任务，我们给出清晰、完整、带明确验收口径的 bash 命令，由 Koro 交给实验室侧的 **Codex 运维搭档**去执行、盯卡、排错并回传结果到 VPS（提醒 Koro 下达指令时顺带写明「已授权使用 `env_node01.sh` 里的 VPS 看板端，保留 `--push-run` 与状态上报」即可实时在 VPS 看板看到进度）。
- **跨模型审阅纪律**（`AGENTS.md` §4 & `cross-model-review` skill）：
  - 代码红队审阅边界与单轮默认规则见 `AGENTS.md` §4（仅训练核心大改默认跑 1 轮，小改/工具/测试/看板/文档免审）。
  - 重大科研诊断、实验归因与下一阶段方案设计：严格执行 `cross-model-review` 四步法（先盲审落盘 → 去引导外审 → 源码/数据核验 → 三栏综合汇报）。

---

## 4. 环境与关键路径

### 本机（Windows）
- 独立双 conda 环境：`autoHeartStoneTavern`（冻结的 37.0.2 环境）与 **`autoHeartStoneTavern372`**（Stage 3 新 37.2 引擎环境，`N_CARDS=4288`、`source_hash=2151d60ffc08a9a6`）。
- 全仓测试：`PYTHONPATH=<repo>/src`，`AUTOTAVERN_BENCH_ROOT=<AutoTavern 仓库>/tavernbench`，`pytest -v`（当前 37.2 环境 **432 passed, 0 failed**，37.0.2 环境向后兼容全绿）。
- 37.2 一键体检：`python scripts/verify_engine_37_2.py`（核验 `preset="37.2"`、时空扭曲、`Resilient`/`Mission`、`observe_into` 逐位一致、Rust 原生 `LibrarySpec` 零报错且多线程一致）。
- 37.2 卡牌规则文本向量构建：`python scripts/build_card_text_emb.py --out <data-root>/stage3/card_text_emb_37_2.npy`（默认 `BAAI/bge-small-en-v1.5`，实测 `4288 × 384`，`4287/4287` 100% 覆盖，`sha256=74890263e820c79a0f59b8ce1c77fc34fdc30670c4df1ca6466b4de97156646d`，`sim_catalog_sha256=310a877b292a8442a21404c004e9eda2431e61274b99a732934caf34e71eb183`；下载遇 `hf-xet` 代理报错时加 `HF_HUB_DISABLE_XET=1`）。
- 本机大数据归档根目录（不进 Git）：由环境变量 `AUTOTAVERN_LOCAL_DATA_ROOT` 指定。

### node01（8 × RTX 4090 48 GB）
- 仓库与数据在 `$HOME/autoHeartStoneTavern/`（通过 `$AUTOTAVERN_ROOT/env_node01.sh` 加载）；直连 GitHub 易超时，拉代码走 `https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern`。
- 独立 37.2 环境：`$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern372`（已独立装好 `taverngym-37.2`、`torch 2.9.1+cu128`、`sentence-transformers 6.3.0`、`openskill 6.2.0`，`pip check` 全绿；旧 37.0.2 环境保留冻结）。
- 37.2 真实卡牌规则文本向量：`$AUTOTAVERN_ROOT/data/card_text_emb_37_2.npy`（含同名 `.manifest.json`，`4288 × 384`，`4,287/4,287` 100% 覆盖，已与引擎目录哈希和 SHA-256 严格验过）。
- 用卡纪律与空间：单用户最多同时占 4 张；严格遵守 `--wait-idle` 等空闲卡与副任务自动礼让；清理废弃归档后 `/home` 实测可用 **`679 GiB`**（空间充裕），`runs/` 上限 15 GB，大权重靠 VPS 与 GitHub Releases 留存。
- **37.2 正式对手库与考场库**：`$AUTOTAVERN_ROOT/data/stage3_lib_37_2/`（`s3_train_37_2.jsonl.gz` 1,600 种子 144,662 条、`s3_exam_37_2.jsonl.gz` 400 种子 36,011 条、`curves_37_2_bot_relative.json`，`T1～T5` Rust 零报错验绿）。
- **37.2 第 1 阶段冠军起跑权重（S3-M3b step 1300）**：`$AUTOTAVERN_ROOT/runs/s3_m3b_main_paper18m/checkpoints/slim_step_00001300.pt`（3.41 亿决策，`T0=1.18/1.16`、`T1=1.08/1.08`、`T2=1.37/1.43`、`T3=3.21/2.91`、`T4=6.63/6.53`、`T5=7.84/7.86`、`R2=25.1%`；Phase 2 直接 `--init-from` 本权重）。
- **37.2 热身起跑权重（S3-M3a 存档）**：`$AUTOTAVERN_ROOT/runs/s3_m3a_warmup_paper18m/checkpoints/slim_step_00000200.pt`（5,243 万决策，`T0=1.54/1.45`、`T2=2.59/2.41`、`T3=5.01/4.62`、`T4=7.55/7.60`、`R2=33.3%`）。
- 37.0.2 冻结基线权重：`runs/stage2c_run1_paper18m/checkpoints/slim_step_00000800.pt`（VPS 已备份；旧 37.0.2 conda 环境已从 `node01` 退役删除）。

### VPS（只读监控与数据中转）
- 通过 `ssh autotavern-vps`（2222 端口）或 `python scripts/pull_vps_data.py`（读取 gitignored `.env.vps.local`）增量拉取遥测与评测明细。

---

## 5. 关键历史事实与防踩坑清单

1. **37.0.2 冻结基线是 `2C-800`**：不要在已过时的 37.0.2 上继续做小步数局部微调。
2. **绝不再出现 `text_emb = 0`**：Stage 3 启用真实卡牌规则文本向量 `card_text_emb.npy`，并在训练启动时硬校验非零覆盖率 `>= 90%`，缺失直接报错退出。
3. **Stage 3 吞吐与精度已实机锁档（`docs/EXPERIMENT_LOG.md` §9）**：4 × RTX 4090 实测确认 **`256 局/卡 × 256 步 + 微批 2048`** 是吞吐甜点（512 局反而略慢且显存翻倍，直接淘汰）。按 Koro 拍板，Stage 3 正式训练**默认锁定 `TF32 · 256 局 / 微批 2048`**（`11,156.1 决策/秒`，`3.00×`，每小时 `4,016 万决策`，7.7 小时训完 3.1 亿决策，单卡峰值显存 `23.64 GiB`，首小批最大比率误差 `1.43e-6 < 1e-4` 零训歪风险）；`BF16 · 256 局 / 微批 2048`（`14,317.9 决策/秒`，`3.85×`，每小时 `5,154 万决策`，`13.95 GiB/卡`，比率误差 `1.89e-3`，KL 低精度门禁已过）保留作可选高速档。
4. **合规数据源边界（`AGENTS.md` §5）**：本机与 VPS 私有目录已有 Firestone 统计快照与 1,000 局回放（其中 **202 局已是 37.2**），仅限个人非商业研究、**严禁进 Git**；严禁抓取 `ai-train=no` 站点（如 `nomi.gg`）；严禁任何客户端自动化或内存读写。
5. **Side-Worker 命令禁区**：`run_side_worker.sh` 经 `shlex.split` + `Popen(shell=False)` 执行，严禁在 `"<命令>"` 里直接写 `&&`、`||`、`;`、`|`、`>`，多步命令必须先写成独立脚本。
6. **37.2 引擎两大防踩坑细节**：① `RulesConfig::default()` 仍为旧规则，跑 37.2 必须显式传 `config={"preset": "37.2", ...}`（可用 `build_env_config(preset="37.2")`）；② `taverngym.game_version()` 仍返回 `"36.6.3.253932"`，识别 37.2 引擎统一用 `env_runner.taverngym_capabilities()`（探针 + `source_hash`）。
7. **S3-M2 37.2 对手库与考场关键实证结论（`docs/audits/2026-12-08_cross_model_s3_m2_design.md`）**：
   - `taverngym-37.2` 新卡编码为 `PREVIEW_001..PREVIEW_304`（无 `BG37_*`），202 局本地 37.2 Firestone 实战回放随从直接命中率仅 `69.4%`（整盘无损仅 `40/202`），且 `curves_37.2.json` 各分段曲线非单调并高于引擎机器人 5～15 倍。因此 **严禁**把 Firestone 回放强行转成模拟库或用 `curves_37.2.json` 直接做 T1～T4 标尺；S3-M2 统一用引擎原生 `preset="37.2"` 轨迹建库，并锚定严格单调的 5 档阶梯（`T1..T5 = 1.0, 1.5, 2.25, 3.375, 5.0625`，`T5` 仅作考场天花板，训练档位上限硬锁 `<= 3.5`），Firestone 37.2 统计仅作外部只读诊断参照。
   - Rust `LibrarySpec` 的回合随机种子只依赖 `(game_idx * 1_000_003 + episode_index) mod 2^64`，不依赖 `Game.seed`：`eval_r1` 已在 `_seeded_env` 中用反算 `Episode.index` 锁死分片逐位一致，`FixedStepRolloutCollector._reset_game` 也已推进 `Episode.index` 防止同一环境槽位重采样旧对手。
8. **Stage 3 外考提速永久规范（Plan B v2，2026-12-09 统一口径）**：
   - **禁止再用单卡 `chunk=64` 串行全量考全部过程点**（8 点单卡耗 3.5 小时太慢）。
   - **过程曲线点（过程快考）**：一律用 **4 卡分片并行**（`--shard-total 4 --shard-index 0..3`）+ **精简 R1 档位 + 默认开启 R2**（`--r1-tiers T0,T2,T3,T4 --r1-games 256 --r1-chunk 128 --decoding sample --r2 network`）。实测 `r2_network`（288 题）单点仅耗时 **`~16.3 秒`**（4 卡 6 点总墙钟仅增加约 32 秒，总耗时仍稳在 **20 分钟**左右），既保速度又保证看板上的 **R1（T0/T2/T3/T4 sample）与 R2（288 题）两条成长曲线都完整连续无残缺**；
   - **终局/冠军候选存档（终局全量）**：单独跑全量 `T0,T1,T2,T3,T4,T5` + `--decoding sample,greedy --r1-games 256 --r1-chunk 128 --r2 network`（待 37.2 参照池冻结后追加 `--r3-pool`）留作正式成绩单；其独有的 `T1/T5` 与 `greedy` 对比在看板「终局全量成绩卡」中独立展示，不再以孤点混入过程折线图；
   - **已有存档增量补考**：需要给早期漏跑 R2 的过程快考目录补跑 R2（或把某个过程点升级为全量）时，在同目录加传 `--allow-add-subtasks`（严格校验 checkpoint/模拟器/seedset/已有库哈希不变，自动跳过已完成的 R1 仅补跑新增子项并同步 VPS）。
   - **副任务命名与说明**：起 `run_side_worker.sh` 时优先用清晰名前缀（如 `s3_m3b_curve_0..3`、`s3_m3b_final`、`s3_m3b_r2_backfill`），`lab_guard.py` 与 VPS 看板会自动识别并展示「过程快考 / 终局全量 / R2 补考」中文角色徽章与白话说明。

---

## 6. 新对话第一步（Phase 2C 路线 A：350 轮双臂对照 → 胜者无缝续跑至 800 轮）

- **已完成（无需返工）**：
  - ✅ **S3-M0～S3-M3b（1,300 轮）+ Phase 2 Gate + Phase 2B 1,400 轮正式主训 `s3_phase2b_main_paper18m`**（PR #41～#55，详见 `docs/EXPERIMENT_LOG.md` §9.1～§9.9 与 `docs/audits/2026-12-10_cross_model_p2b_main.md`）：
    - **二代战神 `Main_s1400`（`$AUTOTAVERN_ROOT/runs/s3_phase2b_main_paper18m/checkpoints/slim_step_00001400.pt`）** 在 `steep_curve_A`（`3.88` 名、吃鸡 `20.3%` vs `Arm B` `3.5%`，`-0.508*`）、`Arm B` 主场 `snapshot_dev`（`2.83` 名、吃鸡 `52.7%` vs `3.51`，`-0.684*`）与 `R2 Policy-Map`（`33.8%` vs `17.5%`）三线全面击败一代战神，成为新起跑基线。
    - 跨模型双盲复盘定位出冻结 `T4=6.69 / T5=7.93` 的核心短板为 **T8→T9 早中期生存断层**（T4 第 8→9 回合 `219→85`，但活过 T12 吃鸡率高达 `79.6%`），同时 `iter 930` 的 `KL=0.0245` 跌坑需靠收紧 KL 熔断（`0.015 × 2.0 = 0.030`）防范。
- **当前推进 / 下一步（路线 A，约 8.5 小时满载）**：
  1. **采集二代混合策略快照库（`node01` 单卡约 2 分钟）**：`scripts/collect_policy_library.py` 同时传入 `ArmB_s100` 与 `Main_s1400`，生成 `gen2_mix_snap_train.jsonl.gz`（200 局）+ `gen2_mix_snap_dev.jsonl.gz`（64 局）。
  2. **350 轮严格配对双臂对照（均从 `Main_s1400` 起跑，同种子 642、同 `lr=6e-5`、同 KL 熔断 `0.030`，共约 4.4 小时）**：
     - **A 组（原配方对照）**：`configs/ppo_stage3_phase2c_ab350_ctrl.yaml` + `armB_snap_train.jsonl.gz`；
     - **B 组（T6–T9 过渡曲线 + 二代混合快照）**：`configs/ppo_stage3_phase2c_ab350_tempo.yaml`（从 Curve A 拨出 15% 设 `T1-4 1.0× → T6 1.75× → T8 2.50× → T10 5.25× → T15 11.5×`）+ `gen2_mix_snap_train.jsonl.gz`。
  3. **双臂配对验收（约 25 分钟，全自动推 VPS）**：冻结 `T3/T4/T5 + R2` + `eval_gate_breakout.py`（自动传 VPS `diagnose/`）同种子对比 `Main_s1400`、`Ctrl_s350`、`Tempo_s350`。
  4. **胜者无缝 `--resume` 续跑至 800 轮（+450 轮 / 约 2.8 小时）**：用对应的 `configs/ppo_stage3_phase2c_ext800_{ctrl,tempo}.yaml`（第 500 轮起余弦退火到 `2.5e-5`）补满整晚产出并做终局全量验收。
