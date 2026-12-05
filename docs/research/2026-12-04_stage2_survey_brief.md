# Stage 2 调研说明（给 Antigravity / Gemini，只读调研）

你是本项目的调研员。**只查资料、写报告，不修改、不新建任何文件，不跑训练。** 报告直接作为你的最终回答输出（Markdown，简体中文正文，专有名词、接口名、论文名保留英文原名）。

## 项目背景（先读这几份，别全仓扫描）
- `AGENTS.md`：项目约定与合规边界（第 5 节）。
- `docs/RESEARCH_AND_ROADMAP.md`：论文 `arXiv:2610.33845`（AutoTavern / TavernGym / TavernBench）方法要点、社区复现、已知数据源。
- `docs/EXPERIMENT_LOG.md`：已有训练结果。
- `docs/audits/2026-12-04_codex_stage1_rl_dynamics.md`：Codex 对 Stage 1 的独立诊断（结论：4v4 mixed 打脚本 bots 已逼近名次上限 2.5；TavernBench 失分主要来自 policy 路径；训练只用了约 8000 万决策，论文单阶段约 3.1 亿、共 23 阶段）。

**总目标**：开源一个酒馆战棋（Hearthstone Battlegrounds）AI，强度最终达到真人天梯 13,000～15,000 MMR。
**Stage 2 目标**：建立能离线衡量强弱、且尽量能对应真实 MMR 的"尺子"（三把：① 难度逐级上升、按真实天梯数据校准的固定对手档；② TavernBench；③ 新旧版本模型互打的相对强弱分），配套全方位监控和数据留存，然后让训练突破 Stage 1 的天花板。
**硬件**：实验室 8 × RTX 4090 48GB 服务器，我们保底 2 卡、空闲时最多 4 卡。模型约 18M 参数，当前吞吐约 5,100 决策/秒（2 卡，同步 PPO，rollout 与更新串行）。
**合规红线**：只做离线模拟器训练与只读分析；不做客户端自动化、内存读写、加速外挂；不抓取 `robots.txt` 写了 `ai-train=no` 的站（如 nomi.gg）；Firestone 数据仅限个人非商业研究、原始数据不进 Git。

## 要你回答的四组问题

### A. 线上真实数据来源（重点，用于校准"对手档"和把离线成绩映射到 MMR）
1. Firestone（zerotoheroes）公开统计接口：具体有哪些 endpoint，各字段含义（尤其按 MMR 分档、按回合的 `warbandStats` / 战力 / 酒馆等级 / 血量等），更新频率、对应版本号（我们模拟器是 37.0.2），访问方式和使用条款。
2. 其他能拿到"真人对局分布"的来源：HSReplay.net Battlegrounds、暴雪官方排行榜（是否有 API、能否得到 MMR 分布）、BattleBytes、firestoneapp 社区、Reddit / NGA / 旅法师营地 / 网易盒子等的公开统计或回放数据集、Hugging Face / Kaggle 上的数据集。每个写清：网址、有哪些字段、数据量、时效、获取方式、条款与 robots 限制、对我们能怎么用。
3. 用这些数据**校准对手强度**和**估算 MMR** 的已有做法（论文 Appendix C、社区复现如 `oversized93/bg-tavern-agent` 的 `bgagent/library.py`、其他人）。

### B. 方法全景（强化学习与非强化学习都要）
针对酒馆战棋，以及相近游戏（自走棋类：TFT、Dota Underlords、Auto Chess；卡牌类：Hearthstone 构筑、Legends of Runeterra、MTG、Gwent；多人非完全信息博弈：扑克、麻将 Suphx、斗地主 DouZero、Dota/StarCraft League），调研主流做法并评估对我们的可借鉴度：
- 强化学习：PPO 自博弈 / 联赛训练（AlphaStar League、PFSP）、种群训练、课程学习、DouZero 式 Deep Monte-Carlo、Suphx 式 oracle guiding、IMPALA / APPO / Sample Factory 等异步架构。
- 搜索：MCTS / ISMCTS / 战斗模拟 lookahead（论文 TavernBench 89% 那项用了 256 次战斗 rollout）。
- 模仿学习 / 离线 RL：用真人回放做行为克隆，数据从哪来。
- 大模型路线：用 LLM（如 Qwen、Llama 等）微调或 RL 后训练来玩卡牌 / 自走棋的工作；LLM 做策略顾问 + 小模型执行的混合；"LLM 研究智能体自己造训练系统"（即我们复现的这篇论文的思路）。用户印象中有阿里大模型相关的成果，请专门查证是否存在、具体是什么（查不到就明说）。
- 每条写：代表作（论文 / 仓库 / 日期）、核心机制、算力量级、实测效果、在 2～4 张 4090 + 18M 模型条件下是否可行、可借鉴的具体点。

### C. 评估方法
8 人自由混战（FFA）游戏里，别人怎么离线衡量 agent 强弱：Elo / TrueSkill / OpenSkill 多人版本、固定对手梯队、置信区间与所需局数、怎么避免"只会打某种对手"的过拟合假象。

### D. 训练效率
在不降低训练质量的前提下提高吞吐和样本效率的成熟做法（异步 actor-learner、混合精度 bf16、rollout 与更新流水线重叠、多卡弹性用法如"保底卡训练 + 空闲卡跑评估/副实验"），各自对 on-policy PPO 质量的已知风险。

## 输出要求
1. 开头一段：最重要的 5～8 条发现（每条一句，带来源）。
2. 然后按 A～D 分节，表格优先。
3. **每条事实附来源链接和发布/更新日期**；查不到或只是推测的明确标「未核实」。不要用旧记忆冒充现状。
4. 最后一节「对本项目的建议」：按优先级列出你认为 Stage 2 最值得采用的 3～5 个做法，各写理由、代价、风险。
5. 报告控制在约 6,000～10,000 字。
