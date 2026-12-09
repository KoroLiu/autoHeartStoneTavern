"""Zero-dependency single-file HTML training dashboard, run lifecycle status, and HTTP push hook."""

from __future__ import annotations

import argparse
import base64
import gzip
import html
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from autotavern_rl.watchdog import (
    RUN_STATUSES,
    build_dashboard_url,
    send_wechat_notification,
)

_BEIJING_TZ = timezone(timedelta(hours=8))

_GPU_COLORS: tuple[str, ...] = (
    "#38bdf8",
    "#4ade80",
    "#facc15",
    "#f472b6",
    "#a78bfa",
    "#fb923c",
    "#22d3ee",
    "#f87171",
)
_STATUS_GPU_RE = re.compile(r"GPU\s*\[([0-9,\s]+)\]", re.IGNORECASE)
_EVAL_STEP_RE = re.compile(r"step[_-]?(\d+)", re.IGNORECASE)
_MAX_EVAL_JSON_BYTES = 2 * 1024 * 1024
_L600_REF_T3 = 3.682
_L600_REF_T4 = 6.395
_L600_REF_R3 = 2.68

_EVAL_PROGRESS_CSS = """
  .eval-section { margin-bottom:16px; background:#121824; border:1px solid #243044; border-radius:12px; padding:14px; }
  .eval-sec-hd { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; }
  .eval-sec-title { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  .eval-sec-title h2 { font-size:15px; margin:0; color:#f8fafc; }
  .eval-badge { display:inline-block; padding:2px 9px; border-radius:999px; font-size:11px; font-weight:700; background:#143828; color:#4ade80; }
  .eval-open-link { font-size:12px; font-weight:600; padding:4px 10px; border-radius:7px; background:#1b283d; border:1px solid #2e4363; color:#7dd3fc; text-decoration:none; }
  .eval-open-link:hover { border-color:#38bdf8; color:#e0f2fe; }
  .eval-kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:10px; margin-bottom:12px; }
  .eval-kpi { background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:10px 12px; }
  .eval-kpi .lbl { font-size:11px; color:#94a3b8; font-weight:600; letter-spacing:0.2px; }
  .eval-kpi .val { font-size:19px; font-weight:700; margin-top:3px; color:#f8fafc; }
  .eval-kpi .sub { font-size:11px; color:#94a3b8; margin-top:2px; }
  .eval-kpi .val.pos { color:#4ade80; }
  .eval-kpi .val.neg { color:#f87171; }
  .eval-charts-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:12px; margin-bottom:12px; }
  .eval-section .card { background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:12px; }
  .eval-section .card-hd { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px; }
  .eval-section .card h3 { font-size:13px; margin:0; color:#cbd5e1; }
  .eval-section .legend { display:flex; flex-wrap:wrap; gap:10px; font-size:11px; color:#cbd5e1; }
  .eval-section .leg i { display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:4px; vertical-align:middle; }
  .eval-section svg.chart { width:100%; height:auto; display:block; }
  .eval-section .empty { padding:24px 12px; text-align:center; color:#64748b; font-size:13px; }
  .eval-table-wrap { overflow-x:auto; background:#161d2b; border:1px solid #242c3c; border-radius:10px; }
  .eval-table { width:100%; border-collapse:collapse; font-size:12px; color:#cbd5e1; white-space:nowrap; }
  .eval-table th, .eval-table td { padding:7px 10px; text-align:right; border-bottom:1px solid #222a3a; }
  .eval-table th:first-child, .eval-table td:first-child { text-align:left; font-weight:600; color:#f8fafc; }
  .eval-table th:last-child, .eval-table td:last-child { text-align:center; }
  .eval-table thead th { background:#121824; color:#94a3b8; font-size:11px; text-transform:uppercase; font-weight:700; }
  .eval-table tbody tr:last-child td { border-bottom:none; }
  .eval-table tbody tr.is-latest { background:#1a2538; }
  .eval-table tbody tr:hover { background:#1c2638; }
  .eval-pos { color:#4ade80; font-weight:600; }
  .eval-neg { color:#f87171; font-weight:600; }
  .eval-st { display:inline-block; padding:1px 7px; border-radius:999px; font-size:10px; font-weight:700; }
  .eval-st-complete { background:#14532d; color:#bbf7d0; }
  .eval-st-running { background:#1e3a5f; color:#7dd3fc; }
  .eval-st-partial { background:#422006; color:#fcd34d; }
  .eval-table th.col-scope, .eval-table td.col-scope { text-align:center; }
  .eval-scope { display:inline-block; padding:2px 8px; border-radius:999px; font-size:10.5px; font-weight:700; letter-spacing:0.1px; }
  .eval-scope-quick { background:#102a43; color:#7dd3fc; border:1px solid #1e4d72; }
  .eval-scope-full { background:#1c2d1f; color:#86efac; border:1px solid #2d6a4f; }
  .eval-scope-custom { background:#1f2937; color:#cbd5e1; border:1px solid #374151; }
  .eval-omit { display:inline-block; padding:1px 6px; border-radius:4px; font-size:10.5px; color:#64748b; background:#111827; border:1px dashed #263244; cursor:help; }
  .eval-omit-sub { font-size:10.5px; color:#64748b; margin-left:3px; cursor:help; }
  .eval-pend { display:inline-block; padding:1px 6px; border-radius:4px; font-size:10.5px; color:#7dd3fc; background:#102236; border:1px dashed #1e4d72; }
  .eval-pend-sub { font-size:10.5px; color:#7dd3fc; margin-left:3px; }
  .eval-final-card { background:linear-gradient(135deg,#132236 0%,#151d2d 100%); border:1px solid #2b4466; border-radius:11px; padding:12px 14px; margin-bottom:12px; }
  .eval-final-hd { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px; }
  .eval-final-title { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  .eval-final-title h3 { font-size:13.5px; margin:0; color:#f8fafc; }
  .eval-final-sub { font-size:11.5px; color:#93c5fd; }
  .eval-final-tiers { display:grid; grid-template-columns:repeat(auto-fit,minmax(148px,1fr)); gap:8px; }
  .eval-tier-box { background:#101725; border:1px solid #223047; border-radius:9px; padding:9px 10px; }
  .eval-tier-box.is-key { border-color:#355680; background:#121e31; }
  .eval-tier-top { display:flex; justify-content:space-between; align-items:baseline; gap:4px; margin-bottom:4px; }
  .eval-tier-code { font-size:12px; font-weight:700; color:#f8fafc; }
  .eval-tier-cn { font-size:10.5px; color:#7dd3fc; }
  .eval-tier-main { font-size:18px; font-weight:700; color:#f8fafc; line-height:1.15; }
  .eval-tier-main small { font-size:10.5px; font-weight:500; color:#94a3b8; margin-left:4px; }
  .eval-tier-alt { font-size:11px; color:#94a3b8; margin-top:3px; }
  .eval-tier-delta { font-size:10.5px; font-weight:600; margin-left:4px; }
  .eval-tier-delta.pos { color:#4ade80; }
  .eval-tier-delta.neg { color:#f87171; }
  .eval-tier-rates { font-size:10.5px; color:#cbd5e1; margin-top:3px; }
  .eval-tier-bar { height:4px; border-radius:999px; background:#1e293b; overflow:hidden; margin-top:6px; }
  .eval-tier-bar i { display:block; height:100%; border-radius:999px; }
  .eval-final-r2 { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; margin-top:10px; padding:8px 10px; border-radius:8px; background:#0f1726; border:1px solid #21324b; font-size:12px; color:#cbd5e1; }
  .eval-final-r2-metrics { display:flex; flex-wrap:wrap; align-items:center; gap:12px; }
  .eval-final-r2-metrics b { color:#f8fafc; }
  .eval-final-r2-note { font-size:11px; color:#7dd3fc; }
  .cn-sec-sub { font-size:12px; color:#7dd3fc; font-weight:500; }
  .cn-lbl { display:inline-block; margin-left:4px; color:#7dd3fc; font-weight:500; text-transform:none; font-size:11px; }
  .th-cn { display:block; font-size:10px; font-weight:500; color:#7dd3fc; text-transform:none; margin-top:2px; letter-spacing:0; }
  .chart-hint { font-size:11.5px; line-height:1.45; color:#93c5fd; background:#101828; border-left:2px solid #38bdf8; border-radius:4px; padding:5px 8px; margin:2px 0 8px 0; }
  body.hints-hidden .chart-hint { display:none; }
"""

_GLOSSARY_CSS = """
  .wrap { transition: margin-right 0.2s ease; }
  .card-title-row { display:inline-flex; align-items:center; gap:2px; }
  .help-dot { display:inline-flex; align-items:center; justify-content:center; width:16px; height:16px; margin-left:5px; border-radius:50%; border:1px solid #355078; background:#162338; color:#7dd3fc; font-size:10px; font-weight:700; line-height:1; cursor:pointer; vertical-align:middle; padding:0; text-transform:none; }
  .help-dot:hover, .help-dot:focus { background:#1e3a5f; border-color:#38bdf8; color:#f0f9ff; outline:none; }
  .glossary-fab { position:fixed; right:18px; bottom:18px; z-index:960; display:inline-flex; align-items:center; gap:6px; padding:9px 14px; border-radius:999px; border:1px solid #38bdf8; background:#132a42; color:#e0f2fe; font-size:13px; font-weight:700; cursor:pointer; box-shadow:0 8px 24px rgba(0,0,0,0.45); transition:transform 0.15s ease, background 0.15s ease; }
  .glossary-fab:hover { background:#1b3b5c; transform:translateY(-1px); }
  .glossary-backdrop { display:none; position:fixed; inset:0; background:rgba(7,11,18,0.52); z-index:970; }
  body.glossary-open .glossary-backdrop { display:block; }
  .glossary-drawer { position:fixed; top:0; right:0; bottom:0; width:380px; max-width:92vw; background:#111826; border-left:1px solid #2b3a54; z-index:980; display:flex; flex-direction:column; transform:translateX(100%); transition:transform 0.2s ease; box-shadow:-10px 0 32px rgba(0,0,0,0.5); }
  body.glossary-open .glossary-drawer { transform:translateX(0); }
  @media (min-width: 1420px) {
    body.glossary-open .glossary-backdrop { display:none; }
    body.glossary-open .wrap { margin-right:396px; }
  }
  .gl-hd { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:12px 14px; border-bottom:1px solid #243044; background:#151f30; }
  .gl-hd h2 { font-size:15px; margin:0; color:#f8fafc; }
  .gl-close { border:1px solid #334155; background:#1e293b; color:#cbd5e1; border-radius:7px; padding:3px 9px; font-size:12px; cursor:pointer; }
  .gl-close:hover { border-color:#38bdf8; color:#f8fafc; }
  .gl-tools { padding:10px 14px; border-bottom:1px solid #202a3c; display:flex; flex-direction:column; gap:8px; background:#121a28; }
  .gl-search { width:100%; box-sizing:border-box; padding:7px 10px; border-radius:7px; border:1px solid #2c3b55; background:#0d131f; color:#e5e7eb; font-size:12px; }
  .gl-search:focus { outline:none; border-color:#38bdf8; }
  .gl-toggle { display:flex; align-items:center; gap:6px; font-size:11.5px; color:#cbd5e1; cursor:pointer; user-select:none; }
  .gl-body { flex:1; overflow-y:auto; padding:12px 14px 28px 14px; }
  .gl-cheat { background:#112438; border:1px solid #234b72; border-radius:9px; padding:10px 11px; margin-bottom:12px; }
  .gl-cheat h3 { font-size:12.5px; margin:0 0 6px 0; color:#7dd3fc; }
  .gl-cheat ol { margin:0; padding-left:17px; font-size:11.5px; line-height:1.55; color:#dbeafe; }
  .gl-cheat li { margin-bottom:3px; }
  .gl-group-hd { font-size:11.5px; font-weight:700; color:#94a3b8; margin:12px 0 6px 0; padding-bottom:4px; border-bottom:1px solid #202a3c; letter-spacing:0.3px; }
  .gl-item { background:#161e2e; border:1px solid #243044; border-radius:8px; padding:8px 10px; margin-bottom:7px; transition:border-color 0.2s ease, background 0.2s ease; }
  .gl-item.gl-hi { border-color:#38bdf8; background:#16283f; }
  .gl-item-top { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:6px; margin-bottom:4px; }
  .gl-term { font-size:12.5px; font-weight:700; color:#f8fafc; }
  .gl-term .gl-cn { color:#7dd3fc; font-weight:600; margin-left:4px; }
  .gl-dir { display:inline-block; padding:1px 6px; border-radius:999px; font-size:10px; font-weight:700; }
  .gl-dir-low { background:#143828; color:#4ade80; }
  .gl-dir-high { background:#132a3e; color:#7dd3fc; }
  .gl-dir-mid { background:#3b2a10; color:#fbbf24; }
  .gl-dir-info { background:#242c3c; color:#cbd5e1; }
  .gl-desc { font-size:11.5px; line-height:1.52; color:#cbd5e1; margin:0; }
  .gl-pop { display:none; position:fixed; z-index:995; width:310px; max-width:90vw; background:#111a2a; border:1px solid #38bdf8; border-radius:10px; padding:10px 12px; box-shadow:0 12px 30px rgba(0,0,0,0.55); }
  .gl-pop.open { display:block; }
  .gl-pop-hd { display:flex; align-items:flex-start; justify-content:space-between; gap:8px; margin-bottom:6px; }
  .gl-pop-title { font-size:12.5px; font-weight:700; color:#f8fafc; }
  .gl-pop-x { background:none; border:none; color:#94a3b8; font-size:14px; cursor:pointer; padding:0 2px; line-height:1; }
  .gl-pop-x:hover { color:#f8fafc; }
  .gl-pop-body { font-size:12px; line-height:1.55; color:#cbd5e1; margin-bottom:8px; }
  .gl-pop-more { font-size:11.5px; font-weight:600; color:#7dd3fc; background:#162a42; border:1px solid #2b4e74; border-radius:6px; padding:4px 8px; cursor:pointer; }
  .gl-pop-more:hover { border-color:#38bdf8; color:#f0f9ff; }
"""

# Bilingual metric glossary (kept strictly free of forbidden legacy test strings)
_GLOSSARY_GROUPS: tuple[tuple[str, tuple[tuple[str, str, str, str, str], ...]], ...] = (
    (
        "一、外部三把考官尺子（R1 / R2 / R3）",
        (
            (
                "r1_overview",
                "R1 Ladder",
                "第一把尺子：1打7 实战平均名次",
                "low",
                "把当前模型放进 8 人酒馆局，其余 7 席来自离线构建的 5 档难度对手库（每项打 512 局）。1.0 = 局局吃鸡，4.5 = 中游，8.0 = 局局速八，数值越低越强。",
            ),
            (
                "r1_tiers",
                "T0 ～ T4",
                "R1 五档对手难度",
                "low",
                "T0 最弱（纯规则电脑）、T1 偏弱、T2 中等、T3 强档（核心主战尺子，起跑线 L-600 为 3.68）、T4 地狱档（超高战力抗压极限，L-600 为 6.39）。各档平均名次都是越低越好。",
            ),
            (
                "sample_greedy",
                "s / g（sample / greedy）",
                "两种出牌模式",
                "info",
                "s = sample（按模型输出的概率分布抽签出牌，偏探索）；g = greedy（每步永远选概率最高的最稳走法，偏实战极限发挥）。同档下通常 g 比 s 更低（更强）。",
            ),
            (
                "r2_tavernbench",
                "R2 TavernBench",
                "第二把尺子：288 道残局笔试",
                "high",
                "原论文配套的 288 道固定残局考题，分决策总准确率（decision_acc）、80 道直接选牌题（Policy-Map）与局面估值排序题（value_rank）。百分比越高越强。",
            ),
            (
                "policy_map",
                "Policy-Map (PM)",
                "直接选牌 80 题（核心防退化红线）",
                "high",
                "TavernBench 里最直接考察「看到局面能不能立刻选出正确买卖/站位操作」的 80 道题。绿虚线 25%（20/80）是安全底线，越高越好。",
            ),
            (
                "r3_openskill",
                "R3 OpenSkill (μ−3σ)",
                "第三把尺子：8 人多模型天梯",
                "high",
                "让候选模型与固定参考模型同桌混打 256 桌，用 OpenSkill 计算实力均值 μ 与不确定度 σ；保底战力 = μ−3σ（conservative）。vs L-575 > 0 说明打赢留出考官，高于 +2.68 说明超过起跑线 L-600。",
            ),
            (
                "parity",
                "Parity (0.0 / 50%)",
                "五五开基准线",
                "info",
                "胜率图里的 50% 虚线或天梯差里的 0.0 虚线，代表「打成平手」。曲线稳稳站在这条虚线之上就是真正赢过对手。",
            ),
        ),
    ),
    (
        "二、自博弈与参考模型代号",
        (
            (
                "pfsp",
                "PFSP 自博弈池",
                "优先虚拟自博弈",
                "high",
                "训练时从历史存档池动态挑对手陪练（优先多打难缠的历史版本，同时抽一定比例复习旧版本防遗忘）。对手会同步变强，因此要看对固定起跑线的胜率是否上涨。",
            ),
            (
                "pfsp_winrate",
                "PFSP vs init / pool_mean / pool_min",
                "内战对历史池胜率",
                "high",
                "vs init = 打第一阶段起跑线 L-600 的直接胜率（持续高于 50% 说明一直在甩开旧自己）；pool_mean = 打池内所有历史存档的平均胜率；pool_min = 打最难打的那个历史版本的胜率。",
            ),
            (
                "l600_l575",
                "L-600 / L-575 (HELD_OUT)",
                "起跑线与留出考官",
                "info",
                "L-600 是第一阶段 18M 大模型第 600 轮权重（本阶段热启起跑线）；L-575 是第 575 轮权重，永不进入训练对手池（HELD_OUT = 留出考官），专门防止模型针对池内对手背题作弊。",
            ),
        ),
    ),
    (
        "三、训练过程体检指标",
        (
            (
                "iteration_elapsed",
                "Iteration / Elapsed",
                "训练轮次与总耗时",
                "info",
                "Iteration = 已完成的 PPO 梯度更新轮数（本配置每轮吃 65,536 个对齐决策步）；dec = 累计训练决策步总数；Elapsed = 总墙钟耗时及卡数/数值精度（fp32）。",
            ),
            (
                "avg_placement",
                "Avg Placement",
                "训练桌平均名次",
                "low",
                "当前训练桌里模型拿到的平均名次（1～8 名，越低越好）。注意：在 PFSP 自博弈里因为对手也在同步变强，这条线横在 3.2～3.5 附近是完全正常的，看实力请看上方外部考官与 PFSP 胜率。",
            ),
            (
                "top4_top1",
                "Top-4 / Top-1 Rate",
                "前四上分率 / 吃鸡率",
                "high",
                "Top-4 = 训练局进前四名（酒馆战棋算上分）的比例；Top-1 = 拿第一名（吃鸡）的比例。越高越好；自博弈模式下前四率稳在 65%～75% 属健康区间。",
            ),
            (
                "explained_var",
                "Explained Var (EV) & p_acc",
                "裁判准度与名次预测准确率",
                "high",
                "EV = 价值网络（Critic 裁判）预测终局得分的解释方差（健康 0.55～0.85；跌破 0.40 说明裁判估不准了）；p_acc = 辅助头直接猜中 1～8 名确切名次的准确率。",
            ),
            (
                "norm_entropy",
                "Norm Entropy / Entropy",
                "归一化策略熵（探索多样性）",
                "mid",
                "衡量出牌随机度：0 = 彻底死板只认一个动作，1 = 闭眼瞎点。健康区间 0.15～0.35；跌破 0.12 红线说明策略早熟僵化、不肯探索新打法。",
            ),
            (
                "approx_kl",
                "Approx KL (x100)",
                "单轮策略更新步幅",
                "mid",
                "衡量每一轮参数更新让策略分布偏离旧策略多远（图里乘了 100 方便看）。健康约 0.2～2.0（原始值 0.002～0.02）；飙太高说明步子迈太大，容易触发 KL 熔断保护。",
            ),
            (
                "dec_per_game",
                "Dec / Game",
                "平均每局决策步数",
                "mid",
                "一局酒馆战棋平均点多少下操作，正常为 250～380。若飙破 600 虚线说明 AI 卡在免费挪位置/刷新死循环里，连续 3 轮超 1500 会自动熔断急停。",
            ),
            (
                "action_breakdown",
                "Tavern Action Breakdown",
                "酒馆全 10 类操作占比拆解",
                "info",
                "全部 10 类动作占总决策比例（合计 100%）：Play/Mag（打手牌/磁力）、Choose/Act（选英雄/大小饰品/发现/选目标/随从激活）、Buy（买牌）、Hero/Gift（英雄技能/黑暗之赐/取消）、Move（调站位）、EndTurn（结束回合）、Refresh（刷新商店）、Freeze（冻结）、Sell（卖牌）、Upgrade（升本）。",
            ),
            (
                "throughput_timing",
                "Throughput (dec/s) & Timing",
                "吞吐速度与单轮耗时拆解",
                "high",
                "dec/s（fps）= 每秒处理的决策步数（越高越快）；total_s = 每轮总秒数 = rollout_s（多局采样 + 对手推理）+ update_s（GPU 反向传播更新）。",
            ),
        ),
    ),
    (
        "四、显卡与系统监控（GPU Monitor）",
        (
            (
                "gpu_monitor",
                "Util / VRAM / Power / Temp",
                "显卡利用率、显存、功耗与温度",
                "info",
                "只统计本任务占用的物理显卡：Util = 算力利用率（同步 PPO 在采样和更新间交替，10 秒波形呈 20%～100% 锯齿波完全正常）；VRAM = 已用/总显存；Power = 实时功耗（W）；Temp = 核心温度（<72°C 凉爽，>82°C 偏热）。",
            ),
        ),
    ),
)

_GLOSSARY_DIR_META: dict[str, tuple[str, str]] = {
    "low": ("越低越好 ↓", "gl-dir-low"),
    "high": ("越高越好 ↑", "gl-dir-high"),
    "mid": ("适中健康", "gl-dir-mid"),
    "info": ("概念说明", "gl-dir-info"),
}


def _help_dot(gkey: str, label: str = "查看白话解释") -> str:
    return (
        f'<button type="button" class="help-dot" data-gkey="{html.escape(gkey)}" '
        f'title="{html.escape(label)}" aria-label="{html.escape(label)}">?</button>'
    )


def _render_glossary_widget() -> str:
    """Render floating toggle button, right-hand side glossary drawer, popover, and legacy DOM annotator."""
    groups_html: list[str] = []
    entries_js_map: dict[str, dict[str, str]] = {}
    for group_title, items in _GLOSSARY_GROUPS:
        cards: list[str] = []
        for gkey, term, cn, dir_code, desc in items:
            dir_lbl, dir_cls = _GLOSSARY_DIR_META.get(dir_code, ("概念说明", "gl-dir-info"))
            search_blob = f"{term} {cn} {desc}".lower()
            entries_js_map[gkey] = {
                "term": term,
                "cn": cn,
                "dir": dir_lbl,
                "dirCls": dir_cls,
                "desc": desc,
            }
            cards.append(
                f'<div class="gl-item" data-gkey="{html.escape(gkey)}" data-search="{html.escape(search_blob)}">'
                f'<div class="gl-item-top">'
                f'<span class="gl-term">{html.escape(term)}<span class="gl-cn">{html.escape(cn)}</span></span>'
                f'<span class="gl-dir {dir_cls}">{html.escape(dir_lbl)}</span>'
                f'</div>'
                f'<p class="gl-desc">{html.escape(desc)}</p>'
                f'</div>'
            )
        groups_html.append(
            f'<div class="gl-group" data-group="{html.escape(group_title)}">'
            f'<div class="gl-group-hd">{html.escape(group_title)}</div>'
            f'{"".join(cards)}</div>'
        )

    entries_json = json.dumps(entries_js_map, ensure_ascii=False).replace("</", "<\\/")
    script = f"""<script id="metric-glossary-script">
(function(){{
  var DATA = {entries_json};
  var OPEN_KEY = "autotavern_glossary_open";
  var HINT_KEY = "autotavern_glossary_hints";
  var SCROLL_KEY = "autotavern_glossary_scroll";
  var body = document.body;
  var drawer = document.getElementById("metric-glossary-drawer");
  var fab = document.getElementById("glossary-fab-btn");
  var backdrop = document.getElementById("glossary-backdrop");
  var closeBtn = document.getElementById("glossary-close-btn");
  var searchInput = document.getElementById("glossary-search");
  var hintsChk = document.getElementById("glossary-hints-chk");
  var glBody = document.getElementById("glossary-body");
  var pop = document.getElementById("metric-glossary-pop");
  var popTitle = document.getElementById("gl-pop-title");
  var popBody = document.getElementById("gl-pop-body");
  var popMore = document.getElementById("gl-pop-more");
  var popClose = document.getElementById("gl-pop-x");
  var activePopKey = "";

  function setDrawer(open) {{
    body.classList.toggle("glossary-open", !!open);
    if (fab) fab.textContent = open ? "✕ 收起解说" : "📖 指标白话解说";
    try {{ localStorage.setItem(OPEN_KEY, open ? "1" : "0"); }} catch (e) {{}}
  }}

  function setHints(show) {{
    body.classList.toggle("hints-hidden", !show);
    if (hintsChk) hintsChk.checked = !!show;
    try {{ localStorage.setItem(HINT_KEY, show ? "1" : "0"); }} catch (e) {{}}
  }}

  function closePop() {{
    if (pop) pop.classList.remove("open");
    activePopKey = "";
  }}

  function jumpToDrawerItem(key) {{
    closePop();
    setDrawer(true);
    if (searchInput && searchInput.value) {{
      searchInput.value = "";
      filterGlossary("");
    }}
    if (!drawer) return;
    var items = drawer.querySelectorAll(".gl-item");
    for (var i = 0; i < items.length; i++) items[i].classList.remove("gl-hi");
    var target = drawer.querySelector('.gl-item[data-gkey="' + key + '"]');
    if (target) {{
      target.classList.add("gl-hi");
      target.scrollIntoView({{ behavior: "smooth", block: "center" }});
    }}
  }}

  function showPop(key, anchorEl) {{
    var info = DATA[key];
    if (!info || !pop) {{ jumpToDrawerItem(key); return; }}
    activePopKey = key;
    popTitle.innerHTML = "";
    var s1 = document.createElement("span");
    s1.textContent = info.term + " · " + info.cn + " ";
    var badge = document.createElement("span");
    badge.className = "gl-dir " + info.dirCls;
    badge.textContent = info.dir;
    popTitle.appendChild(s1);
    popTitle.appendChild(badge);
    popBody.textContent = info.desc;
    pop.classList.add("open");
    var rect = anchorEl.getBoundingClientRect();
    var pw = pop.offsetWidth || 310;
    var ph = pop.offsetHeight || 140;
    var left = Math.min(Math.max(12, rect.left - 12), window.innerWidth - pw - 12);
    var top = rect.bottom + 8;
    if (top + ph > window.innerHeight - 12) top = Math.max(12, rect.top - ph - 8);
    pop.style.left = left + "px";
    pop.style.top = top + "px";
  }}

  function filterGlossary(q) {{
    var needle = (q || "").trim().toLowerCase();
    if (!drawer) return;
    var groups = drawer.querySelectorAll(".gl-group");
    for (var g = 0; g < groups.length; g++) {{
      var items = groups[g].querySelectorAll(".gl-item");
      var shown = 0;
      for (var i = 0; i < items.length; i++) {{
        var hay = items[i].getAttribute("data-search") || "";
        var ok = !needle || hay.indexOf(needle) !== -1;
        items[i].style.display = ok ? "" : "none";
        if (ok) shown++;
      }}
      groups[g].style.display = shown > 0 ? "" : "none";
    }}
  }}

  // Progressively annotate legacy/pre-rendered KPI labels & charts with Chinese subtitles + ? buttons
  function annotateLegacyElements() {{
    var KPI_MAP = [
      ["iteration", "训练轮次", "iteration_elapsed"],
      ["elapsed", "已跑时长", "iteration_elapsed"],
      ["avg placement", "训练名次↓", "avg_placement"],
      ["top-4 rate", "前四率↑", "top4_top1"],
      ["tavernbench", "残局考分↑", "r2_tavernbench"],
      ["norm entropy", "多样性", "norm_entropy"],
      ["explained var", "裁判准度↑", "explained_var"],
      ["dec / game", "每局步数", "dec_per_game"]
    ];
    var kpis = document.querySelectorAll(".kpi .lbl");
    for (var i = 0; i < kpis.length; i++) {{
      var el = kpis[i];
      if (el.getAttribute("data-cn-done") || el.querySelector(".help-dot")) continue;
      var txt = (el.textContent || "").trim().toLowerCase();
      for (var j = 0; j < KPI_MAP.length; j++) {{
        if (txt.indexOf(KPI_MAP[j][0]) !== -1) {{
          var sp = document.createElement("span");
          sp.className = "cn-lbl";
          sp.textContent = KPI_MAP[j][1];
          var btn = document.createElement("button");
          btn.type = "button";
          btn.className = "help-dot";
          btn.setAttribute("data-gkey", KPI_MAP[j][2]);
          btn.title = "查看白话解释";
          btn.textContent = "?";
          el.appendChild(sp);
          el.appendChild(btn);
          el.setAttribute("data-cn-done", "1");
          break;
        }}
      }}
    }}

    var CHART_MAP = [
      ["avg placement", "avg_placement", "怎么看：训练桌平均名次（1.0=吃鸡，8.0=速八，越低越好）。自博弈时对手同步变强，保持 3.2～3.5 平线属正常，请看外部考官与 PFSP 胜率。"],
      ["top-4 & top-1", "top4_top1", "怎么看：前四率（绿线，进前四算上分）与吃鸡率（黄线，拿第一），越高越好；自博弈模式前四率 65%～75% 属健康。"],
      ["value explained variance", "explained_var", "怎么看：EV（紫线，裁判预测最终名次准度，健康 >0.55）；p_acc（橙线，直接猜中 1～8 名的准确率）。"],
      ["normalized entropy", "norm_entropy", "怎么看：归一化策略熵（0=彻底死板，1=闭眼瞎点），健康 0.15～0.35；跌破 0.12 红线说明策略过早僵化。"],
      ["tavern action breakdown", "action_breakdown", "怎么看：全 10 类操作占比（合计 100%）——Play/Mag(打牌/磁力)、Choose/Act(选英雄/饰品/发现/目标/激活)、Buy(买)、Hero/Gift(英雄技能/黑暗之赐/取消)、Move(挪位)、EndTurn(结束)、Refresh(刷)、Freeze(冻)、Sell(卖)、Upgrade(升本)。"],
      ["tavernbench 30-task", "r2_tavernbench", "怎么看：训练中抽查的 30 道残局速测题准确率（越高越好）；未开速测时请直接看上方完整的 288 题 R2 考分。"],
      ["policy entropy & approx kl", "approx_kl", "怎么看：粉线=原始策略熵；青线=单轮更新步幅（KL × 100），稳在 0.2～2.0 说明更新稳健，飙太高会触发熔断。"],
      ["decisions / game", "dec_per_game", "怎么看：平均每局操作步数（正常 250～380）。飙破 600 虚线说明陷入免费动作死循环，超 1500 会急停。"],
      ["throughput (dec/s)", "throughput_timing", "怎么看：训练吞吐速度（每秒决策步数 dec/s，越高越快）；随着历史快照池变大，推理开销会让速度略有下降。"],
      ["iteration duration", "throughput_timing", "怎么看：每轮耗时拆解（秒）——白线=总耗时，蓝线=对局采样 rollout_s，红线=GPU 更新 update_s。"],
      ["10s gpu utilization", "gpu_monitor", "怎么看：10 秒粒度显卡利用率曲线。同步 PPO 在「采样(约20%)」与「更新(95%～100%)」间交替，出现规律锯齿波完全正常。"],
      ["occupied gpu utilization per iteration", "gpu_monitor", "怎么看：每轮占用显卡的平均/峰值算力利用率（%）。"],
      ["occupied gpu vram", "gpu_monitor", "怎么看：每轮占用显卡的显存占用（GB），平稳不持续上涨说明无显存泄漏。"],
      ["occupied gpu power", "gpu_monitor", "怎么看：每轮占用显卡的功耗（W），反映 GPU 实际做功强度。"],
      ["occupied gpu temperature", "gpu_monitor", "怎么看：每轮占用显卡的核心温度（°C），低于 72°C 凉爽，超过 82°C 偏热。"]
    ];
    var cards = document.querySelectorAll(".card");
    for (var c = 0; c < cards.length; c++) {{
      var card = cards[c];
      var h3 = card.querySelector("h3");
      if (!h3) continue;
      var htxt = (h3.textContent || "").trim().toLowerCase();
      for (var m = 0; m < CHART_MAP.length; m++) {{
        if (htxt.indexOf(CHART_MAP[m][0]) !== -1) {{
          if (!h3.querySelector(".help-dot") && !(h3.parentNode && h3.parentNode.querySelector(".help-dot"))) {{
            var b2 = document.createElement("button");
            b2.type = "button";
            b2.className = "help-dot";
            b2.setAttribute("data-gkey", CHART_MAP[m][1]);
            b2.title = "查看白话解释";
            b2.textContent = "?";
            h3.insertAdjacentElement("afterend", b2);
          }}
          if (!card.querySelector(".chart-hint")) {{
            var hd = card.querySelector(".card-hd");
            var hintDiv = document.createElement("div");
            hintDiv.className = "chart-hint";
            hintDiv.textContent = CHART_MAP[m][2];
            if (hd && hd.parentNode === card) hd.insertAdjacentElement("afterend", hintDiv);
            else h3.insertAdjacentElement("afterend", hintDiv);
          }}
          break;
        }}
      }}
    }}
  }}

  if (fab) fab.addEventListener("click", function() {{ setDrawer(!body.classList.contains("glossary-open")); }});
  if (closeBtn) closeBtn.addEventListener("click", function() {{ setDrawer(false); }});
  if (backdrop) backdrop.addEventListener("click", function() {{ setDrawer(false); }});
  if (searchInput) searchInput.addEventListener("input", function() {{ filterGlossary(this.value); }});
  if (hintsChk) hintsChk.addEventListener("change", function() {{ setHints(this.checked); }});
  if (popClose) popClose.addEventListener("click", closePop);
  if (popMore) popMore.addEventListener("click", function() {{ if (activePopKey) jumpToDrawerItem(activePopKey); }});
  if (glBody) {{
    glBody.addEventListener("scroll", function() {{
      try {{ sessionStorage.setItem(SCROLL_KEY, String(glBody.scrollTop)); }} catch (e) {{}}
    }});
  }}

  document.addEventListener("click", function(ev) {{
    var t = ev.target;
    if (t && t.classList && t.classList.contains("help-dot")) {{
      ev.stopPropagation();
      var k = t.getAttribute("data-gkey") || "";
      if (activePopKey === k && pop && pop.classList.contains("open")) {{ closePop(); return; }}
      showPop(k, t);
      return;
    }}
    if (pop && pop.classList.contains("open") && !pop.contains(t)) closePop();
  }});

  document.addEventListener("keydown", function(ev) {{
    if (ev.key === "Escape") {{ closePop(); setDrawer(false); }}
    else if (ev.key === "?" && (!document.activeElement || !/INPUT|TEXTAREA/.test(document.activeElement.tagName))) {{
      setDrawer(!body.classList.contains("glossary-open"));
    }}
  }});

  try {{
    if (localStorage.getItem(OPEN_KEY) === "1") setDrawer(true);
    if (localStorage.getItem(HINT_KEY) === "0") setHints(false);
    var savedScroll = parseInt(sessionStorage.getItem(SCROLL_KEY) || "0", 10);
    if (glBody && savedScroll > 0) glBody.scrollTop = savedScroll;
  }} catch (e) {{}}

  annotateLegacyElements();
}})();
</script>"""

    return (
        f'<button type="button" id="glossary-fab-btn" class="glossary-fab" title="打开或收起右侧指标白话解说（快捷键 ?）">📖 指标白话解说</button>'
        f'<div id="glossary-backdrop" class="glossary-backdrop"></div>'
        f'<aside id="metric-glossary-drawer" class="glossary-drawer" aria-label="看板指标白话解说">'
        f'<div class="gl-hd"><h2>📖 看板指标白话解说</h2><button type="button" id="glossary-close-btn" class="gl-close">收起 ✕</button></div>'
        f'<div class="gl-tools">'
        f'<input id="glossary-search" class="gl-search" type="search" placeholder="搜缩写或英文：R1 / T3 / s / g / L-600 / EV / KL...">'
        f'<label class="gl-toggle"><input id="glossary-hints-chk" type="checkbox" checked> 显示每张图下方的 1 行白话说明</label>'
        f'</div>'
        f'<div id="glossary-body" class="gl-body">'
        f'<div class="gl-cheat"><h3>⚡ 一眼判断「模型变强没」4 条口诀</h3><ol>'
        f'<li><b>R1 T3 / T4 名次越低越好</b>：1.0=吃鸡、8.0=速八；低于虚线即打赢起跑线 <code>L-600</code>。</li>'
        f'<li><b>R2 笔试 &amp; Policy-Map 越高越好</b>：<code>Policy-Map</code> 须守住 25%（20/80）底线。</li>'
        f'<li><b>R3 天梯差越高越好</b>：<code>&gt;0</code> 赢留出考官 <code>L-575</code>，<code>&gt;+2.68</code> 超过 <code>L-600</code>。</li>'
        f'<li><b>自博弈名次平线正常</b>：对手同步变强，看 <b>PFSP 蓝线高于 50% 上涨</b> 才是真进步！</li>'
        f'</ol></div>'
        f'{"".join(groups_html)}'
        f'</div>'
        f'</aside>'
        f'<div id="metric-glossary-pop" class="gl-pop" role="dialog" aria-label="指标说明">'
        f'<div class="gl-pop-hd"><div id="gl-pop-title" class="gl-pop-title"></div><button type="button" id="gl-pop-x" class="gl-pop-x" aria-label="关闭">✕</button></div>'
        f'<div id="gl-pop-body" class="gl-pop-body"></div>'
        f'<button type="button" id="gl-pop-more" class="gl-pop-more">在右侧边栏查看全部 &rarr;</button>'
        f'</div>'
        f'{script}'
    )

_TASK_BRIEF_CSS = """
  .tb-panel { background:linear-gradient(135deg,#132236 0%,#111927 100%); border:1px solid #274163; border-left:3px solid #38bdf8; border-radius:12px; padding:12px 14px; margin-bottom:14px; }
  .tb-panel-hd { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:9px; }
  .tb-panel-title { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  .tb-panel-title h2 { font-size:14.5px; margin:0; color:#f8fafc; }
  .tb-tag { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; background:#163452; color:#7dd3fc; border:1px solid #295885; }
  .tb-src { font-size:11px; color:#94a3b8; }
  .tb-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:10px; }
  .tb-item { background:#101725; border:1px solid #213149; border-radius:8px; padding:9px 11px; }
  .tb-item-watch { background:#0f2024; border-color:#1f5856; }
  .tb-k { font-size:11px; font-weight:700; color:#7dd3fc; margin-bottom:4px; }
  .tb-item-watch .tb-k { color:#4ade80; }
  .tb-v { font-size:12.5px; line-height:1.55; color:#e2e8f0; margin:0; }
"""

_TASK_BRIEF_LIMITS: dict[str, int] = {
    "tag": 48,
    "what": 240,
    "why": 240,
    "watch": 240,
}


_LOCAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/][^\s\"'<>|、，,；;：:）\]」]+|(?:(?<=^)|(?<=[\s(\[「（、，,；;：:]))(?:~/[^\s\"'<>|、，,；;：:）\]」]+|/[A-Za-z0-9._-]+(?:/[^\s\"'<>|、，,；;：:）\]」]+)+))"
)


def _redact_local_paths(text: str) -> str:
    return _LOCAL_PATH_RE.sub("[path]", text)


def _clean_brief_text(raw: Any, max_len: int) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = _redact_local_paths(re.sub(r"\s+", " ", raw).strip())
    if not cleaned:
        return None
    cleaned = cleaned[:max_len]
    try:
        cleaned.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        return None
    return cleaned


def normalize_task_brief(raw: Any) -> dict[str, str] | None:
    """Validate and sanitize a Chinese task brief using a strict field allowlist."""
    if isinstance(raw, str):
        what = _clean_brief_text(raw, _TASK_BRIEF_LIMITS["what"])
        return {"what": what} if what else None
    if not isinstance(raw, dict):
        return None
    out: dict[str, str] = {}
    for key, limit in _TASK_BRIEF_LIMITS.items():
        val = _clean_brief_text(raw.get(key), limit)
        if val:
            out[key] = val
    if not out:
        return None
    src = raw.get("source")
    if isinstance(src, str) and src.strip().lower() in ("explicit", "auto"):
        out["source"] = src.strip().lower()
    return out


def read_run_task_brief(run_dir: Path) -> dict[str, str] | None:
    brief_path = run_dir / "task_brief.json"
    if not brief_path.is_file():
        return None
    try:
        raw = json.loads(brief_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None
    return normalize_task_brief(raw)


def write_run_task_brief(run_dir: Path, raw: Any) -> dict[str, str] | None:
    brief = normalize_task_brief(raw)
    if not brief:
        return None
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / "task_brief.json"
    tmp = run_dir / f".task_brief.{os.getpid()}.tmp.json"
    tmp.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return brief


def build_config_task_brief(
    run_name: str,
    *,
    train_cfg: Any = None,
    model_cfg: Any = None,
) -> dict[str, str]:
    """Generate a path-free plain-Chinese task brief for new training runs from explicit config or YAML fields."""
    raw_explicit = getattr(train_cfg, "task_brief", None) if train_cfg is not None else None
    if raw_explicit is None and isinstance(train_cfg, dict):
        raw_explicit = train_cfg.get("task_brief")
    explicit = normalize_task_brief(raw_explicit)
    if explicit and all(k in explicit for k in ("tag", "what", "why", "watch")):
        return explicit

    def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    meta_hint: dict[str, Any] = {}
    mix = _cfg_get(train_cfg, "opponent_mix", None)
    if isinstance(mix, dict):
        if int(mix.get("library", 0) or 0) > 0:
            meta_hint["library_rung"] = float(mix.get("library_initial_rung", 2.0) or 2.0)
        if int(mix.get("snapshots", 0) or 0) > 0:
            meta_hint["pfsp_init_win_rate"] = 0.5
    mode = _cfg_get(train_cfg, "mode", None)
    if isinstance(mode, str) and mode:
        meta_hint["mode"] = mode
    total_iters = _cfg_get(train_cfg, "total_iterations", None)
    d_model = _cfg_get(model_cfg, "d_model", None)
    n_layers = _cfg_get(model_cfg, "n_layers", None)
    if isinstance(d_model, int) and isinstance(n_layers, int):
        meta_hint["model_label"] = "18M 大模型" if (d_model >= 512 or n_layers >= 6) else "3M 小模型"
    if isinstance(total_iters, int) and total_iters > 0:
        meta_hint["total_iterations"] = total_iters

    resolved = infer_task_brief(run_name, explicit_brief=explicit, meta=meta_hint)
    return {k: resolved[k] for k in ("tag", "what", "why", "watch")}


def _auto_task_brief_from_name(
    run_name: str,
    *,
    metrics_rows: Sequence[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, str]:
    rn = (run_name or "").strip().lower()
    m = meta or {}
    rows = metrics_rows or ()
    has_lib = _is_finite(m.get("library_rung")) or any(
        isinstance(r, dict) and (_is_finite(r.get("library_rung")) or _is_finite(r.get("library_rung_used")))
        for r in rows[-5:]
    )
    has_pfsp = _is_finite(m.get("pfsp_init_win_rate")) or _is_pfsp_selfplay(rows)

    if "smoke" in rn:
        stage_lbl = "Stage 2B" if "stage2b" in rn else ("Stage 2A" if "stage2a" in rn else "工程")
        return {
            "tag": f"{stage_lbl} 冒烟验证",
            "what": "短轮次冒烟测试（约 20 轮），专门跑通新代码的热启、断点续训、数值精度、监控与 VPS 回传链路。",
            "why": "在砸 4 张显卡跑几百轮正式训练前，先用几分钟确认代码不崩、不出现 NaN、存档与断点续训严丝合缝。",
            "watch": "重点看「是否 0 告警/0 异常跑完」和「训练名次、EV 裁判准度、吞吐速度是否正常启动」。",
        }
    is_s3_run = "s3_" in rn or "stage3" in rn or "37_2" in rn
    if "stage2c" in rn or (has_lib and not is_s3_run):
        return {
            "tag": "主线训练 · Stage 2C",
            "what": "18M 大模型 4 卡主线训练，采用 2/2/1/3 席位（2 己方 + 2 历史强档 + 1 电脑 + 3 席自适应标定对手库），接续 2B 第 800 轮权重继续冲刺。",
            "why": "Stage 2B 在 T3/T4 外考撞到了上限，因为训练桌缺高强度外部压力；本轮引入会自动升难度的标定库，逼模型学会中后期提战力。",
            "watch": "重点看「R1 T3 / T4 外考名次（越低越好，能否跌破 2B 的 2.70 / 5.54）」和「自适应库难度档位（能否稳步突破 T3.25）」。",
        }
    if "ctrl_4v4" in rn:
        return {
            "tag": "18M 因果对照 · 无 PFSP",
            "what": "18M 大模型 4 卡对照组（100 轮），保持 4v4 弱电脑环境、不开 PFSP 历史池（保留热启与 KL 锚点）。",
            "why": "和 Stage 2B 主线做单变量对照，专门确认实力上涨究竟是不是 PFSP 自博弈池带来的，还是单纯多训 100 轮的红利。",
            "watch": "重点看「第 100 轮 R1 T3 名次与 R2 选牌率」对比 Stage 2B 主线同轮次的差距。",
        }
    if "ctrl_no_anchor" in rn:
        return {
            "tag": "18M 因果对照 · 无 KL 锚点",
            "what": "18M 大模型 4 卡对照组（100 轮），开 PFSP 历史对手池但关闭前 100 轮 KL Anchor 锚点约束。",
            "why": "验证关掉 KL 锚点后，模型刚切入新环境时会不会把第一阶段学到的基础选牌能力洗掉或引发策略大抖动。",
            "watch": "重点看「R2 Policy-Map 选牌准确率（是否守住 25% 底线）」和「前 50 轮 Approx KL 更新步幅是否飙升」。",
        }
    if "abl_small_base" in rn:
        return {
            "tag": "小模型消融 · 基准组",
            "what": "3M 小模型 2 卡单变量消融基准组（200 轮，沿用 gae_lambda=0.995 与联合熵 joint）。",
            "why": "用便宜快速的小模型给消融实验定基准尺子，用来和改 GAE（lam1）或改熵公式（type_ent）的变体直接比输赢。",
            "watch": "重点看「尾段训练名次（越低越好）」和「EV 裁判准度（越高越稳）」，作为其余消融组的对照基线。",
        }
    if "abl_small_lam1" in rn:
        return {
            "tag": "小模型消融 · GAE λ=1.0",
            "what": "3M 小模型 2 卡消融实验（200 轮），仅把信用分配参数 gae_lambda 从 0.995 改成 1.0（纯整局蒙特卡洛回报）。",
            "why": "测试长对局里去掉时间折扣会不会帮模型更好学会后期发力，还是会让裁判估值方差变大、拖垮学习。",
            "watch": "重点看「尾段平均名次」和「EV 裁判准度」——若明显劣于 base 组就果断否决 λ=1.0。",
        }
    if "abl_small_type_ent" in rn:
        return {
            "tag": "小模型消融 · 仅动作类型熵",
            "what": "3M 小模型 2 卡消融实验（200 轮），仅把熵正则从联合熵（joint）改成仅算动作大类熵（type_only）。",
            "why": "验证去掉子目标数量偏置后，能不能减少冗余挪位置操作同时保住探索多样性、提升平均名次。",
            "watch": "重点看「尾段平均名次」和「Norm Entropy 探索多样性（避免跌破 0.12 僵化红线）」。",
        }
    if "stage2b" in rn:
        return {
            "tag": "主线训练 · Stage 2B",
            "what": "18M 大模型 4 卡 PFSP 自博弈主线训练（2 己方 + 4 历史快照 + 2 电脑），从第一阶段 L-600 热启并带前 100 轮 KL 锚点。",
            "why": "解决第一阶段只打弱电脑导致的过拟合和残局选牌退化，让模型和不断变强的历史自己互打来拉升实战上限。",
            "watch": "重点看「R1 T3 名次（越低越强，基准 3.68）」和「PFSP 对起跑线 L-600 胜率（稳居 50% 以上持续上涨）」。",
        }
    if "paper18m_stage1" in rn or "stage1" in rn:
        return {
            "tag": "Stage 1 主线 · 18M 基线",
            "what": "18M 论文规格大模型第一阶段训练（600 轮，4v4 混合电脑桌，启用 14 类分解动作头与 ActionFilter 防刷步）。",
            "why": "从零把大模型先在规则电脑桌里训到稳定吃鸡，产出 Stage 2 的热启起跑线 L-600 与留出考官 L-575。",
            "watch": "重点看「1打7 实战名次（压到 1.77、前四率 96.5%）」和「TavernBench 残局考分（暴露后期过拟合弱电脑）」。",
        }
    if "small_factored" in rn:
        return {
            "tag": "架构验证 · 分解动作头",
            "what": "3M 小模型架构验证跑（200 轮，4v4 混合电脑），首次启用 14 类分解动作头 + ActionFilter。",
            "why": "验证新动作空间能不能彻底治好旧版的「疯狂挪位置死循环」顽疾，为 18M 大模型铺路。",
            "watch": "重点看「Dec / Game 每局步数（降回 300 左右的正常区间）」和「1打7 名次（是否冲进 2.50 以内）」。",
        }
    if "rung1_small_v2" in rn:
        return {
            "tag": "早期基线 · 扁平动作头 v2",
            "what": "早期 3M 小模型（旧版扁平 245 动作头，1打7 规则电脑），加上了每回合操作次数上限。",
            "why": "摸底旧版扁平动作头加上步数上限后，能不能摆脱刷免费动作、学会正常买卖打牌。",
            "watch": "重点看「动作拆解里的 Move 占比（仍高达 80%+，直接证明必须升级分解动作头）」。",
        }
    if "rung1_small_v1" in rn:
        return {
            "tag": "早期试探 · 无上限扁平头",
            "what": "最早的 3M 小模型首跑（旧版扁平 245 动作头，无回合步数上限，第 101 轮触发异常熔断）。",
            "why": "首次跑通模拟器与 PPO 闭环，暴露了免费挪位置/冻结会被模型刷成 15,000 步/局的致命问题。",
            "watch": "重点看「Dec / Game 每局步数（飙到 15,000+ 触发熔断）」，这是后来设计 ActionFilter 的直接原因。",
        }

    # Generic fallback for Stage 2D / Stage 3 / future custom experiments
    model_lbl = str(m.get("model_label") or ("18M 大模型" if "18m" in rn or "paper" in rn else ("3M 小模型" if "small" in rn else "RL 策略模型")))
    ws_val = _safe_int(m.get("world_size"), 0)
    gpu_lbl = f" {ws_val} 卡" if ws_val > 0 else ""
    iters_val = _safe_int(m.get("total_iterations"), 0)
    iter_lbl = f"（计划 {iters_val} 轮）" if iters_val > 0 else ""
    if "stage3" in rn:
        tag = "主线训练 · Stage 3"
    elif "stage2d" in rn:
        tag = "主线训练 · Stage 2D"
    elif "ctrl" in rn:
        tag = "对照实验"
    elif "abl" in rn:
        tag = "消融实验"
    else:
        tag = "强化学习训练任务"

    mode_str = str(m.get("mode") or (rows[-1].get("mode") if rows and isinstance(rows[-1], dict) else "") or "")
    if has_pfsp:
        mode_desc = "PFSP 历史自博弈池"
        watch = "重点看「R1 T3 / T4 外考名次（越低越强）」和「PFSP 对基准胜率（稳居 50% 以上上涨）」。"
    elif mode_str == "mixed":
        mode_desc = "4v4 混合电脑桌"
        watch = "重点看「训练平均名次（越低越好，目标 ≤ 3.5）」和「前四率 / EV 裁判准度」。"
    elif mode_str == "selfplay":
        mode_desc = "8 席纯自博弈桌"
        watch = "重点看「外部 R1/R2/R3 考分」和「EV 裁判准度 / 探索多样性（避免跌破 0.12）」。"
    else:
        mode_desc = "酒馆战棋离线仿真训练"
        watch = "重点看「R1 外考平均名次（越低越好）」和「EV 裁判准度 / 每局步数（正常 250～380）」。"

    return {
        "tag": tag,
        "what": f"{model_lbl}{gpu_lbl}训练任务{iter_lbl}，当前模式为{mode_desc}。",
        "why": "验证该阶段策略/超参方案在酒馆战棋离线环境里的真实上分能力与稳定性。",
        "watch": watch,
    }


def infer_task_brief(
    run_name: str,
    *,
    explicit_brief: Any = None,
    metrics_rows: Sequence[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
    page_kind: str = "train",
) -> dict[str, str]:
    """Resolve a complete plain-Chinese task brief (`tag`, `what`, `why`, `watch`, `source`)."""
    base = _auto_task_brief_from_name(run_name, metrics_rows=metrics_rows, meta=meta)
    explicit = normalize_task_brief(explicit_brief)
    out = dict(base)
    if explicit:
        explicit_src = explicit.get("source")
        for key in ("tag", "what", "why", "watch"):
            if key in explicit:
                out[key] = explicit[key]
        out["source"] = "auto" if explicit_src == "auto" else "explicit"
    else:
        out["source"] = "auto"

    if page_kind == "eval":
        rn_low = (run_name or "").strip().lower()
        is_s3_eval = "s3_" in rn_low or "stage3" in rn_low or "37_2" in rn_low
        if is_s3_eval:
            out["what"] = (
                f"这是 {run_name} 的 Stage 3（37.2）冻结外考成绩单：过程点按 Plan B 跑 R1（T0/T2/T3/T4 抽签）+ R2 288 题画曲线，"
                f"终局跑全 6 档（T0～T5 × sample/greedy）+ R2 留正式成绩单。原任务：{out['what']}"
            )
            out["why"] = (
                "训练桌名次会随对手池和退火阶段变化，只有用 37.2 冻结考场才能客观对比不同轮次的真实成长幅度与终局上限。"
            )
            out["watch"] = (
                "重点看「R1 T3 / T4 连续曲线（越低越强）」与「终局全量成绩卡里 T3/T4/T5 的 greedy 最稳名次与吃鸡率」，辅看 R2 288 题跨版本体检分。"
            )
        else:
            out["what"] = (
                f"这是 {run_name} 的离线三把考官尺子成绩单（R1 实战五档名次 / R2 288 题残局笔试 / R3 天梯互打）。"
                f"原任务：{out['what']}"
            )
            out["why"] = (
                "训练桌名次会随对手同步变强而看起来走平，只有用永不进训练池的固定考官尺子，才能客观判断模型到底变强了多少。"
            )
            out["watch"] = (
                "重点看「R1 T3 / T4 平均名次（越低越强，低于虚线即超过起跑线 L-600）」和「R2 Policy-Map 选牌率（守住 25% 底线）与 R3 vs L-575 天梯差（>0 算赢）」。"
            )
    elif page_kind == "gpu":
        out["what"] = f"这是 {run_name} 独占物理显卡的实时体检页（已自动剔除别人占用的卡）。原任务：{out['what']}"
        out["why"] = "用来一眼确认训练有没有真正吃满显卡算力、有没有显存泄漏或过热降频，避免白烧机时。"
        out["watch"] = (
            "重点看「显存 VRAM 曲线（平稳不持续爬升 = 无泄漏）」和「核心温度（<72°C 凉爽，>82°C 偏热）」；算力利用率在 20%～100% 呈锯齿波属于正常同步 PPO 节奏。"
        )
    return out


def _render_task_brief_section(
    run_name: str,
    brief: dict[str, str],
    *,
    page_kind: str = "train",
) -> str:
    tag = html.escape(str(brief.get("tag") or "训练任务"))
    what = html.escape(str(brief.get("what") or "-"))
    why = html.escape(str(brief.get("why") or "-"))
    watch = html.escape(str(brief.get("watch") or "-"))
    src = str(brief.get("source") or "auto")
    src_lbl = "新任务自带中文摘要" if src == "explicit" else "自动识别任务说明"
    heading = {
        "eval": "🧭 评估页任务说明卡（一眼看懂）",
        "gpu": "🧭 显卡监控说明卡（一眼看懂）",
    }.get(page_kind, "🧭 任务说明卡（一眼看懂）")
    return (
        f'<section id="task-brief-section" class="tb-panel" data-source="{html.escape(src)}">'
        f'<div class="tb-panel-hd">'
        f'<div class="tb-panel-title"><h2>{html.escape(heading)}</h2>'
        f'<span class="tb-tag">{tag}</span></div>'
        f'<span class="tb-src">{html.escape(src_lbl)}</span>'
        f'</div>'
        f'<div class="tb-grid">'
        f'<div class="tb-item"><div class="tb-k">📌 在跑什么</div><p class="tb-v">{what}</p></div>'
        f'<div class="tb-item"><div class="tb-k">🎯 为什么要跑</div><p class="tb-v">{why}</p></div>'
        f'<div class="tb-item tb-item-watch"><div class="tb-k">👀 重点看这 1～2 个指标</div><p class="tb-v">{watch}</p></div>'
        f'</div>'
        f'</section>'
    )


_ACTION_CHART_SPECS: tuple[tuple[str, str, str], ...] = (
    ("play_mag", "Play/Mag", "#38bdf8"),
    ("activate_choose", "Choose/Act", "#a3e635"),
    ("buy", "Buy", "#4ade80"),
    ("hero_other", "Hero/Gift", "#e2e8f0"),
    ("move", "Move", "#f87171"),
    ("end_turn", "EndTurn", "#fbbf24"),
    ("refresh", "Refresh", "#a78bfa"),
    ("freeze", "Freeze", "#22d3ee"),
    ("sell", "Sell", "#fb923c"),
    ("upgrade", "Upgrade", "#f472b6"),
)


def format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_ts_cn(epoch_s: float | None) -> str:
    if not epoch_s:
        return "-"
    try:
        return datetime.fromtimestamp(float(epoch_s), tz=_BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S CST")
    except (OSError, OverflowError, ValueError):
        return "-"


def _format_hms_cn(epoch_s: float | None) -> str:
    if not epoch_s:
        return "-"
    try:
        return datetime.fromtimestamp(float(epoch_s), tz=_BEIJING_TZ).strftime("%H:%M:%S")
    except (OSError, OverflowError, ValueError):
        return "-"


def _is_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def read_run_status(run_dir: Path) -> dict[str, Any]:
    status_path = run_dir / "status.json"
    if not status_path.exists():
        return {}
    try:
        data = json.loads(status_path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def write_run_status(
    run_dir: Path,
    status: str,
    reason: str = "",
    *,
    health: str | None = None,
    alerts: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Atomically write run lifecycle status (`status.json`) for dashboard & dead-man switch."""
    if status not in RUN_STATUSES:
        raise ValueError(f"Unsupported run status {status!r}; expected one of {RUN_STATUSES}")
    run_dir.mkdir(parents=True, exist_ok=True)
    prev = read_run_status(run_dir)
    now = time.time()
    if health is None:
        if status in ("halted_anomaly", "failed"):
            health = "HALTED"
        else:
            health = str(prev.get("health", "HEALTHY"))
    if alerts is None:
        alert_list = list(prev.get("alerts") or [])
    else:
        alert_list = [dict(a) for a in alerts]

    if status == "waiting_gpu":
        allocated_gpu_ids: list[int] | None = None
    else:
        parsed_gpus = _parse_status_reason_gpu_ids(reason)
        if parsed_gpus:
            allocated_gpu_ids = parsed_gpus
        else:
            prev_is_waiting = str(prev.get("status") or "").lower() == "waiting_gpu"
            prev_reason_gpus = [] if prev_is_waiting else _parse_status_reason_gpu_ids(str(prev.get("reason") or ""))
            if prev_reason_gpus:
                allocated_gpu_ids = prev_reason_gpus
            elif prev_is_waiting:
                allocated_gpu_ids = None
            else:
                prev_alloc = prev.get("allocated_gpu_ids")
                if isinstance(prev_alloc, list):
                    cleaned = sorted({gid for x in prev_alloc if (gid := _as_gpu_id(x)) is not None})
                    allocated_gpu_ids = cleaned or None
                else:
                    allocated_gpu_ids = None

    payload = {
        "status": status,
        "reason": reason,
        "health": health,
        "alerts": alert_list,
        "allocated_gpu_ids": allocated_gpu_ids,
        "updated_at": now,
        "updated_at_cn": _format_ts_cn(now),
    }
    target = run_dir / "status.json"
    tmp = run_dir / f".status.{os.getpid()}.tmp.json"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return payload


def report_run_status(
    run_dir: Path,
    status: str,
    reason: str = "",
    *,
    health: str | None = None,
    alerts: Sequence[dict[str, Any]] | None = None,
    push: bool = True,
    notify: bool = False,
    notify_title: str | None = None,
    notify_md: str | None = None,
) -> dict[str, Any]:
    """Update status.json, regenerate dashboard HTML, optionally push to VPS and notify WeChat."""
    write_run_status(run_dir, status, reason=reason, health=health, alerts=alerts)
    _, doc, summary = write_dashboard(run_dir)
    if push:
        push_dashboard_if_configured(run_dir, doc, summary)
    if notify:
        url = build_dashboard_url(run_dir.name)
        title = notify_title or f"[{status.upper()}] {run_dir.name}"
        md = notify_md or f"### {title}\n- **状态**: `{status}`\n- **说明**: {reason or '-'}"
        send_wechat_notification(title, md, dashboard_url=url)
    return summary


def load_metrics(metrics_path: Path) -> list[dict[str, Any]]:
    if not metrics_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in metrics_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def load_resource_samples(
    resources_path: Path,
    *,
    max_samples: int = 360,
    max_read_bytes: int = 4 * 1024 * 1024,
) -> list[dict[str, Any]]:
    """Safely tail-read `resources.jsonl` using bounded FD reads and reverse parsing."""
    if not resources_path.is_file():
        return []
    try:
        with open(resources_path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            seeked = size > max_read_bytes
            if seeked:
                f.seek(size - max_read_bytes)
            raw_bytes = f.read(max_read_bytes)
    except OSError:
        return []
    if seeked:
        nl = raw_bytes.find(b"\n")
        raw_bytes = raw_bytes[nl + 1 :] if nl != -1 else b""
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    out: list[dict[str, Any]] = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
                if max_samples > 0 and len(out) >= max_samples:
                    break
        except json.JSONDecodeError:
            continue
    out.reverse()
    return out


def _safe_int(val: Any, default: int = 0) -> int:
    if not _is_finite(val):
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError, OverflowError):
        return default


def _as_gpu_id(val: Any) -> int | None:
    if not _is_finite(val):
        return None
    try:
        fv = float(val)
        if not fv.is_integer():
            return None
        gid = int(fv)
        return gid if gid >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _gpu_list(obj: Any) -> list[dict[str, Any]]:
    if not isinstance(obj, dict):
        return []
    raw = obj.get("gpus")
    if not isinstance(raw, list):
        return []
    return [g for g in raw if isinstance(g, dict)]


def _parse_status_reason_gpu_ids(status_reason: str) -> list[int]:
    if not status_reason:
        return []
    m = _STATUS_GPU_RE.search(status_reason)
    if not m:
        return []
    return sorted({int(tok.strip()) for tok in m.group(1).split(",") if tok.strip().isdigit()})


def select_task_gpu_ids(
    metrics_rows: Sequence[dict[str, Any]] | None = None,
    resource_samples: Sequence[dict[str, Any]] | None = None,
    *,
    world_size: int | None = None,
    status_reason: str = "",
    explicit_gpu_ids: Sequence[int] | None = None,
) -> list[int]:
    """Identify ONLY the physical GPU IDs occupied by this training task.

    Priority:
      1. `explicit_gpu_ids` (confirmed allocation, filtered to observed GPUs)
      2. GPU list parsed from `status_reason` (e.g. `已分配 GPU [4, 5, 6, 7]`)
      3. Heuristic fallback: prefers active GPUs with zero foreign PIDs; if fewer than `world_size`,
         includes own active cards that had explicit `foreign_pids == 0` on other active samples
         (transient foreign overlap on our card), while never adding idle or pure-foreign GPUs.
    """
    m_rows = metrics_rows or ()
    r_samples = resource_samples or ()

    stats: dict[int, dict[str, Any]] = {}

    def _slot(gid: int) -> dict[str, Any]:
        return stats.setdefault(
            gid,
            {
                "max_foreign_pids": 0.0,
                "max_mem_used_mb": 0.0,
                "max_util": 0.0,
                "has_own_active": False,
                "has_invalid_foreign": False,
                "res_mem": [],
                "res_util": [],
                "met_mem": [],
                "met_util": [],
            },
        )

    for s in r_samples:
        for g in _gpu_list(s):
            gid = _as_gpu_id(g.get("id"))
            if gid is None:
                continue
            st = _slot(gid)
            raw_fp = g.get("foreign_pids")
            fp = float(raw_fp) if _is_finite(raw_fp) else None
            if fp is not None and fp >= 0.0:
                st["max_foreign_pids"] = max(st["max_foreign_pids"], fp)
            elif "foreign_pids" in g and raw_fp is not None:
                st["has_invalid_foreign"] = True
            mv_s: float | None = None
            uv_s: float | None = None
            if _is_finite(g.get("mem_used_mb")):
                mv_s = float(g["mem_used_mb"])
                st["max_mem_used_mb"] = max(st["max_mem_used_mb"], mv_s)
                st["res_mem"].append(mv_s)
            if _is_finite(g.get("util")):
                uv_s = float(g["util"])
                st["max_util"] = max(st["max_util"], uv_s)
                st["res_util"].append(uv_s)
            if fp == 0.0 and ((mv_s is not None and mv_s >= 1024.0) or (uv_s is not None and uv_s > 1.0)):
                st["has_own_active"] = True

    for r in m_rows:
        if not isinstance(r, dict):
            continue
        for g in _gpu_list(r.get("resources")):
            gid = _as_gpu_id(g.get("id"))
            if gid is None:
                continue
            st = _slot(gid)
            raw_fp_m = g.get("foreign_pids_max")
            fp_m = float(raw_fp_m) if _is_finite(raw_fp_m) else None
            if fp_m is not None and fp_m >= 0.0:
                st["max_foreign_pids"] = max(st["max_foreign_pids"], fp_m)
            elif "foreign_pids_max" in g and raw_fp_m is not None:
                st["has_invalid_foreign"] = True
            row_mem_max = 0.0
            for mk in ("mem_used_mb_max", "mem_used_mb_mean"):
                if _is_finite(g.get(mk)):
                    mv = float(g[mk])
                    row_mem_max = max(row_mem_max, mv)
                    st["max_mem_used_mb"] = max(st["max_mem_used_mb"], mv)
            if _is_finite(g.get("mem_used_mb_mean")):
                st["met_mem"].append(float(g["mem_used_mb_mean"]))
            row_util_max = 0.0
            for uk in ("util_max", "util_mean"):
                if _is_finite(g.get(uk)):
                    uv = float(g[uk])
                    row_util_max = max(row_util_max, uv)
                    st["max_util"] = max(st["max_util"], uv)
            if _is_finite(g.get("util_mean")):
                st["met_util"].append(float(g["util_mean"]))
            if fp_m == 0.0 and (row_mem_max >= 1024.0 or row_util_max > 1.0):
                st["has_own_active"] = True

    observed = set(stats.keys())
    if not observed:
        return []

    # Priority 1: explicit confirmed allocation
    if explicit_gpu_ids is not None:
        matched = sorted({gid for x in explicit_gpu_ids if (gid := _as_gpu_id(x)) is not None and gid in observed})
        if matched:
            return matched

    # Priority 2: GPU list embedded in status_reason (e.g. lab_guard)
    parsed_reason = [gid for gid in _parse_status_reason_gpu_ids(status_reason) if gid in observed]
    if parsed_reason:
        return parsed_reason

    eff_ws: int | None = None
    if _is_finite(world_size):
        ws_val = _safe_int(world_size, 0)
        if ws_val > 0:
            eff_ws = ws_val
    if eff_ws is None:
        for r in reversed(m_rows):
            if isinstance(r, dict) and _is_finite(r.get("world_size")):
                ws_val = _safe_int(r["world_size"], 0)
                if ws_val > 0:
                    eff_ws = ws_val
                    break

    def _is_active(gid: int) -> bool:
        st = stats[gid]
        return st["max_mem_used_mb"] >= 1024.0 or st["max_util"] > 1.0

    def _gpu_score(gid: int) -> tuple[bool, float, int]:
        st = stats[gid]
        mem_vals = st["res_mem"] or st["met_mem"]
        util_vals = st["res_util"] or st["met_util"]
        mean_mem = (sum(mem_vals) / len(mem_vals)) if mem_vals else 0.0
        mean_util = (sum(util_vals) / len(util_vals)) if util_vals else 0.0
        return (
            st["max_mem_used_mb"] >= 1024.0,
            mean_mem + 20.0 * mean_util,
            -gid,
        )

    # Priority 3: heuristic fallback. Prefer active GPUs with zero foreign PIDs; if fewer than
    # world_size, allow cards that were active with explicit foreign_pids == 0 on other samples
    # (our own card transiently shared by another user), never pure-foreign or idle cards.
    strict_own = [
        g
        for g in observed
        if stats[g]["max_foreign_pids"] == 0.0 and not stats[g]["has_invalid_foreign"] and _is_active(g)
    ]
    shared_own = [
        g
        for g in observed
        if (stats[g]["max_foreign_pids"] > 0.0 or stats[g]["has_invalid_foreign"]) and stats[g]["has_own_active"]
    ]
    if not strict_own and not shared_own:
        return []

    ranked_strict = sorted(strict_own, key=_gpu_score, reverse=True)
    ranked_shared = sorted(shared_own, key=_gpu_score, reverse=True)
    if eff_ws is not None:
        chosen = ranked_strict[:eff_ws]
        if len(chosen) < eff_ws:
            chosen.extend(ranked_shared[: eff_ws - len(chosen)])
        return sorted(chosen)
    return sorted(ranked_strict + ranked_shared)


def _compute_gpu_summary(
    task_gpu_ids: Sequence[int],
    metrics_rows: Sequence[dict[str, Any]],
    resource_samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    empty = {
        "gpu_ids": [],
        "gpu_util_mean": None,
        "gpu_util_max": None,
        "gpu_mem_used_gb": None,
        "gpu_mem_total_gb": None,
        "gpu_power_w_mean": None,
        "gpu_temp_c_max": None,
    }
    if not task_gpu_ids:
        return empty
    wanted = set(task_gpu_ids)

    # Prefer recent 10s resource samples (last 6 samples ~ 60s to smooth rollout/update sawtooth)
    matched_samples: list[list[dict[str, Any]]] = []
    for s in resource_samples:
        gs = [g for g in _gpu_list(s) if _as_gpu_id(g.get("id")) in wanted]
        if gs:
            matched_samples.append(gs)

    if matched_samples:
        recent = matched_samples[-6:]
        latest = matched_samples[-1]
        utils = [float(g["util"]) for gs in recent for g in gs if _is_finite(g.get("util"))]
        powers = [float(g["power_w"]) for gs in recent for g in gs if _is_finite(g.get("power_w"))]
        temps = [float(g["temp_c"]) for gs in recent for g in gs if _is_finite(g.get("temp_c"))]
        mem_used = [float(g["mem_used_mb"]) / 1024.0 for g in latest if _is_finite(g.get("mem_used_mb"))]
        mem_tot = [float(g["mem_total_mb"]) / 1024.0 for g in latest if _is_finite(g.get("mem_total_mb"))]
        return {
            "gpu_ids": list(task_gpu_ids),
            "gpu_util_mean": round(sum(utils) / len(utils), 1) if utils else None,
            "gpu_util_max": round(max(utils), 1) if utils else None,
            "gpu_mem_used_gb": round(sum(mem_used) / len(mem_used), 2) if mem_used else None,
            "gpu_mem_total_gb": round(sum(mem_tot) / len(mem_tot), 2) if mem_tot else None,
            "gpu_power_w_mean": round(sum(powers) / len(powers), 1) if powers else None,
            "gpu_temp_c_max": round(max(temps), 1) if temps else None,
        }

    # Fallback to latest metrics row containing resources.gpus
    for r in reversed(metrics_rows):
        res = r.get("resources") if isinstance(r, dict) else None
        gs = [g for g in _gpu_list(res) if _as_gpu_id(g.get("id")) in wanted]
        if not gs:
            continue
        u_mean = [float(g["util_mean"]) for g in gs if _is_finite(g.get("util_mean"))]
        u_max = [float(g["util_max"]) for g in gs if _is_finite(g.get("util_max"))]
        m_used = [
            float(g["mem_used_mb_max"] if _is_finite(g.get("mem_used_mb_max")) else g["mem_used_mb_mean"]) / 1024.0
            for g in gs
            if _is_finite(g.get("mem_used_mb_max")) or _is_finite(g.get("mem_used_mb_mean"))
        ]
        m_tot = [
            float(g["mem_total_mb_mean"] if _is_finite(g.get("mem_total_mb_mean")) else g["mem_total_mb_max"]) / 1024.0
            for g in gs
            if _is_finite(g.get("mem_total_mb_mean")) or _is_finite(g.get("mem_total_mb_max"))
        ]
        p_mean = [float(g["power_w_mean"]) for g in gs if _is_finite(g.get("power_w_mean"))]
        t_max = [float(g["temp_c_max"]) for g in gs if _is_finite(g.get("temp_c_max"))]
        return {
            "gpu_ids": list(task_gpu_ids),
            "gpu_util_mean": round(sum(u_mean) / len(u_mean), 1) if u_mean else None,
            "gpu_util_max": round(max(u_max), 1) if u_max else None,
            "gpu_mem_used_gb": round(sum(m_used) / len(m_used), 2) if m_used else None,
            "gpu_mem_total_gb": round(sum(m_tot) / len(m_tot), 2) if m_tot else None,
            "gpu_power_w_mean": round(sum(p_mean) / len(p_mean), 1) if p_mean else None,
            "gpu_temp_c_max": round(max(t_max), 1) if t_max else None,
        }
    return empty


def read_log_tail(log_path: Path, max_lines: int = 60) -> str:
    if not log_path.exists():
        return "(train.log not created yet)"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:]) if lines else "(train.log is empty)"


def _svg_line_chart(
    title: str,
    xs: Sequence[float],
    series: Sequence[tuple[str, Sequence[float | None], str]],
    *,
    y_min: float | None = None,
    y_max: float | None = None,
    target_y: float | None = None,
    target_label: str = "",
    ref_lines: Sequence[tuple[float, str, str]] = (),
    x_prefix: str = "iter ",
    val_fmt: str = ".3f",
    unit: str = "",
    card_attr: str = "",
    empty_text: str = "Waiting for training iterations...",
    hint: str = "",
    help_key: str = "",
    width: int = 560,
    height: int = 220,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 52, 16, 20, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    help_html = _help_dot(help_key) if help_key else ""
    hint_html = f'<div class="chart-hint">{html.escape(hint)}</div>' if hint else ""

    all_refs: list[tuple[float, str, str]] = []
    if target_y is not None and _is_finite(target_y):
        all_refs.append((float(target_y), target_label or f"target {target_y}", "#22c55e"))
    for ry, rlbl, rcol in ref_lines:
        if _is_finite(ry):
            all_refs.append((float(ry), rlbl, rcol))

    finite_xs = [float(x) for x in xs if _is_finite(x)]
    all_ys = [float(v) for _, ys, _ in series for x, v in zip(xs, ys) if _is_finite(x) and _is_finite(v)]
    if all_ys:
        for ry, _, _ in all_refs:
            all_ys.append(ry)
    if not finite_xs or not all_ys:
        return (
            f'<div class="card"{card_attr}><div class="card-hd"><span class="card-title-row"><h3>{html.escape(title)}</h3>{help_html}</span></div>'
            f'{hint_html}<div class="empty">{html.escape(empty_text)}</div></div>'
        )

    lo = min(all_ys) if y_min is None else y_min
    hi = max(all_ys) if y_max is None else y_max
    if hi <= lo:
        hi = lo + 1.0
    y_span = hi - lo
    if not math.isfinite(y_span) or y_span <= 0.0:
        return (
            f'<div class="card"{card_attr}><h3>{html.escape(title)}</h3>'
            f'<div class="empty">{html.escape(empty_text)}</div></div>'
        )
    margin = y_span * 0.08
    if y_min is None:
        lo -= margin
    if y_max is None:
        hi += margin
    y_span = hi - lo
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(y_span) and y_span > 0.0):
        return (
            f'<div class="card"{card_attr}><h3>{html.escape(title)}</h3>'
            f'<div class="empty">{html.escape(empty_text)}</div></div>'
        )

    x_lo, x_hi = min(finite_xs), max(finite_xs)
    is_single_x = x_hi <= x_lo
    if is_single_x:
        x_hi = x_lo + 1.0
    x_span = x_hi - x_lo
    if not math.isfinite(x_span) or x_span <= 0.0:
        return (
            f'<div class="card"{card_attr}><h3>{html.escape(title)}</h3>'
            f'<div class="empty">{html.escape(empty_text)}</div></div>'
        )

    def px(x: float) -> float:
        if is_single_x:
            return pad_l + 0.5 * plot_w
        return pad_l + (x - x_lo) / x_span * plot_w

    def py(y: float) -> float:
        clamped = min(max(y, lo), hi)
        return pad_t + (1.0 - (clamped - lo) / y_span) * plot_h

    grid_svg: list[str] = []
    for k in range(5):
        frac = k / 4.0
        yv = lo + y_span * (1.0 - frac)
        gy = pad_t + frac * plot_h
        grid_svg.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
            f'stroke="#2a3140" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{gy + 4:.1f}" text-anchor="end" '
            f'fill="#9aa4b2" font-size="10">{yv:.2f}{html.escape(unit)}</text>'
        )

    if is_single_x:
        x_ticks: tuple[float, ...] = (x_lo,)
    else:
        raw_ticks = (x_lo, x_lo + x_span * 0.5, x_hi)
        dedup_ticks: list[float] = []
        seen_lbl: set[int] = set()
        for xv in raw_ticks:
            iv = int(round(xv))
            if iv not in seen_lbl:
                seen_lbl.add(iv)
                dedup_ticks.append(xv)
        x_ticks = tuple(dedup_ticks) if dedup_ticks else (x_lo,)
    for ti, xv in enumerate(x_ticks):
        gx = px(xv)
        anchor = "middle" if len(x_ticks) == 1 else ("start" if ti == 0 else ("end" if ti == len(x_ticks) - 1 else "middle"))
        grid_svg.append(
            f'<text x="{gx:.1f}" y="{height - 8}" text-anchor="{anchor}" '
            f'fill="#9aa4b2" font-size="10">{html.escape(x_prefix)}{int(round(xv))}</text>'
        )

    target_parts: list[str] = []
    placed_right_ys: list[float] = []
    for ry, rlbl, rcol in all_refs:
        if lo <= ry <= hi:
            ty = py(ry)
            lbl = html.escape(rlbl)
            # Optional placement hint: leading "below:" places label cleanly beneath the dashed line
            below = False
            if rlbl.startswith("below:"):
                below = True
                lbl = html.escape(rlbl[len("below:") :])
            text_y = ty + 11.0 if (below or ty < pad_t + 14.0) else ty - 4.0
            tx = width - pad_r - 4
            t_anchor = "end"
            if any(abs(text_y - prev_y) < 12.0 for prev_y in placed_right_ys):
                alt_y = ty + 11.0 if text_y < ty else ty - 4.0
                if all(abs(alt_y - prev_y) >= 12.0 for prev_y in placed_right_ys) and (pad_t + 10.0 <= alt_y <= height - pad_b + 2.0):
                    text_y = alt_y
                    placed_right_ys.append(text_y)
                else:
                    tx = pad_l + 4
                    t_anchor = "start"
            else:
                placed_right_ys.append(text_y)
            target_parts.append(
                f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" '
                f'stroke="{rcol}" stroke-width="1.2" stroke-dasharray="5,4"/>'
                f'<text x="{tx}" y="{text_y:.1f}" text-anchor="{t_anchor}" '
                f'fill="{rcol}" font-size="10">{lbl}</text>'
            )
    target_svg = "".join(target_parts)

    paths_svg: list[str] = []
    legend_parts: list[str] = []
    for name, ys, color in series:
        valid_pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if _is_finite(x) and _is_finite(y)]
        pts = [f"{px(x):.1f},{py(y):.1f}" for x, y in valid_pairs]
        if len(pts) == 1:
            cx, cy = pts[0].split(",")
            paths_svg.append(f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{color}"/>')
        elif len(pts) > 1:
            paths_svg.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                f'stroke-linejoin="round" points="{" ".join(pts)}"/>'
            )
            if len(pts) <= 24:
                for pt in pts:
                    cx, cy = pt.split(",")
                    paths_svg.append(f'<circle cx="{cx}" cy="{cy}" r="2.8" fill="{color}"/>')
            else:
                lx, ly = pts[-1].split(",")
                paths_svg.append(f'<circle cx="{lx}" cy="{ly}" r="3" fill="{color}"/>')
        last_val = f"{valid_pairs[-1][1]:{val_fmt}}{unit}" if valid_pairs else "-"
        legend_parts.append(
            f'<span class="leg"><i style="background:{color}"></i>'
            f'{html.escape(name)}: <b>{html.escape(last_val)}</b></span>'
        )

    svg = (
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(title)}">'
        f'{"".join(grid_svg)}{target_svg}{"".join(paths_svg)}</svg>'
    )
    return (
        f'<div class="card"{card_attr}><div class="card-hd"><span class="card-title-row"><h3>{html.escape(title)}</h3>{help_html}</span>'
        f'<div class="legend">{"".join(legend_parts)}</div></div>{hint_html}{svg}</div>'
    )


def _svg_gpu_waveform(
    samples: Sequence[dict[str, Any]],
    task_gpu_ids: Sequence[int],
    *,
    max_points: int = 180,
) -> str:
    wanted = set(task_gpu_ids)
    filtered: list[tuple[float, dict[int, float]]] = []
    for s in samples:
        if not isinstance(s, dict) or not _is_finite(s.get("t")):
            continue
        gpu_map: dict[int, float] = {}
        for g in _gpu_list(s):
            gid = _as_gpu_id(g.get("id"))
            if gid in wanted and _is_finite(g.get("util")):
                gpu_map[gid] = float(g["util"])
        if gpu_map:
            filtered.append((float(s["t"]), gpu_map))
    if not filtered:
        return ""
    filtered = filtered[-max_points:]

    width, height = 920, 220
    pad_l, pad_r, pad_t, pad_b = 48, 18, 18, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    ts = [t for t, _ in filtered]
    t_lo, t_hi = ts[0], ts[-1]
    if t_hi <= t_lo:
        t_hi = t_lo + 1.0

    def px(t: float) -> float:
        return pad_l + (t - t_lo) / (t_hi - t_lo) * plot_w

    def py(y: float) -> float:
        clamped = min(max(y, 0.0), 100.0)
        return pad_t + (1.0 - clamped / 100.0) * plot_h

    grid_svg: list[str] = []
    for pct in (100, 75, 50, 25, 0):
        gy = py(float(pct))
        grid_svg.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
            f'stroke="#2a3140" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{gy + 4:.1f}" text-anchor="end" '
            f'fill="#9aa4b2" font-size="10">{pct}%</text>'
        )

    n_pts = len(ts)
    if n_pts == 1:
        tick_idxs = [0]
    else:
        n_ticks = min(5, n_pts)
        tick_idxs = sorted({int(round(i * (n_pts - 1) / (n_ticks - 1))) for i in range(n_ticks)})
    for idx in tick_idxs:
        tv = ts[idx]
        gx = px(tv)
        anchor = "start" if idx == 0 else ("end" if idx == n_pts - 1 else "middle")
        grid_svg.append(
            f'<text x="{gx:.1f}" y="{height - 8}" text-anchor="{anchor}" '
            f'fill="#9aa4b2" font-size="10">{html.escape(_format_hms_cn(tv))}</text>'
        )

    paths_svg: list[str] = []
    legend_parts: list[str] = []
    for idx, gid in enumerate(task_gpu_ids):
        color = _GPU_COLORS[idx % len(_GPU_COLORS)]
        pairs = [(t, gm[gid]) for t, gm in filtered if gid in gm]
        pts = [f"{px(t):.1f},{py(u):.1f}" for t, u in pairs]
        if len(pts) == 1:
            cx, cy = pts[0].split(",")
            paths_svg.append(f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{color}"/>')
        elif len(pts) > 1:
            paths_svg.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="1.8" '
                f'stroke-linejoin="round" points="{" ".join(pts)}"/>'
            )
            lx, ly = pts[-1].split(",")
            paths_svg.append(f'<circle cx="{lx}" cy="{ly}" r="3" fill="{color}"/>')
        last_u = f"{pairs[-1][1]:.0f}%" if pairs else "-"
        legend_parts.append(
            f'<span class="leg"><i style="background:{color}"></i>'
            f'GPU {gid}: <b>{last_u}</b></span>'
        )

    span_min = max(0.0, (ts[-1] - ts[0]) / 60.0)
    subtitle = f"10s GPU Utilization Waveform (last {len(filtered)} samples · {span_min:.1f} min, CST)"
    svg = (
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(subtitle)}">'
        f'{"".join(grid_svg)}{"".join(paths_svg)}</svg>'
    )
    return (
        f'<div class="card gpu-wave-card"><div class="card-hd">'
        f'<h3>{html.escape(subtitle)}</h3>'
        f'<div class="legend">{"".join(legend_parts)}</div></div>{svg}</div>'
    )


def _render_gpu_monitor_section(
    run_name: str,
    task_gpu_ids: Sequence[int],
    metrics_rows: Sequence[dict[str, Any]],
    resource_samples: Sequence[dict[str, Any]],
    *,
    show_standalone_link: bool = True,
) -> str:
    if not task_gpu_ids:
        return ""
    wanted = set(task_gpu_ids)

    # Collect per-GPU recent 10s samples and latest metrics fallback
    per_gpu_res: dict[int, list[dict[str, Any]]] = {gid: [] for gid in task_gpu_ids}
    for s in resource_samples[-180:]:
        for g in _gpu_list(s):
            gid = _as_gpu_id(g.get("id"))
            if gid in per_gpu_res:
                per_gpu_res[gid].append(g)

    latest_met_gpu: dict[int, dict[str, Any]] = {}
    for r in reversed(metrics_rows):
        res = r.get("resources") if isinstance(r, dict) else None
        for g in _gpu_list(res):
            gid = _as_gpu_id(g.get("id"))
            if gid in wanted and gid not in latest_met_gpu:
                latest_met_gpu[gid] = g
        if len(latest_met_gpu) == len(wanted):
            break

    # Host stats (latest finite from resource_samples, else latest metrics_rows.resources)
    host_cpu: float | None = None
    host_rss: float | None = None
    host_disk: float | None = None
    for s in reversed(resource_samples):
        if not isinstance(s, dict):
            continue
        if host_cpu is None and _is_finite(s.get("cpu_pct")):
            host_cpu = float(s["cpu_pct"])
        if host_rss is None and _is_finite(s.get("rss_gb")):
            host_rss = float(s["rss_gb"])
        if host_disk is None and _is_finite(s.get("disk_free_gb")):
            host_disk = float(s["disk_free_gb"])
        if host_cpu is not None and host_rss is not None and host_disk is not None:
            break
    if host_cpu is None or host_rss is None or host_disk is None:
        for r in reversed(metrics_rows):
            res = r.get("resources") if isinstance(r, dict) else None
            if not isinstance(res, dict):
                continue
            if host_cpu is None and _is_finite(res.get("cpu_pct_mean")):
                host_cpu = float(res["cpu_pct_mean"])
            if host_rss is None and _is_finite(res.get("rss_gb_max")):
                host_rss = float(res["rss_gb_max"])
            if host_disk is None and _is_finite(res.get("disk_free_gb_min")):
                host_disk = float(res["disk_free_gb_min"])
            break

    host_bits: list[str] = []
    if host_cpu is not None:
        host_bits.append(f"CPU <b>{host_cpu:.0f}%</b>")
    if host_rss is not None:
        host_bits.append(f"RSS <b>{host_rss:.2f} GB</b>")
    if host_disk is not None:
        host_bits.append(f"Disk Free <b>{host_disk:.1f} GB</b>")
    host_html = f'<div class="gpu-host">{" · ".join(host_bits)}</div>' if host_bits else ""

    gpu_cards: list[str] = []
    for idx, gid in enumerate(task_gpu_ids):
        color = _GPU_COLORS[idx % len(_GPU_COLORS)]
        gs = per_gpu_res[gid]
        mg = latest_met_gpu.get(gid)

        util_latest: float | None = None
        util_mean: float | None = None
        util_peak: float | None = None
        mem_used_gb: float | None = None
        mem_tot_gb: float | None = None
        power_latest: float | None = None
        power_peak: float | None = None
        temp_latest: float | None = None
        foreign_pids: int = 0

        if gs:
            recent = gs[-18:]
            u_vals = [float(x["util"]) for x in recent if _is_finite(x.get("util"))]
            p_vals = [float(x["power_w"]) for x in recent if _is_finite(x.get("power_w"))]
            t_vals = [float(x["temp_c"]) for x in recent if _is_finite(x.get("temp_c"))]
            m_used_vals = [float(x["mem_used_mb"]) / 1024.0 for x in gs[-6:] if _is_finite(x.get("mem_used_mb"))]
            m_tot_vals = [float(x["mem_total_mb"]) / 1024.0 for x in gs[-6:] if _is_finite(x.get("mem_total_mb"))]
            fp_vals = [int(float(x["foreign_pids"])) for x in gs[-3:] if _is_finite(x.get("foreign_pids"))]
            if u_vals:
                util_latest = u_vals[-1]
                util_mean = sum(u_vals) / len(u_vals)
                util_peak = max(u_vals)
            if m_used_vals:
                mem_used_gb = m_used_vals[-1]
            if m_tot_vals:
                mem_tot_gb = m_tot_vals[-1]
            if p_vals:
                power_latest = p_vals[-1]
                power_peak = max(p_vals)
            if t_vals:
                temp_latest = t_vals[-1]
            if fp_vals:
                foreign_pids = max(fp_vals)
        elif mg:
            if _is_finite(mg.get("util_mean")):
                util_latest = float(mg["util_mean"])
                util_mean = util_latest
            if _is_finite(mg.get("util_max")):
                util_peak = float(mg["util_max"])
            if _is_finite(mg.get("mem_used_mb_max")):
                mem_used_gb = float(mg["mem_used_mb_max"]) / 1024.0
            elif _is_finite(mg.get("mem_used_mb_mean")):
                mem_used_gb = float(mg["mem_used_mb_mean"]) / 1024.0
            if _is_finite(mg.get("mem_total_mb_mean")):
                mem_tot_gb = float(mg["mem_total_mb_mean"]) / 1024.0
            if _is_finite(mg.get("power_w_mean")):
                power_latest = float(mg["power_w_mean"])
            if _is_finite(mg.get("power_w_max")):
                power_peak = float(mg["power_w_max"])
            if _is_finite(mg.get("temp_c_max")):
                temp_latest = float(mg["temp_c_max"])
            elif _is_finite(mg.get("temp_c_mean")):
                temp_latest = float(mg["temp_c_mean"])
            if _is_finite(mg.get("foreign_pids_max")):
                foreign_pids = int(float(mg["foreign_pids_max"]))

        u_pct = min(max(util_latest or 0.0, 0.0), 100.0)
        u_str = f"{util_latest:.0f}%" if util_latest is not None else "-"
        u_sub_parts = []
        if util_mean is not None:
            u_sub_parts.append(f"avg {util_mean:.0f}%")
        if util_peak is not None:
            u_sub_parts.append(f"peak {util_peak:.0f}%")
        u_sub = " · ".join(u_sub_parts) if u_sub_parts else "-"

        if mem_used_gb is not None and mem_tot_gb and mem_tot_gb > 0:
            vram_pct = min(max(mem_used_gb / mem_tot_gb * 100.0, 0.0), 100.0)
            vram_str = f"{mem_used_gb:.1f} / {mem_tot_gb:.1f} GB ({vram_pct:.1f}%)"
        elif mem_used_gb is not None:
            vram_pct = 0.0
            vram_str = f"{mem_used_gb:.1f} GB"
        else:
            vram_pct = 0.0
            vram_str = "-"
        vram_bar_color = "#ef4444" if vram_pct >= 90.0 else ("#f59e0b" if vram_pct >= 75.0 else "#a78bfa")

        if power_latest is not None and power_peak is not None:
            pwr_str = f"{power_latest:.0f}W (peak {power_peak:.0f}W)"
        elif power_latest is not None:
            pwr_str = f"{power_latest:.0f}W"
        else:
            pwr_str = "-"

        if temp_latest is not None:
            temp_cls = "gpu-temp-hot" if temp_latest >= 82.0 else ("gpu-temp-warm" if temp_latest >= 72.0 else "")
            temp_str = f'<span class="{temp_cls}">{temp_latest:.0f}°C</span>'
        else:
            temp_str = "-"

        warn_pill = (
            f'<span class="gpu-pill-warn">外来进程 {foreign_pids}</span>'
            if foreign_pids > 0
            else ""
        )
        gpu_cards.append(
            f'<div class="gpu-card" data-gpu-id="{gid}" style="border-top-color:{color}">'
            f'<div class="gpu-card-hd">'
            f'<span class="gpu-name"><i class="gpu-dot" style="background:{color}"></i>GPU {gid}</span>'
            f'<span class="gpu-hd-right">{warn_pill}<span class="gpu-util-val">{u_str}</span></span>'
            f'</div>'
            f'<div class="gpu-metric-row"><span>Util</span><span class="gpu-muted">{html.escape(u_sub)}</span></div>'
            f'<div class="gpu-bar"><div class="gpu-bar-fill" style="width:{u_pct:.1f}%;background:{color}"></div></div>'
            f'<div class="gpu-metric-row"><span>VRAM</span><span class="gpu-muted">{html.escape(vram_str)}</span></div>'
            f'<div class="gpu-bar"><div class="gpu-bar-fill" style="width:{vram_pct:.1f}%;background:{vram_bar_color}"></div></div>'
            f'<div class="gpu-foot"><span>Power <b>{html.escape(pwr_str)}</b></span><span>Temp <b>{temp_str}</b></span></div>'
            f'</div>'
        )

    wave_html = _svg_gpu_waveform(resource_samples, task_gpu_ids)

    # Per-iteration GPU trends from metrics_rows["resources"] (occupied GPUs ONLY)
    iter_xs: list[float] = []
    it_u_mean: list[float | None] = []
    it_u_max: list[float | None] = []
    it_m_mean: list[float | None] = []
    it_m_max: list[float | None] = []
    it_p_mean: list[float | None] = []
    it_p_max: list[float | None] = []
    it_t_mean: list[float | None] = []
    it_t_max: list[float | None] = []
    for idx, r in enumerate(metrics_rows):
        res = r.get("resources") if isinstance(r, dict) else None
        gs = [g for g in _gpu_list(res) if _as_gpu_id(g.get("id")) in wanted]
        if not gs:
            continue
        iter_xs.append(float(r["iteration"]) if _is_finite(r.get("iteration")) else float(idx + 1))
        um = [float(g["util_mean"]) for g in gs if _is_finite(g.get("util_mean"))]
        ux = [float(g["util_max"]) for g in gs if _is_finite(g.get("util_max"))]
        mm = [float(g["mem_used_mb_mean"]) / 1024.0 for g in gs if _is_finite(g.get("mem_used_mb_mean"))]
        mx = [float(g["mem_used_mb_max"]) / 1024.0 for g in gs if _is_finite(g.get("mem_used_mb_max"))]
        pm = [float(g["power_w_mean"]) for g in gs if _is_finite(g.get("power_w_mean"))]
        px_v = [float(g["power_w_max"]) for g in gs if _is_finite(g.get("power_w_max"))]
        tm = [float(g["temp_c_mean"]) for g in gs if _is_finite(g.get("temp_c_mean"))]
        tx = [float(g["temp_c_max"]) for g in gs if _is_finite(g.get("temp_c_max"))]
        it_u_mean.append(sum(um) / len(um) if um else None)
        it_u_max.append(max(ux) if ux else None)
        it_m_mean.append(sum(mm) / len(mm) if mm else None)
        it_m_max.append(max(mx) if mx else None)
        it_p_mean.append(sum(pm) / len(pm) if pm else None)
        it_p_max.append(max(px_v) if px_v else None)
        it_t_mean.append(sum(tm) / len(tm) if tm else None)
        it_t_max.append(max(tx) if tx else None)

    iter_charts: list[str] = []
    if iter_xs:
        iter_charts = [
            _svg_line_chart(
                "Occupied GPU Utilization per Iteration (%)",
                iter_xs,
                [("mean %", it_u_mean, "#38bdf8"), ("peak %", it_u_max, "#4ade80")],
                y_min=0.0,
                y_max=100.0,
                unit="%",
            ),
            _svg_line_chart(
                "Occupied GPU VRAM per Iteration (GB)",
                iter_xs,
                [("mean GB", it_m_mean, "#a78bfa"), ("peak GB", it_m_max, "#f472b6")],
                y_min=0.0,
                unit=" GB",
            ),
            _svg_line_chart(
                "Occupied GPU Power per Iteration (W)",
                iter_xs,
                [("mean W", it_p_mean, "#fbbf24"), ("peak W", it_p_max, "#fb923c")],
                y_min=0.0,
                unit="W",
            ),
            _svg_line_chart(
                "Occupied GPU Temperature per Iteration (°C)",
                iter_xs,
                [("mean °C", it_t_mean, "#22d3ee"), ("peak °C", it_t_max, "#f87171")],
                y_min=0.0,
                unit="°C",
            ),
        ]
    iter_grid_html = f'<div class="gpu-iter-grid">{"".join(iter_charts)}</div>' if iter_charts else ""

    gpu_list_label = ", ".join(f"#{gid}" for gid in task_gpu_ids)
    quoted_run = urllib.parse.quote(run_name, safe="")
    gpu_path = f"/runs/{quoted_run}/gpu.html" if run_name.endswith(".gpu") else f"/runs/{quoted_run}.gpu.html"
    standalone_btn = (
        f'<a class="gpu-open-link" href="{html.escape(gpu_path)}" '
        f'onclick="location.href=this.getAttribute(\'href\')+location.search;return false;">独立 GPU 实时页 &rarr;</a>'
        if show_standalone_link
        else ""
    )

    return (
        f'<section id="gpu-monitor-section" class="gpu-section">'
        f'<div class="gpu-sec-hd">'
        f'<div class="gpu-sec-title"><h2>Occupied GPU Monitor{_help_dot("gpu_monitor")}</h2>'
        f'<span class="cn-sec-sub">本任务占用显卡实时监控</span>'
        f'<span class="gpu-badge">{len(task_gpu_ids)} GPUs: {html.escape(gpu_list_label)}</span></div>'
        f'<div class="gpu-sec-right">{host_html}{standalone_btn}</div>'
        f'</div>'
        f'<div class="gpu-cards">{"".join(gpu_cards)}</div>'
        f'{wave_html}'
        f'{iter_grid_html}'
        f'</section>'
    )


def _read_small_json(path: Path) -> dict[str, Any] | None:
    """Bounded single-open JSON object loader resilient to oversize files and RecursionError."""
    try:
        with open(path, "rb") as f:
            raw = f.read(_MAX_EVAL_JSON_BYTES + 1)
        if len(raw) > _MAX_EVAL_JSON_BYTES:
            return None
        obj = json.loads(raw.decode("utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError, TypeError, RecursionError):
        return None


def _extract_mean(val: Any) -> float | None:
    if _is_finite(val):
        return float(val)
    if isinstance(val, dict) and _is_finite(val.get("mean")):
        return float(val["mean"])
    return None


def _parse_eval_step(name: str) -> int | None:
    m = _EVAL_STEP_RE.search(name or "")
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _is_pfsp_selfplay(rows: Sequence[dict[str, Any]]) -> bool:
    for r in rows:
        if not isinstance(r, dict):
            continue
        wr = r.get("pfsp_win_rates")
        if isinstance(wr, dict) and any(_is_finite(v) for v in wr.values()):
            return True
        exp = r.get("opponent_exposure")
        if isinstance(exp, dict) and len(exp) > 0 and _is_finite(r.get("completed_tables")):
            return True
    return False


def _extract_pfsp_series(
    rows: Sequence[dict[str, Any]],
) -> tuple[bool, list[float], list[float | None], list[float | None], list[float | None], float | None]:
    xs: list[float] = []
    init_pct: list[float | None] = []
    pool_min_pct: list[float | None] = []
    pool_mean_pct: list[float | None] = []
    latest_init_wr: float | None = None
    has_any = False

    for idx, r in enumerate(rows):
        if not isinstance(r, dict):
            continue
        wr = r.get("pfsp_win_rates")
        if not isinstance(wr, dict):
            continue
        vals = [float(v) for v in wr.values() if _is_finite(v)]
        if not vals:
            continue
        has_any = True
        xs.append(float(r["iteration"]) if _is_finite(r.get("iteration")) else float(idx + 1))
        iv = float(wr["init"]) if _is_finite(wr.get("init")) else None
        if iv is not None:
            latest_init_wr = iv
        init_pct.append(iv * 100.0 if iv is not None else None)
        pool_min_pct.append(min(vals) * 100.0)
        pool_mean_pct.append((sum(vals) / len(vals)) * 100.0)

    return has_any, xs, init_pct, pool_min_pct, pool_mean_pct, latest_init_wr


def _merge_r1_result(rec: dict[str, Any], key: str, obj: dict[str, Any]) -> None:
    mean_v = _extract_mean(obj.get("avg_placement"))
    if mean_v is None:
        return
    mapping = {
        "r1_T0_sample": "t0_s",
        "r1_T0_greedy": "t0_g",
        "r1_T1_sample": "t1_s",
        "r1_T1_greedy": "t1_g",
        "r1_T2_sample": "t2_s",
        "r1_T2_greedy": "t2_g",
        "r1_T3_sample": "t3_s",
        "r1_T3_greedy": "t3_g",
        "r1_T4_sample": "t4_s",
        "r1_T4_greedy": "t4_g",
        "r1_T5_sample": "t5_s",
        "r1_T5_greedy": "t5_g",
    }
    field = mapping.get(key)
    if field and rec.get(field) is None:
        rec[field] = mean_v
    if field:
        extra = rec.setdefault("r1_extra", {})
        slot = extra.setdefault(field, {})
        if slot.get("top1") is None and _is_finite(obj.get("top1")):
            slot["top1"] = float(obj["top1"])
        if slot.get("top4") is None and _is_finite(obj.get("top4")):
            slot["top4"] = float(obj["top4"])
        if slot.get("n") is None and _is_finite(obj.get("n")):
            slot["n"] = _safe_int(obj["n"])
    if rec.get("env_preset") is None and isinstance(obj.get("env_preset"), str) and obj.get("env_preset").strip():
        rec["env_preset"] = obj["env_preset"].strip()


def _merge_r2_into_bucket(bucket: dict[str, Any], obj: dict[str, Any]) -> None:
    if bucket.get("r2_dec") is None and _is_finite(obj.get("decision_accuracy")):
        bucket["r2_dec"] = float(obj["decision_accuracy"])
    groups = obj.get("groups")
    if isinstance(groups, dict):
        pm = groups.get("policy_map")
        if isinstance(pm, dict):
            if bucket.get("r2_pm") is None and _is_finite(pm.get("acc")):
                bucket["r2_pm"] = float(pm["acc"])
            if bucket.get("r2_pm_hits") is None and _is_finite(pm.get("correct")):
                bucket["r2_pm_hits"] = _safe_int(pm["correct"])
            if bucket.get("r2_pm_n") is None and _is_finite(pm.get("n")):
                bucket["r2_pm_n"] = _safe_int(pm["n"])
        elif bucket.get("r2_pm") is None and _is_finite(pm):
            bucket["r2_pm"] = float(pm)
        vr = groups.get("value_rank")
        if isinstance(vr, dict):
            if bucket.get("r2_vr") is None and _is_finite(vr.get("acc")):
                bucket["r2_vr"] = float(vr["acc"])
        elif bucket.get("r2_vr") is None and _is_finite(vr):
            bucket["r2_vr"] = float(vr)


def _merge_r2_mode(rec: dict[str, Any], mode: str, obj: dict[str, Any]) -> None:
    by_mode = rec.setdefault("_r2_by_mode", {})
    bucket = by_mode.setdefault(mode, {})
    _merge_r2_into_bucket(bucket, obj)


def _finalize_r2_mode(rec: dict[str, Any]) -> None:
    by_mode = rec.pop("_r2_by_mode", None)
    if not isinstance(by_mode, dict):
        return
    chosen: dict[str, Any] | None = None
    for mode in ("network", "lookahead"):
        cand = by_mode.get(mode)
        if isinstance(cand, dict) and any(cand.get(k) is not None for k in ("r2_dec", "r2_pm", "r2_vr")):
            chosen = cand
            break
    if chosen is not None:
        for k in ("r2_dec", "r2_pm", "r2_pm_hits", "r2_pm_n", "r2_vr"):
            if chosen.get(k) is not None:
                rec[k] = chosen[k]


def _merge_r3_result(rec: dict[str, Any], obj: dict[str, Any]) -> None:
    held = obj.get("held_out")
    if isinstance(held, dict):
        l575 = held.get("L-575")
        if isinstance(l575, dict):
            if rec.get("r3_vs_l575") is None and _is_finite(l575.get("candidate_minus_ref")):
                rec["r3_vs_l575"] = float(l575["candidate_minus_ref"])
            if rec.get("r3_cand_cons") is None and _is_finite(l575.get("candidate_conservative")):
                rec["r3_cand_cons"] = float(l575["candidate_conservative"])
    cand = obj.get("candidate")
    if isinstance(cand, dict) and rec.get("r3_cand_cons") is None and _is_finite(cand.get("conservative")):
        rec["r3_cand_cons"] = float(cand["conservative"])
    elif isinstance(cand, str) and isinstance(obj.get("ratings"), dict):
        c_rat = obj["ratings"].get(cand)
        if isinstance(c_rat, dict) and rec.get("r3_cand_cons") is None and _is_finite(c_rat.get("conservative")):
            rec["r3_cand_cons"] = float(c_rat["conservative"])


def load_eval_summaries(evals_dir: Path) -> list[dict[str, Any]]:
    """Load R1/R2/R3 eval milestones from either local `<evals>/<name>/summary.json`
    or flat VPS `<evals>/<name>__summary.json` (plus fallback `r1/r2/r3` JSONs)."""
    if not evals_dir.is_dir():
        return []

    records: dict[str, dict[str, Any]] = {}

    def _slot(name: str) -> dict[str, Any]:
        return records.setdefault(
            name,
            {
                "name": name,
                "step": _parse_eval_step(name),
                "status": "partial",
                "completed_count": 0,
                "total_subtasks": 0,
                "completed_keys": [],
                "pending_keys": [],
                "env_preset": None,
                "cfg_r1_tiers": None,
                "cfg_decoding": None,
                "cfg_r2": None,
                "cfg_has_r3": None,
                "r1_extra": {},
                "t0_s": None,
                "t0_g": None,
                "t1_s": None,
                "t1_g": None,
                "t2_s": None,
                "t2_g": None,
                "t3_s": None,
                "t3_g": None,
                "t4_s": None,
                "t4_g": None,
                "t5_s": None,
                "t5_g": None,
                "r2_dec": None,
                "r2_pm": None,
                "r2_pm_hits": None,
                "r2_pm_n": None,
                "r2_vr": None,
                "r3_vs_l575": None,
                "r3_cand_cons": None,
            },
        )

    def _apply_summary(name: str, data: dict[str, Any]) -> None:
        rec = _slot(name)
        st = str(data.get("status") or "").strip().lower()
        if st:
            rec["status"] = st
        cfg = data.get("config")
        if isinstance(cfg, dict):
            ep = cfg.get("env_preset")
            if rec.get("env_preset") is None and isinstance(ep, str) and ep.strip():
                rec["env_preset"] = ep.strip()
            if isinstance(cfg.get("r1_tiers"), list):
                rec["cfg_r1_tiers"] = [str(x).strip() for x in cfg["r1_tiers"] if str(x).strip()]
            if isinstance(cfg.get("decoding"), list):
                rec["cfg_decoding"] = [str(x).strip().lower() for x in cfg["decoding"] if str(x).strip()]
            if isinstance(cfg.get("r2"), list):
                rec["cfg_r2"] = [str(x).strip().lower() for x in cfg["r2"] if str(x).strip()]
            if "r3_pool" in cfg:
                r3p = cfg.get("r3_pool")
                rec["cfg_has_r3"] = bool(r3p) if isinstance(r3p, (dict, list)) else bool(r3p)
        comp = [str(x) for x in data.get("completed", [])] if isinstance(data.get("completed"), list) else []
        pend = [str(x) for x in data.get("pending", [])] if isinstance(data.get("pending"), list) else []
        if comp:
            rec["completed_keys"] = sorted(set(rec["completed_keys"]) | set(comp))
        if isinstance(data.get("pending"), list):
            rec["pending_keys"] = sorted(set(pend))
        rec["completed_count"] = max(rec["completed_count"], len(comp))
        rec["total_subtasks"] = max(rec["total_subtasks"], len(comp) + len(pend))
        res = data.get("results")
        if isinstance(res, dict):
            for k, v in res.items():
                if not isinstance(v, dict):
                    continue
                if k.startswith("r1_"):
                    _merge_r1_result(rec, k, v)
                elif k == "r2_network":
                    _merge_r2_mode(rec, "network", v)
                elif k == "r2_lookahead":
                    _merge_r2_mode(rec, "lookahead", v)
                elif k == "r3":
                    _merge_r3_result(rec, v)

    def _apply_individual(name: str, stem: str, data: dict[str, Any]) -> None:
        rec = _slot(name)
        if stem.startswith("r1_"):
            _merge_r1_result(rec, stem, data)
        elif stem == "r2_network":
            _merge_r2_mode(rec, "network", data)
        elif stem == "r2_lookahead":
            _merge_r2_mode(rec, "lookahead", data)
        elif stem == "r3":
            _merge_r3_result(rec, data)

    try:
        entries = sorted(evals_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return []

    # Pass 1: summaries first (both subdir and flat)
    fallback_files: list[tuple[str, str, Path]] = []
    for entry in entries:
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            name = entry.name
            summ = _read_small_json(entry / "summary.json")
            if summ is not None:
                _apply_summary(str(summ.get("name") or name), summ)
            try:
                for sub in sorted(entry.iterdir(), key=lambda p: p.name):
                    if sub.name.startswith(".") or not sub.is_file() or sub.suffix != ".json":
                        continue
                    if sub.name in ("summary.json", "manifest.json"):
                        continue
                    fallback_files.append((name, sub.stem, sub))
            except OSError:
                continue
        elif entry.is_file() and entry.suffix == ".json" and "__" in entry.name:
            prefix, rest = entry.name.split("__", 1)
            if not prefix or rest == "manifest.json":
                continue
            if rest == "summary.json":
                summ = _read_small_json(entry)
                if summ is not None:
                    _apply_summary(str(summ.get("name") or prefix), summ)
            else:
                fallback_files.append((prefix, Path(rest).stem, entry))

    # Pass 2: individual r1/r2/r3 fallback JSONs fill missing fields (including exact Policy-Map hits/n)
    for name, stem, path in fallback_files:
        if not (stem.startswith("r1_") or stem.startswith("r2_") or stem == "r3"):
            continue
        data = _read_small_json(path)
        if data is not None:
            _apply_individual(name, stem, data)

    for rec in records.values():
        _finalize_r2_mode(rec)

    # Filter out empty shells that had no usable metrics at all (cover all supported R1/R2/R3 fields)
    metric_keys = (
        "t0_s",
        "t0_g",
        "t1_s",
        "t1_g",
        "t2_s",
        "t2_g",
        "t3_s",
        "t3_g",
        "t4_s",
        "t4_g",
        "t5_s",
        "t5_g",
        "r2_dec",
        "r2_pm",
        "r2_vr",
        "r3_vs_l575",
        "r3_cand_cons",
    )
    valid = [rec for rec in records.values() if any(rec.get(k) is not None for k in metric_keys)]
    valid.sort(key=lambda r: (r["step"] is None, r["step"] if r["step"] is not None else 0, r["name"]))
    return valid


def _extract_stage2c_library_telemetry(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Extract Stage 2C adaptive calibrated library time-series & latest KPIs from metrics rows."""
    xs: list[float] = []
    rung_ys: list[float | None] = []
    rung_used_ys: list[float | None] = []
    scale_pct_ys: list[float | None] = []
    inject_s_ys: list[float | None] = []
    total_inject_calls = 0
    total_inject_fail = 0
    recent_events: list[dict[str, Any]] = []
    last_2c: dict[str, Any] | None = None

    for idx, r in enumerate(rows, 1):
        if not isinstance(r, dict):
            continue
        has_rung = _is_finite(r.get("library_rung"))
        has_used = _is_finite(r.get("library_rung_used"))
        if not (has_rung or has_used):
            continue
        it = float(r["iteration"]) if _is_finite(r.get("iteration")) else float(idx)
        xs.append(it)
        rung_val = float(r["library_rung"]) if has_rung else float(r["library_rung_used"])
        used_val = float(r["library_rung_used"]) if has_used else rung_val
        rung_ys.append(rung_val)
        rung_used_ys.append(used_val)
        sr = r.get("library_scale_in_half_to_two_rate")
        sr_valid = float(sr) if (_is_finite(sr) and 0.0 <= float(sr) <= 1.0) else None
        scale_pct_ys.append(sr_valid * 100.0 if sr_valid is not None else None)
        inj_s = r.get("t_library_inject")
        inject_s_ys.append(float(inj_s) if (_is_finite(inj_s) and float(inj_s) >= 0.0) else None)
        if _is_finite(r.get("library_inject_calls")):
            total_inject_calls += max(0, int(round(float(r["library_inject_calls"]))))
        if _is_finite(r.get("library_inject_fail")):
            total_inject_fail += max(0, int(round(float(r["library_inject_fail"]))))
        evs = r.get("library_window_events")
        if isinstance(evs, list):
            for ev in evs:
                if (
                    isinstance(ev, dict)
                    and ev.get("changed") is True
                    and _is_finite(ev.get("old_rung"))
                    and _is_finite(ev.get("new_rung"))
                ):
                    recent_events.append(
                        {
                            "iter": int(round(it)),
                            "old_rung": float(ev["old_rung"]),
                            "new_rung": float(ev["new_rung"]),
                            "mean": float(ev["mean"]) if _is_finite(ev.get("mean")) else None,
                            "verdict": str(ev.get("verdict") or ""),
                        }
                    )
                    if len(recent_events) > 6:
                        del recent_events[:-6]
        last_2c = r

    if last_2c is None or not xs:
        return None

    latest_iter = int(round(xs[-1]))
    latest_rung = float(rung_ys[-1]) if rung_ys[-1] is not None else 2.0
    latest_rung_used = float(rung_used_ys[-1]) if rung_used_ys[-1] is not None else latest_rung
    raw_sr = last_2c.get("library_scale_in_half_to_two_rate")
    latest_scale_rate = float(raw_sr) if (_is_finite(raw_sr) and 0.0 <= float(raw_sr) <= 1.0) else None
    raw_inj_s = last_2c.get("t_library_inject")
    latest_inject_s = float(raw_inj_s) if (_is_finite(raw_inj_s) and float(raw_inj_s) >= 0.0) else None
    win_fill = max(0, _safe_int(last_2c.get("library_window_fill"), 0))
    win_tables = max(1, _safe_int(last_2c.get("library_window_tables"), 256))
    win_completed = max(0, _safe_int(last_2c.get("library_windows_completed"), 0))
    raw_dir = str(last_2c.get("library_streak_dir") or "hold").strip().lower()
    streak_dir = raw_dir if raw_dir in ("up", "down", "hold") else "hold"
    streak_cnt = max(0, _safe_int(last_2c.get("library_streak_count"), 0))
    last_mean = (
        float(last_2c["library_last_window_mean"])
        if _is_finite(last_2c.get("library_last_window_mean"))
        else None
    )
    raw_ci = last_2c.get("library_last_window_ci")
    last_ci = (
        (float(raw_ci[0]), float(raw_ci[1]))
        if isinstance(raw_ci, (list, tuple)) and len(raw_ci) == 2 and _is_finite(raw_ci[0]) and _is_finite(raw_ci[1])
        else None
    )
    return {
        "xs": xs,
        "latest_iter": latest_iter,
        "rung_ys": rung_ys,
        "rung_used_ys": rung_used_ys,
        "scale_pct_ys": scale_pct_ys,
        "inject_s_ys": inject_s_ys,
        "latest_rung": latest_rung,
        "latest_rung_used": latest_rung_used,
        "win_fill": win_fill,
        "win_tables": win_tables,
        "win_completed": win_completed,
        "streak_dir": streak_dir,
        "streak_cnt": streak_cnt,
        "last_mean": last_mean,
        "last_ci": last_ci,
        "latest_scale_rate": latest_scale_rate,
        "latest_inject_s": latest_inject_s,
        "total_inject_calls": total_inject_calls,
        "total_inject_fail": total_inject_fail,
        "recent_events": recent_events[-6:],
    }


def _render_stage2c_library_section(rows: Sequence[dict[str, Any]]) -> str:
    """Render Stage 2C adaptive calibrated library difficulty & injection health section."""
    tel = _extract_stage2c_library_telemetry(rows)
    if tel is None:
        return ""

    rung = float(tel["latest_rung"])
    rung_used = float(tel["latest_rung_used"])
    scale_rate = tel["latest_scale_rate"]
    scale_str = f"{scale_rate * 100.0:.1f}%" if scale_rate is not None else "-"
    scale_cls = " warn" if (scale_rate is not None and scale_rate < 0.80) else ""
    fail_n = int(tel["total_inject_fail"])
    fail_cls = " warn" if fail_n > 0 else ""
    inj_s = tel["latest_inject_s"]
    inj_s_str = f"{inj_s:.2f}s" if inj_s is not None else "-"

    win_sub_parts: list[str] = []
    if tel["last_mean"] is not None:
        if tel["last_ci"] is not None:
            win_sub_parts.append(f"上窗 {tel['last_mean']:.2f} [{tel['last_ci'][0]:.2f}, {tel['last_ci'][1]:.2f}]")
        else:
            win_sub_parts.append(f"上窗 {tel['last_mean']:.2f}")
    win_sub_parts.append(f"连续 {html.escape(str(tel['streak_dir']))} ×{int(tel['streak_cnt'])}")
    win_sub = " · ".join(win_sub_parts)

    kpis_html = (
        '<div class="eval-kpis">'
        f'<div class="eval-kpi"><div class="lbl">Current Rung<span class="cn-lbl">当前难度档</span></div>'
        f'<div class="val">T{rung:.2f}</div>'
        f'<div class="sub">本轮使用 T{rung_used:.2f} · 区间 T1.00～T4.00</div></div>'
        f'<div class="eval-kpi"><div class="lbl">256-Table Window<span class="cn-lbl">调档统计窗</span></div>'
        f'<div class="val">{int(tel["win_fill"])} / {int(tel["win_tables"])} 桌</div>'
        f'<div class="sub">{win_sub}</div></div>'
        f'<div class="eval-kpi{scale_cls}"><div class="lbl">Scale In [0.5, 2.0]<span class="cn-lbl">缩放健康占比</span></div>'
        f'<div class="val">{scale_str}</div>'
        f'<div class="sub">健康线 &ge; 80% · 累计注入 {int(tel["total_inject_calls"]):,} 次</div></div>'
        f'<div class="eval-kpi{fail_cls}"><div class="lbl">Injection Health<span class="cn-lbl">注入失败与耗时</span></div>'
        f'<div class="val">{fail_n} 失败</div>'
        f'<div class="sub">本轮耗时 {inj_s_str} · 理想为 0 失败</div></div>'
        "</div>"
    )

    events_html = ""
    if tel["recent_events"]:
        ev_chips = []
        for ev in tel["recent_events"]:
            mean_note = f" (窗均 {ev['mean']:.2f})" if ev["mean"] is not None else ""
            ev_chips.append(
                f'<span class="eval-pill">iter {ev["iter"]}: T{ev["old_rung"]:.2f} → T{ev["new_rung"]:.2f}{mean_note}</span>'
            )
        events_html = (
            '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-bottom:10px;font-size:12px;">'
            '<span style="color:#94a3b8;font-weight:600;">最近调档记录：</span>'
            + "".join(ev_chips)
            + "</div>"
        )

    charts_html = [
        _svg_line_chart(
            "Adaptive Library Difficulty Rung (T1..T4)",
            tel["xs"],
            [
                ("library_rung", tel["rung_ys"], "#38bdf8"),
                ("rung_used", tel["rung_used_ys"], "#fbbf24"),
            ],
            y_min=1.0,
            y_max=4.0,
            x_prefix="iter ",
            val_fmt=".2f",
            card_attr=' data-chart="stage2c-rung"',
            hint="怎么看：T2.00 起步，连续 2 个 256 桌 95% 置信区间严出 [3.5, 5.0] 才自动 ±0.25 升降档；蓝线稳步上升代表模型稳定征服更高难度。",
        ),
        _svg_line_chart(
            "Library Scale Health [0.5, 2.0] (%)",
            tel["xs"],
            [
                ("scale_in_[0.5,2.0]", tel["scale_pct_ys"], "#4ade80"),
            ],
            y_min=0.0,
            y_max=100.0,
            target_y=80.0,
            target_label="Gate (80%)",
            x_prefix="iter ",
            val_fmt=".1f",
            unit="%",
            card_attr=' data-chart="stage2c-scale"',
            hint="怎么看：对手库棋盘缩放到目标强度时，缩放倍数落在 [0.5, 2.0] 的比例；高于 80% 虚线说明棋盘贴合目标难度、失真小。",
        ),
    ]

    pill_txt = f"T{rung:.2f} · 窗 {int(tel['win_fill'])}/{int(tel['win_tables'])} 桌 · 已完 {int(tel['win_completed'])} 窗"
    return (
        f'<section id="stage2c-library-section" data-stage2c-iter="{int(tel["latest_iter"])}" class="eval-section">'
        '<div class="eval-hd">'
        '<div class="eval-title">'
        '<h2>Stage 2C Adaptive Calibrated Library <span class="cn-sub">2/2/1/3 自适应标定对手库</span></h2>'
        f'<span class="eval-pill">{html.escape(pill_txt)}</span>'
        "</div>"
        "</div>"
        f"{kpis_html}"
        f"{events_html}"
        f'<div class="eval-grid">{"".join(charts_html)}</div>'
        "</section>"
    )


_TIER_META: tuple[tuple[str, str, str, str, str], ...] = (
    ("T0", "t0_s", "t0_g", "纯规则电脑", "#38bdf8"),
    ("T1", "t1_s", "t1_g", "偏弱", "#22d3ee"),
    ("T2", "t2_s", "t2_g", "中等", "#4ade80"),
    ("T3", "t3_s", "t3_g", "强档主力", "#fbbf24"),
    ("T4", "t4_s", "t4_g", "地狱抗压", "#f472b6"),
    ("T5", "t5_s", "t5_g", "考场天花板", "#a78bfa"),
)


def _count_finite_points(xs: Sequence[float], ys: Sequence[float | None]) -> int:
    return sum(1 for x, y in zip(xs, ys) if _is_finite(x) and _is_finite(y))


def _classify_eval_scope(rec: dict[str, Any], *, is_patch_37_2: bool) -> str:
    """Classify an eval milestone as 'quick' (过程快考), 'full' (终局全量/全量评测), or 'custom' (专项抽测)."""
    tiers = rec.get("cfg_r1_tiers")
    dec = rec.get("cfg_decoding")
    if isinstance(tiers, list) and isinstance(dec, list) and (tiers or dec):
        dec_set = {str(x).lower() for x in dec}
        tier_set = {str(x).upper() for x in tiers}
        if is_patch_37_2:
            if "greedy" in dec_set and (len(tier_set) >= 5 or ("T5" in tier_set and "T1" in tier_set)):
                return "full"
            if dec_set == {"sample"} and len(tier_set) >= 2 and "T5" not in tier_set:
                return "quick"
            return "custom"
        if "greedy" in dec_set and len(tier_set) >= 4:
            return "full"
        if dec_set == {"sample"} and len(tier_set) >= 2:
            return "quick"
        return "custom"

    has_greedy = any(rec.get(k) is not None for k in ("t0_g", "t1_g", "t2_g", "t3_g", "t4_g", "t5_g"))
    sample_cnt = sum(1 for k in ("t0_s", "t1_s", "t2_s", "t3_s", "t4_s", "t5_s") if rec.get(k) is not None)
    has_t5 = rec.get("t5_s") is not None or rec.get("t5_g") is not None
    if is_patch_37_2:
        if has_t5 and has_greedy:
            return "full"
        if sample_cnt >= 2 and not has_greedy and not has_t5:
            return "quick"
        return "custom"
    if has_greedy and (rec.get("r2_dec") is not None or rec.get("r3_vs_l575") is not None or sample_cnt >= 3):
        return "full"
    if sample_cnt >= 2 and not has_greedy:
        return "quick"
    return "custom"


def _render_final_full_eval_card(
    rec: dict[str, Any],
    *,
    is_patch_37_2: bool,
    r2_has_curve: bool,
    multi_milestone: bool,
) -> str:
    """Render a dedicated comparison card for final/full milestone metrics (T0..T5, sample vs greedy, R2)."""
    step_lbl = f"step {rec['step']}" if rec.get("step") is not None else str(rec["name"])
    extra = rec.get("r1_extra") if isinstance(rec.get("r1_extra"), dict) else {}

    tier_boxes: list[str] = []
    tiers_present = 0
    has_any_g = False
    for code, s_key, g_key, cn_lbl, color in _TIER_META:
        sv = rec.get(s_key)
        gv = rec.get(g_key)
        if not (_is_finite(sv) or _is_finite(gv)):
            continue
        tiers_present += 1
        if _is_finite(gv):
            has_any_g = True
        primary_is_g = _is_finite(gv)
        main_v = float(gv) if primary_is_g else float(sv)
        main_lbl = "最稳 greedy" if primary_is_g else "抽签 sample"
        alt_html = ""
        if primary_is_g and _is_finite(sv):
            diff = float(gv) - float(sv)
            if abs(diff) >= 0.005:
                d_cls = "pos" if diff < 0 else "neg"
                d_txt = f'<span class="eval-tier-delta {d_cls}">({diff:+.2f})</span>'
            else:
                d_txt = ""
            alt_html = f'<div class="eval-tier-alt">抽签 sample {float(sv):.2f}{d_txt}</div>'
        elif not primary_is_g:
            alt_html = '<div class="eval-tier-alt">仅测 sample 抽签</div>'

        ex_slot = extra.get(g_key if primary_is_g else s_key) or extra.get(s_key) or {}
        rates_bits: list[str] = []
        if _is_finite(ex_slot.get("top1")):
            rates_bits.append(f"吃鸡 {float(ex_slot['top1']) * 100.0:.1f}%")
        if _is_finite(ex_slot.get("top4")):
            rates_bits.append(f"前四 {float(ex_slot['top4']) * 100.0:.1f}%")
        rates_html = f'<div class="eval-tier-rates">{" · ".join(rates_bits)}</div>' if rates_bits else ""

        # Strength bar: 1.0 (best) -> 100%, 8.0 (worst) -> 4%
        pct = max(4.0, min(100.0, (8.0 - main_v) / 7.0 * 100.0))
        key_cls = " is-key" if code in ("T3", "T4", "T5") else ""
        tier_boxes.append(
            f'<div class="eval-tier-box{key_cls}">'
            f'<div class="eval-tier-top"><span class="eval-tier-code">{code}</span>'
            f'<span class="eval-tier-cn">{html.escape(cn_lbl)}</span></div>'
            f'<div class="eval-tier-main">{main_v:.2f}<small>{main_lbl}</small></div>'
            f'{alt_html}{rates_html}'
            f'<div class="eval-tier-bar"><i style="width:{pct:.1f}%;background:{color};"></i></div>'
            f'</div>'
        )

    r2_html = ""
    if _is_finite(rec.get("r2_dec")) or _is_finite(rec.get("r2_pm")) or _is_finite(rec.get("r2_vr")):
        r2_bits: list[str] = []
        if _is_finite(rec.get("r2_dec")):
            r2_bits.append(f'<span>总决策 <b>{float(rec["r2_dec"]) * 100.0:.1f}%</b></span>')
        if _is_finite(rec.get("r2_pm")):
            pm_n = rec.get("r2_pm_n") or 80
            pm_hits = rec.get("r2_pm_hits") if rec.get("r2_pm_hits") is not None else int(round(float(rec["r2_pm"]) * pm_n))
            r2_bits.append(f'<span>Policy-Map <b>{pm_hits}/{pm_n} ({float(rec["r2_pm"]) * 100.0:.1f}%)</b></span>')
        if _is_finite(rec.get("r2_vr")):
            r2_bits.append(f'<span>Value-Rank <b>{float(rec["r2_vr"]) * 100.0:.1f}%</b></span>')
        r2_note = (
            "过程点暂未含 R2，补齐中间点 R2 后下方将自动展开 R2 趋势折线图"
            if (multi_milestone and not r2_has_curve)
            else ("37.0.2 跨版本辅助诊断题库" if is_patch_37_2 else "288 题冻结残局笔试")
        )
        r2_html = (
            '<div class="eval-final-r2">'
            f'<div class="eval-final-r2-metrics"><span>📝 R2 TavernBench (288题)：</span>{"".join(r2_bits)}</div>'
            f'<span class="eval-final-r2-note">{html.escape(r2_note)}</span>'
            '</div>'
        )

    if not tier_boxes and not r2_html:
        return ""

    scope_pills: list[str] = [f'<span class="eval-scope eval-scope-full">终局全量 · {html.escape(step_lbl)}</span>']
    if is_patch_37_2:
        scope_pills.append(f'<span class="eval-scope eval-scope-quick">37.2 冻结考场 · {tiers_present} 档</span>')
    if has_any_g:
        scope_pills.append('<span class="eval-scope eval-scope-custom">sample / greedy 双口径</span>')

    return (
        '<div id="eval-final-summary-card" class="eval-final-card">'
        '<div class="eval-final-hd">'
        '<div class="eval-final-title">'
        '<h3>🏆 终局全量成绩卡</h3>'
        f'{"".join(scope_pills)}'
        '</div>'
        '<span class="eval-final-sub">终局独有的全档位（含 T1/T5）与 greedy 稳健出牌独立汇总于此，不再以孤点混入过程折线图</span>'
        '</div>'
        f'<div class="eval-final-tiers">{"".join(tier_boxes)}</div>'
        f'{r2_html}'
        '</div>'
    )


def _render_eval_progress_section(
    run_name: str,
    eval_records: Sequence[dict[str, Any]],
    metrics_rows: Sequence[dict[str, Any]] = (),
    *,
    include_pfsp_chart: bool = False,
    show_standalone_link: bool = True,
) -> str:
    has_pfsp, pfsp_xs, pfsp_init, pfsp_min, pfsp_mean, latest_init_wr = _extract_pfsp_series(metrics_rows)
    if not eval_records and not (include_pfsp_chart and has_pfsp):
        return ""

    charts_html: list[str] = []
    if include_pfsp_chart and has_pfsp:
        charts_html.append(
            _svg_line_chart(
                "PFSP Win Rate vs Opponent Pool (%)",
                pfsp_xs,
                [
                    ("vs init (L-600)", pfsp_init, "#38bdf8"),
                    ("pool_mean", pfsp_mean, "#4ade80"),
                    ("pool_min", pfsp_min, "#f87171"),
                ],
                y_min=0.0,
                y_max=100.0,
                target_y=50.0,
                target_label="Parity (50%)",
                x_prefix="iter ",
                val_fmt=".1f",
                unit="%",
                card_attr=' data-chart="pfsp-winrate"',
                help_key="pfsp_winrate",
                hint="怎么看：蓝线=打起跑线 L-600 胜率，绿线=打历史池均胜率，红线=打最难历史对手胜率。蓝线稳步高于 50% 虚线即稳定变强。",
            )
        )

    kpi_html = ""
    final_card_html = ""
    table_html = ""
    badge_text = "PFSP Self-Play"

    if eval_records:
        latest = eval_records[-1]
        headline = next((r for r in reversed(eval_records) if r.get("status") == "complete"), latest)
        n_done = sum(1 for r in eval_records if r.get("status") == "complete")
        headline_step_lbl = f"step {headline['step']}" if headline.get("step") is not None else str(headline["name"])
        latest_step_lbl = f"step {latest['step']}" if latest.get("step") is not None else str(latest["name"])
        badge_text = f"{len(eval_records)} evals ({n_done} complete · latest {headline_step_lbl})"

        def _fmt_f(v: float | None, fmt: str = ".2f", suffix: str = "") -> str:
            return f"{v:{fmt}}{suffix}" if _is_finite(v) else "-"

        is_patch_37_2 = (
            any(str(r.get("env_preset") or "").strip() == "37.2" for r in eval_records)
            or any(r.get("t5_s") is not None or r.get("t5_g") is not None for r in eval_records)
            or ("s3_" in run_name.lower() or "stage3" in run_name.lower() or "37_2" in run_name.lower())
        )
        has_any_r3_l575 = any(_is_finite(r.get("r3_vs_l575")) for r in eval_records)
        has_any_r3_cons = any(_is_finite(r.get("r3_cand_cons")) for r in eval_records)
        has_any_r3 = has_any_r3_l575 or has_any_r3_cons
        show_r3_col = (not is_patch_37_2) or has_any_r3

        scopes = [_classify_eval_scope(r, is_patch_37_2=is_patch_37_2) for r in eval_records]
        has_any_quick = any(sc == "quick" for sc in scopes)
        full_recs = [r for r, sc in zip(eval_records, scopes) if sc == "full"]

        t3_s_str = _fmt_f(headline.get("t3_s"))
        t3_g_str = _fmt_f(headline.get("t3_g"))
        t4_s_str = _fmt_f(headline.get("t4_s"))
        t4_g_str = _fmt_f(headline.get("t4_g"))
        t5_s_str = _fmt_f(headline.get("t5_s"))
        t5_g_str = _fmt_f(headline.get("t5_g"))
        r2_dec_str = f"{headline['r2_dec'] * 100:.1f}%" if _is_finite(headline.get("r2_dec")) else "-"
        if _is_finite(headline.get("r2_pm")):
            pm_n = headline.get("r2_pm_n") or 80
            pm_hits = headline.get("r2_pm_hits") if headline.get("r2_pm_hits") is not None else int(round(headline["r2_pm"] * pm_n))
            r2_pm_sub = f"Policy-Map {pm_hits}/{pm_n} ({headline['r2_pm'] * 100:.1f}%)"
        else:
            r2_pm_sub = "Policy-Map 未含" if is_patch_37_2 else "Policy-Map -"
        r3_v = headline.get("r3_vs_l575")
        r3_cls = "pos" if (_is_finite(r3_v) and float(r3_v) > 0) else ("neg" if (_is_finite(r3_v) and float(r3_v) < 0) else "")
        r3_str = f"{float(r3_v):+.2f}" if _is_finite(r3_v) else "-"
        r3_cand_str = _fmt_f(headline.get("r3_cand_cons"), ".1f")
        latest_sub = (
            f"{n_done}/{len(eval_records)} complete · {latest_step_lbl} {latest.get('status', 'running')}"
            if latest is not headline
            else (
                f"{n_done}/{len(eval_records)} milestones complete"
                if headline.get("status") == "complete"
                else f"{n_done}/{len(eval_records)} complete · {headline.get('status', '-')}"
            )
        )

        t3_sub = (
            (f"greedy {t3_g_str} · 37.2 frozen" if _is_finite(headline.get("t3_g")) else "过程快考仅s · 37.2 frozen")
            if is_patch_37_2
            else f"greedy {t3_g_str} · L-600 {_L600_REF_T3:.2f}"
        )
        t4_sub = (
            (f"greedy {t4_g_str} · 37.2 frozen" if _is_finite(headline.get("t4_g")) else "过程快考仅s · 37.2 frozen")
            if is_patch_37_2
            else f"greedy {t4_g_str} · L-600 {_L600_REF_T4:.2f}"
        )
        kpi_cards = [
            f'<div class="eval-kpi"><div class="lbl">Latest Eval<span class="cn-lbl">最新考完存档</span>{_help_dot("r1_overview")}</div>'
            f'<div class="val">{html.escape(headline_step_lbl)}</div>'
            f'<div class="sub">{html.escape(latest_sub)}</div></div>',
            f'<div class="eval-kpi"><div class="lbl">R1 T3 (Mid-High)<span class="cn-lbl">强档名次↓</span>{_help_dot("r1_tiers")}</div>'
            f'<div class="val">{t3_s_str}</div>'
            f'<div class="sub">{t3_sub}</div></div>',
            f'<div class="eval-kpi"><div class="lbl">R1 T4 (Hardest)<span class="cn-lbl">地狱档名次↓</span>{_help_dot("r1_tiers")}</div>'
            f'<div class="val">{t4_s_str}</div>'
            f'<div class="sub">{t4_sub}</div></div>',
            f'<div class="eval-kpi"><div class="lbl">R2 TavernBench<span class="cn-lbl">288题笔试↑</span>{_help_dot("r2_tavernbench")}</div>'
            f'<div class="val">{r2_dec_str}</div>'
            f'<div class="sub">{html.escape(r2_pm_sub)}</div></div>',
        ]
        if is_patch_37_2 and not has_any_r3 and (headline.get("t5_s") is not None or headline.get("t5_g") is not None):
            kpi_cards.append(
                f'<div class="eval-kpi"><div class="lbl">R1 T5 (Ceiling)<span class="cn-lbl">37.2天花板↓</span>{_help_dot("r1_tiers")}</div>'
                f'<div class="val">{t5_s_str}</div>'
                f'<div class="sub">greedy {t5_g_str} · exam-only</div></div>'
            )
        elif show_r3_col:
            if is_patch_37_2 and not has_any_r3_l575:
                kpi_cards.append(
                    f'<div class="eval-kpi"><div class="lbl">R3 OpenSkill (μ−3σ)<span class="cn-lbl">37.2天梯保底↑</span>{_help_dot("r3_openskill")}</div>'
                    f'<div class="val">{r3_cand_str}</div>'
                    f'<div class="sub">37.2 独立天梯池</div></div>'
                )
            else:
                kpi_cards.append(
                    f'<div class="eval-kpi"><div class="lbl">R3 vs L-575 (μ−3σ)<span class="cn-lbl">天梯领先↑</span>{_help_dot("r3_openskill")}</div>'
                    f'<div class="val {r3_cls}">{r3_str}</div>'
                    f'<div class="sub">cand {r3_cand_str} · L-600 +{_L600_REF_R3:.2f}</div></div>'
                )
        if latest_init_wr is not None:
            wr_cls = "pos" if latest_init_wr >= 0.5 else "neg"
            kpi_cards.append(
                f'<div class="eval-kpi"><div class="lbl">PFSP vs init (L-600)<span class="cn-lbl">打起跑线胜率↑</span>{_help_dot("pfsp_winrate")}</div>'
                f'<div class="val {wr_cls}">{latest_init_wr * 100:.1f}%</div>'
                f'<div class="sub">pool min {pfsp_min[-1]:.1f}% · mean {pfsp_mean[-1]:.1f}%</div></div>'
            )
        kpi_html = f'<div class="eval-kpis">{"".join(kpi_cards)}</div>'

        step_recs = [r for r in eval_records if r.get("step") is not None]
        r2_has_curve = False
        held_out_singletons = False
        if step_recs:
            sxs = [float(r["step"]) for r in step_recs]
            r1_candidates: list[tuple[str, Sequence[float | None], str]] = [
                ("T0_sample", [r.get("t0_s") for r in step_recs], "#38bdf8"),
                ("T2_sample", [r.get("t2_s") for r in step_recs], "#4ade80"),
                ("T3_sample", [r.get("t3_s") for r in step_recs], "#fbbf24"),
                ("T3_greedy", [r.get("t3_g") for r in step_recs], "#fb923c"),
                ("T4_sample", [r.get("t4_s") for r in step_recs], "#f472b6"),
            ]
            if any(r.get("t5_s") is not None for r in step_recs):
                r1_candidates.append(("T5_sample", [r.get("t5_s") for r in step_recs], "#a78bfa"))

            if len(step_recs) >= 2:
                continuous_r1 = [item for item in r1_candidates if _count_finite_points(sxs, item[1]) >= 2]
                singleton_r1 = [item for item in r1_candidates if _count_finite_points(sxs, item[1]) == 1]
                if continuous_r1:
                    r1_series = continuous_r1
                    if singleton_r1:
                        held_out_singletons = True
                else:
                    r1_series = [item for item in r1_candidates if _count_finite_points(sxs, item[1]) > 0]
            else:
                r1_series = [item for item in r1_candidates if _count_finite_points(sxs, item[1]) > 0] or r1_candidates

            if not any(v is not None for _, ys, _ in r1_series for v in ys):
                extra_r1 = [
                    ("T0_greedy", [r.get("t0_g") for r in step_recs], "#38bdf8"),
                    ("T1_sample", [r.get("t1_s") for r in step_recs], "#22d3ee"),
                    ("T1_greedy", [r.get("t1_g") for r in step_recs], "#60a5fa"),
                    ("T2_greedy", [r.get("t2_g") for r in step_recs], "#4ade80"),
                    ("T4_greedy", [r.get("t4_g") for r in step_recs], "#f472b6"),
                    ("T5_greedy", [r.get("t5_g") for r in step_recs], "#a78bfa"),
                ]
                r1_series = [(n, ys, c) for n, ys, c in extra_r1 if any(v is not None for v in ys)] or r1_candidates

            r1_refs = (
                []
                if is_patch_37_2
                else [
                    (_L600_REF_T3, f"L-600 T3 ({_L600_REF_T3:.2f})", "#fbbf24"),
                    (_L600_REF_T4, f"L-600 T4 ({_L600_REF_T4:.2f})", "#f472b6"),
                ]
            )
            if is_patch_37_2 and held_out_singletons:
                r1_hint = (
                    "怎么看：仅绘含 ≥2 个点的连续过程曲线（1.0=吃鸡，8.0=速八，越低越强）；"
                    "终局独有的 T1/T5 与 greedy 成绩已单独汇总在上方「终局全量成绩卡」，避免图里混入孤点。"
                )
            elif is_patch_37_2:
                r1_hint = (
                    "怎么看：37.2 独立冻结考场 1打7 平均名次（1.0=吃鸡，8.0=速八），越低越好！"
                    "T0 最弱→T5 考场天花板；sample=抽签出牌，greedy=最稳出牌。"
                )
            else:
                r1_hint = (
                    "怎么看：1打7 实战平均名次（1.0=吃鸡，8.0=速八），越低越好！"
                    "T0 最弱→T4 最强；sample=抽签出牌，greedy=最稳出牌；低于虚线即打赢起跑线 L-600。"
                )
            r2_dec_s = [r["r2_dec"] * 100.0 if _is_finite(r.get("r2_dec")) else None for r in step_recs]
            r2_pm_s = [r["r2_pm"] * 100.0 if _is_finite(r.get("r2_pm")) else None for r in step_recs]
            r2_vr_s = [r["r2_vr"] * 100.0 if _is_finite(r.get("r2_vr")) else None for r in step_recs]
            r2_max_pts = max(
                _count_finite_points(sxs, r2_dec_s),
                _count_finite_points(sxs, r2_pm_s),
                _count_finite_points(sxs, r2_vr_s),
            )
            r2_has_curve = r2_max_pts >= 2
            omit_r2_chart = len(step_recs) >= 2 and r2_max_pts == 1
            if omit_r2_chart:
                held_out_singletons = True

            r1_is_sole_chart = (not charts_html) and omit_r2_chart and (not show_r3_col)
            charts_html.append(
                _svg_line_chart(
                    "R1 Ladder Avg Placement (Lower is Better)",
                    sxs,
                    r1_series,
                    y_min=1.0,
                    y_max=8.0,
                    ref_lines=r1_refs,
                    x_prefix="step ",
                    val_fmt=".2f",
                    card_attr=' data-chart="r1-ladder"',
                    help_key="r1_overview",
                    hint=r1_hint,
                    width=960 if r1_is_sole_chart else 560,
                    height=240 if r1_is_sole_chart else 220,
                )
            )

            if not omit_r2_chart:
                r2_all = [v for seq in (r2_dec_s, r2_pm_s, r2_vr_s) for v in seq if v is not None]
                r2_ymax = max(50.0, (max(r2_all) + 8.0) if r2_all else 50.0)
                r2_hint = (
                    "怎么看：288 道残局笔试准确率（跨版本 37.0.2 兼容题库，仅作辅助诊断），越高越好！蓝线=总准确率，绿线=Policy-Map，紫线=局面估值排序题。"
                    if is_patch_37_2
                    else "怎么看：288 道残局笔试准确率，越高越好！蓝线=总准确率，绿线=Policy-Map（80道直接选牌题，须稳在 25% 绿虚线上），紫线=局面估值排序题。"
                )
                r2_empty = (
                    "尚无过程 R2 数据（按新 Plan B 过程快考默认带上 --r2 network 后自动绘制曲线）"
                    if is_patch_37_2
                    else "Waiting for R2 TavernBench evaluations..."
                )
                charts_html.append(
                    _svg_line_chart(
                        "R2 TavernBench 288-Task Accuracy (%)",
                        sxs,
                        [
                            ("decision_acc %", r2_dec_s, "#38bdf8"),
                            ("policy_map %", r2_pm_s, "#4ade80"),
                            ("value_rank %", r2_vr_s, "#a78bfa"),
                        ],
                        y_min=0.0,
                        y_max=min(100.0, r2_ymax),
                        ref_lines=[(25.0, "below:Policy-Map Gate (25% / 20/80)", "#22c55e")],
                        x_prefix="step ",
                        val_fmt=".1f",
                        unit="%",
                        card_attr=' data-chart="r2-tavernbench"',
                        empty_text=r2_empty,
                        help_key="r2_tavernbench",
                        hint=r2_hint,
                    )
                )

            if show_r3_col:
                r3_series = (
                    [("candidate μ−3σ", [r.get("r3_cand_cons") for r in step_recs], "#38bdf8")]
                    if (is_patch_37_2 and not has_any_r3_l575)
                    else [
                        ("vs L-575 (Δ μ−3σ)", [r.get("r3_vs_l575") for r in step_recs], "#4ade80"),
                        ("candidate μ−3σ", [r.get("r3_cand_cons") for r in step_recs], "#38bdf8"),
                    ]
                )
                r3_refs = (
                    []
                    if (is_patch_37_2 and not has_any_r3_l575)
                    else [
                        (_L600_REF_R3, f"L-600 vs L-575 (+{_L600_REF_R3:.2f})", "#fbbf24"),
                        (0.0, "below:Parity (0.0)", "#94a3b8"),
                    ]
                )
                r3_title = (
                    "R3 OpenSkill 37.2 Arena (μ−3σ)"
                    if (is_patch_37_2 and not has_any_r3_l575)
                    else "R3 OpenSkill vs HELD_OUT L-575 (μ−3σ Margin)"
                )
                charts_html.append(
                    _svg_line_chart(
                        r3_title,
                        sxs,
                        r3_series,
                        ref_lines=r3_refs,
                        x_prefix="step ",
                        val_fmt=".2f",
                        card_attr=' data-chart="r3-openskill"',
                        empty_text="Waiting for R3 OpenSkill arena evaluations...",
                        help_key="r3_openskill",
                        hint="怎么看：8人多模型同桌天梯分，越高越好！绿线=保底战力领先留出考官 L-575 的差值（>0 即赢，高于黄虚线 +2.68 即超越起跑线 L-600）。",
                    )
                )

        # Dedicated Final Full-Eval comparison card when multiple milestones mix quick & full (or singleton final metrics exist)
        if len(eval_records) >= 2 and (full_recs or held_out_singletons):
            final_rec = full_recs[-1] if full_recs else headline
            final_card_html = _render_final_full_eval_card(
                final_rec,
                is_patch_37_2=is_patch_37_2,
                r2_has_curve=r2_has_curve,
                multi_milestone=len(step_recs) >= 2,
            )

        show_t1_col = any(r.get("t1_s") is not None or r.get("t1_g") is not None for r in eval_records)
        show_t1_g = any(r.get("t1_g") is not None for r in eval_records)
        show_t2_g = any(r.get("t2_g") is not None for r in eval_records)
        show_t3_g = any(r.get("t3_g") is not None for r in eval_records)
        show_t4_g = any(r.get("t4_g") is not None for r in eval_records)
        show_t5_col = any(r.get("t5_s") is not None or r.get("t5_g") is not None for r in eval_records)
        show_t5_g = any(r.get("t5_g") is not None for r in eval_records)

        def _fmt_absent(rec: dict[str, Any], subtask_keys: Sequence[str], *, scope: str) -> str:
            pend = set(rec.get("pending_keys") or ())
            st_cur = str(rec.get("status") or "partial").lower()
            if any(k in pend for k in subtask_keys):
                return '<span class="eval-pend" title="排队或正在评测中">待考</span>'
            if st_cur == "complete" or scope == "quick":
                tip = "过程快考默认未含此项（正常，非漏测）" if scope == "quick" else "该存档配置未包含此项（非漏测）"
                return f'<span class="eval-omit" title="{tip}">未含</span>'
            return '<span class="eval-pend" title="尚未完成评测">待补</span>'

        def _fmt_pair(
            rec: dict[str, Any],
            s_key: str,
            g_key: str,
            tier_code: str,
            *,
            show_g: bool,
            scope: str,
        ) -> str:
            sv = rec.get(s_key)
            gv = rec.get(g_key)
            if not show_g:
                if _is_finite(sv):
                    return f"{float(sv):.2f}"
                if _is_finite(gv):
                    return f"{float(gv):.2f}"
                return _fmt_absent(rec, (f"r1_{tier_code}_sample",), scope=scope)
            if _is_finite(sv) and _is_finite(gv):
                return f"{float(sv):.2f} / {float(gv):.2f}"
            if _is_finite(sv):
                pend = set(rec.get("pending_keys") or ())
                if f"r1_{tier_code}_greedy" in pend:
                    return f'{float(sv):.2f}<span class="eval-pend-sub" title="greedy 正在评测中"> / 待考</span>'
                tip = "过程快考仅测 sample，未含 greedy（正常）" if scope == "quick" else "未含 greedy"
                return f'{float(sv):.2f}<span class="eval-omit-sub" title="{tip}">仅s</span>'
            if _is_finite(gv):
                return f'<span class="eval-omit-sub">仅g</span> {float(gv):.2f}'
            return _fmt_absent(rec, (f"r1_{tier_code}_sample", f"r1_{tier_code}_greedy"), scope=scope)

        rows_html: list[str] = []
        for idx, (rec, scope) in enumerate(zip(eval_records, scopes)):
            is_last = idx == len(eval_records) - 1
            step_txt = f"step {rec['step']}" if rec.get("step") is not None else str(rec["name"])
            if scope == "quick":
                scope_badge = '<span class="eval-scope eval-scope-quick" title="Plan B 过程快考：精简档位 + sample 抽签出牌">过程快考</span>'
            elif scope == "full":
                full_lbl = "终局全量" if (has_any_quick or is_patch_37_2) else "全量评测"
                scope_badge = f'<span class="eval-scope eval-scope-full" title="全档位 + sample/greedy 双口径正式成绩单">{full_lbl}</span>'
            else:
                scope_badge = '<span class="eval-scope eval-scope-custom" title="自定义或局部抽测">专项抽测</span>'

            t0_txt = (
                f"{float(rec['t0_s']):.2f}"
                if _is_finite(rec.get("t0_s"))
                else (
                    f"{float(rec['t0_g']):.2f}"
                    if _is_finite(rec.get("t0_g"))
                    else _fmt_absent(rec, ("r1_T0_sample", "r1_T0_greedy"), scope=scope)
                )
            )
            t1_cell = (
                f"<td>{_fmt_pair(rec, 't1_s', 't1_g', 'T1', show_g=show_t1_g, scope=scope)}</td>"
                if show_t1_col
                else ""
            )
            t2_txt = _fmt_pair(rec, "t2_s", "t2_g", "T2", show_g=show_t2_g, scope=scope)
            t3_txt = _fmt_pair(rec, "t3_s", "t3_g", "T3", show_g=show_t3_g, scope=scope)
            t4_txt = _fmt_pair(rec, "t4_s", "t4_g", "T4", show_g=show_t4_g, scope=scope)
            t5_cell = (
                f"<td>{_fmt_pair(rec, 't5_s', 't5_g', 'T5', show_g=show_t5_g, scope=scope)}</td>"
                if show_t5_col
                else ""
            )
            if _is_finite(rec.get("r2_dec")):
                dec_txt = f"{float(rec['r2_dec']) * 100.0:.1f}%"
            else:
                dec_txt = _fmt_absent(rec, ("r2_network", "r2_lookahead"), scope=scope)
            if _is_finite(rec.get("r2_pm")):
                pm_n = rec.get("r2_pm_n") or 80
                pm_hits = rec.get("r2_pm_hits") if rec.get("r2_pm_hits") is not None else int(round(rec["r2_pm"] * pm_n))
                pm_cls = "eval-pos" if rec["r2_pm"] >= 0.25 else ""
                pm_txt = f'<span class="{pm_cls}">{pm_hits}/{pm_n} ({rec["r2_pm"] * 100:.1f}%)</span>'
            else:
                pm_txt = _fmt_absent(rec, ("r2_network", "r2_lookahead"), scope=scope)

            if show_r3_col:
                if is_patch_37_2 and not has_any_r3_l575:
                    cv = rec.get("r3_cand_cons")
                    r3_txt = f"{float(cv):.1f}" if _is_finite(cv) else _fmt_absent(rec, ("r3",), scope=scope)
                else:
                    rv = rec.get("r3_vs_l575")
                    if _is_finite(rv):
                        rc = "eval-pos" if float(rv) > 0 else "eval-neg"
                        r3_txt = f'<span class="{rc}">{float(rv):+.2f}</span>'
                    else:
                        r3_txt = _fmt_absent(rec, ("r3",), scope=scope)
                r3_cell = f"<td>{r3_txt}</td>"
            else:
                r3_cell = ""

            st = str(rec.get("status") or "partial").lower()
            st_cls = "eval-st-complete" if st == "complete" else ("eval-st-running" if st == "running" else "eval-st-partial")
            tr_cls = ' class="is-latest"' if is_last else ""
            rows_html.append(
                f"<tr{tr_cls}>"
                f"<td>{html.escape(step_txt)}</td>"
                f'<td class="col-scope">{scope_badge}</td>'
                f"<td>{t0_txt}</td>"
                f"{t1_cell}"
                f"<td>{t2_txt}</td>"
                f"<td>{t3_txt}</td>"
                f"<td>{t4_txt}</td>"
                f"{t5_cell}"
                f"<td>{dec_txt}</td>"
                f"<td>{pm_txt}</td>"
                f"{r3_cell}"
                f'<td><span class="eval-st {st_cls}">{html.escape(st)}</span></td>'
                f"</tr>"
            )
        t1_th = (
            '<th>T1 (s / g)<span class="th-cn">偏弱·抽/稳↓</span></th>'
            if show_t1_g
            else '<th>T1 (s)<span class="th-cn">偏弱·抽签↓</span></th>'
        ) if show_t1_col else ""
        t2_th = (
            '<th>T2 (s / g)<span class="th-cn">中等·抽/稳↓</span></th>'
            if show_t2_g
            else '<th>T2 (s)<span class="th-cn">中等·抽签↓</span></th>'
        )
        t3_th = (
            f'<th>T3 (s / g){_help_dot("sample_greedy")}<span class="th-cn">强档·抽/稳↓</span></th>'
            if show_t3_g
            else f'<th>T3 (s){_help_dot("sample_greedy")}<span class="th-cn">强档·抽签↓</span></th>'
        )
        t4_th = (
            '<th>T4 (s / g)<span class="th-cn">地狱·抽/稳↓</span></th>'
            if show_t4_g
            else '<th>T4 (s)<span class="th-cn">地狱·抽签↓</span></th>'
        )
        t5_th = (
            '<th>T5 (s / g)<span class="th-cn">天花板·抽/稳↓</span></th>'
            if show_t5_g
            else '<th>T5 (s)<span class="th-cn">天花板·抽签↓</span></th>'
        ) if show_t5_col else ""
        r3_th = (
            (
                f'<th>R3 (μ−3σ){_help_dot("r3_openskill")}<span class="th-cn">37.2天梯分↑</span></th>'
                if (is_patch_37_2 and not has_any_r3_l575)
                else f'<th>R3 vs L-575{_help_dot("r3_openskill")}<span class="th-cn">8人天梯差↑</span></th>'
            )
            if show_r3_col
            else ""
        )
        table_html = (
            '<div class="eval-table-wrap"><table class="eval-table">'
            "<thead><tr>"
            f'<th>Checkpoint<span class="th-cn">存档轮次</span></th>'
            f'<th class="col-scope">Scope<span class="th-cn">评测口径</span></th>'
            f'<th>T0 (s)<span class="th-cn">最弱·抽签↓</span></th>'
            f"{t1_th}{t2_th}{t3_th}{t4_th}{t5_th}"
            f'<th>R2 Dec%<span class="th-cn">288题总分↑</span></th>'
            f'<th>Policy-Map{_help_dot("policy_map")}<span class="th-cn">直接选牌80题↑</span></th>'
            f"{r3_th}"
            f'<th>Status<span class="th-cn">状态</span></th>'
            "</tr></thead>"
            f'<tbody>{"".join(rows_html)}</tbody></table></div>'
        )

    quoted_run = urllib.parse.quote(run_name, safe="")
    evals_path = f"/runs/{quoted_run}/evals.html"
    standalone_btn = (
        f'<a class="eval-open-link" href="{html.escape(evals_path)}" '
        f'onclick="location.href=this.getAttribute(\'href\')+location.search;return false;">独立 R1/R2/R3 评估页 &rarr;</a>'
        if show_standalone_link
        else ""
    )
    charts_grid_html = f'<div class="eval-charts-grid">{"".join(charts_html)}</div>' if charts_html else ""
    return (
        f'<section id="eval-progress-section" class="eval-section">'
        f'<div class="eval-sec-hd">'
        f'<div class="eval-sec-title"><h2>External Evaluation &amp; Strength Progress{_help_dot("r1_overview")}</h2>'
        f'<span class="cn-sec-sub">外部考官成绩 · 一眼看模型变强没</span>'
        f'<span class="eval-badge">{html.escape(badge_text)}</span></div>'
        f'{standalone_btn}'
        f'</div>'
        f'{kpi_html}'
        f'{final_card_html}'
        f'{charts_grid_html}'
        f'{table_html}'
        f'</section>'
    )


def _latest_finite(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    for r in reversed(rows):
        if _is_finite(r.get(key)):
            return float(r[key])
    return None


def build_summary(
    run_dir: Path,
    rows: list[dict[str, Any]],
    resource_samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    now = time.time()
    status_obj = read_run_status(run_dir)
    status = str(status_obj.get("status") or ("running" if rows else "waiting_gpu"))
    status_reason = str(status_obj.get("reason") or "")
    health = str(status_obj.get("health") or ("HALTED" if status in ("halted_anomaly", "failed") else "HEALTHY"))
    alerts = list(status_obj.get("alerts") or [])
    status_ts = float(status_obj["updated_at"]) if _is_finite(status_obj.get("updated_at")) else 0.0
    samples = load_resource_samples(run_dir / "resources.jsonl") if resource_samples is None else resource_samples

    is_waiting = status.lower() == "waiting_gpu"
    if is_waiting:
        confirmed_ids: list[int] = []
    else:
        status_alloc_raw = status_obj.get("allocated_gpu_ids")
        status_alloc_ids = (
            sorted({gid for x in status_alloc_raw if (gid := _as_gpu_id(x)) is not None})
            if isinstance(status_alloc_raw, list)
            else []
        )
        confirmed_ids = _parse_status_reason_gpu_ids(status_reason) or status_alloc_ids
    selector_reason = "" if is_waiting else status_reason

    explicit_brief = read_run_task_brief(run_dir)
    if not rows:
        ts = status_ts if status_ts > 0.0 else now
        task_gpu_ids = select_task_gpu_ids(
            [],
            samples,
            world_size=None,
            status_reason=selector_reason,
            explicit_gpu_ids=confirmed_ids or None,
        )
        gpu_summary = _compute_gpu_summary(task_gpu_ids, [], samples)
        task_brief = infer_task_brief(
            run_dir.name,
            explicit_brief=explicit_brief,
            metrics_rows=[],
            meta={"status": status, "world_size": len(task_gpu_ids) or None},
        )
        return {
            "run_name": run_dir.name,
            "status": status,
            "status_reason": status_reason,
            "health": health,
            "alerts": alerts,
            "task_brief": task_brief,
            "iteration": 0,
            "total_decisions": 0,
            "elapsed_s": 0.0,
            "avg_placement": None,
            "best_placement": None,
            "top1_rate": None,
            "top4_rate": None,
            "decisions_per_sec": None,
            "decisions_per_game": None,
            "explained_variance": None,
            "entropy": None,
            "norm_entropy": None,
            "tb_decision_acc": None,
            "eval_avg_placement": None,
            "pfsp_init_win_rate": None,
            "library_rung": None,
            "library_scale_in_half_to_two_rate": None,
            "library_inject_fail_total": None,
            "action_fracs": None,
            "allocated_gpu_ids": confirmed_ids or None,
            **gpu_summary,
            "updated_at": ts,
            "updated_at_cn": _format_ts_cn(ts),
        }

    last = rows[-1]
    placements = [float(r["avg_placement"]) for r in rows if _is_finite(r.get("avg_placement"))]
    if _is_finite(last.get("elapsed_s")):
        elapsed_s = float(last["elapsed_s"])
    else:
        elapsed_s = sum(
            float(r.get("iter_s", 0.0))
            if _is_finite(r.get("iter_s"))
            else (
                float(r.get("aligned_samples_per_rank", 0.0))
                * float(r.get("world_size", 1.0))
                / max(1.0, float(r.get("decisions_per_sec", 1.0)))
            )
            for r in rows
        )
    games = max(1.0, float(last.get("completed_games", 1.0)))
    iter_dec = float(last.get("aligned_samples_per_rank", 0.0)) * float(last.get("world_size", 1.0))
    dec_per_game = float(last["decisions_per_game"]) if _is_finite(last.get("decisions_per_game")) else (iter_dec / games)
    metric_ts = float(last["wall_time_s"]) if _is_finite(last.get("wall_time_s")) else now
    ts = max(metric_ts, status_ts)

    norm_ent = _latest_finite(rows, "norm_entropy")
    tb_acc = _latest_finite(rows, "tb_decision_acc")
    eval_pl = _latest_finite(rows, "eval_avg_placement")
    _, _, _, _, _, latest_pfsp_init = _extract_pfsp_series(rows)
    lib_tel = _extract_stage2c_library_telemetry(rows)
    latest_fracs = next((r["action_fracs"] for r in reversed(rows) if isinstance(r.get("action_fracs"), dict)), None)
    ws_selector = _safe_int(last.get("world_size"), 0) if _is_finite(last.get("world_size")) else None
    ws_selector = ws_selector if (ws_selector is not None and ws_selector > 0) else None
    ws_display = ws_selector if ws_selector is not None else 1
    task_gpu_ids = select_task_gpu_ids(
        rows,
        samples,
        world_size=ws_selector,
        status_reason=selector_reason,
        explicit_gpu_ids=confirmed_ids or None,
    )
    gpu_summary = _compute_gpu_summary(task_gpu_ids, rows, samples)

    task_brief = infer_task_brief(
        run_dir.name,
        explicit_brief=explicit_brief,
        metrics_rows=rows,
        meta={
            "status": status,
            "world_size": ws_display,
            "pfsp_init_win_rate": latest_pfsp_init,
            "library_rung": float(lib_tel["latest_rung"]) if lib_tel is not None else None,
            "mode": str(last.get("mode", "")),
        },
    )

    return {
        "run_name": run_dir.name,
        "status": status,
        "status_reason": status_reason,
        "health": health,
        "alerts": alerts,
        "task_brief": task_brief,
        "iteration": _safe_int(last.get("iteration"), len(rows)),
        "total_decisions": _safe_int(last.get("total_decisions"), 0),
        "elapsed_s": round(elapsed_s, 1),
        "avg_placement": round(float(last["avg_placement"]), 3) if _is_finite(last.get("avg_placement")) else None,
        "best_placement": round(min(placements), 3) if placements else None,
        "top1_rate": round(float(last["top1_rate"]), 4) if _is_finite(last.get("top1_rate")) else None,
        "top4_rate": round(float(last["top4_rate"]), 4) if _is_finite(last.get("top4_rate")) else None,
        "decisions_per_sec": round(float(last["decisions_per_sec"]), 1) if _is_finite(last.get("decisions_per_sec")) else None,
        "decisions_per_game": round(dec_per_game, 1),
        "explained_variance": round(float(last["explained_variance"]), 4) if _is_finite(last.get("explained_variance")) else None,
        "entropy": round(float(last["entropy"]), 3) if _is_finite(last.get("entropy")) else None,
        "norm_entropy": round(norm_ent, 4) if norm_ent is not None else None,
        "tb_decision_acc": round(tb_acc, 4) if tb_acc is not None else None,
        "eval_avg_placement": round(eval_pl, 3) if eval_pl is not None else None,
        "pfsp_init_win_rate": round(latest_pfsp_init, 4) if latest_pfsp_init is not None else None,
        "library_rung": round(float(lib_tel["latest_rung"]), 4) if lib_tel is not None else None,
        "library_scale_in_half_to_two_rate": (
            round(float(lib_tel["latest_scale_rate"]), 4)
            if (lib_tel is not None and lib_tel["latest_scale_rate"] is not None)
            else None
        ),
        "library_inject_fail_total": int(lib_tel["total_inject_fail"]) if lib_tel is not None else None,
        "action_fracs": latest_fracs,
        "precision": str(last.get("precision", "fp32")),
        "world_size": ws_display,
        "allocated_gpu_ids": confirmed_ids or None,
        **gpu_summary,
        "updated_at": ts,
        "updated_at_cn": _format_ts_cn(ts),
    }


def _render_health_banner(summary: dict[str, Any]) -> str:
    status = str(summary.get("status", "running")).lower()
    health = str(summary.get("health", "HEALTHY")).upper()
    reason = str(summary.get("status_reason") or "")
    alerts = summary.get("alerts") or []

    if health == "HALTED" or status in ("halted_anomaly", "failed"):
        cls = "banner halt"
        badge = "HALTED"
    elif status == "waiting_gpu":
        cls = "banner wait"
        badge = "WAITING_GPU"
    elif health == "WARNING":
        cls = "banner warn"
        badge = "WARNING"
    else:
        cls = "banner ok"
        badge = "HEALTHY"

    status_label = status.upper()
    reason_html = f'<span class="b-reason">{html.escape(reason)}</span>' if reason else ""
    wait_note = (
        '<div class="b-note">实验室共享卡礼让排队中：VPS 15 分钟失联死人开关已自动暂停，避免误报。</div>'
        if status == "waiting_gpu"
        else ""
    )

    alert_items: list[str] = []
    for al in alerts:
        lvl = str(al.get("level", "warn")).lower()
        lvl_tag = "熔断" if lvl == "halt" else ("喜报" if lvl == "milestone" else "告警")
        al_title = html.escape(str(al.get("title", "")))
        al_msg = html.escape(str(al.get("message", "")))
        al_sug = html.escape(str(al.get("suggestion", "")))
        sug_html = f'<div class="al-sug">建议：{al_sug}</div>' if al_sug else ""
        alert_items.append(
            f'<li class="al-{html.escape(lvl)}"><b>[{lvl_tag}] {al_title}</b> — {al_msg}{sug_html}</li>'
        )
    alerts_html = f'<ul class="b-alerts">{"".join(alert_items)}</ul>' if alert_items else ""

    return (
        f'<section class="{cls}">'
        f'<div class="b-top">'
        f'<span class="pill pill-{html.escape(badge.lower())}">{html.escape(badge)}</span>'
        f'<span class="pill pill-st">{html.escape(status_label)}</span>'
        f'{reason_html}'
        f'</div>'
        f'{wait_note}{alerts_html}'
        f'</section>'
    )


def render_dashboard_html(
    run_dir: Path,
    title: str | None = None,
    log_tail_lines: int = 60,
) -> tuple[str, dict[str, Any]]:
    rows = load_metrics(run_dir / "metrics.jsonl")
    resource_samples = load_resource_samples(run_dir / "resources.jsonl")
    summary = build_summary(run_dir, rows, resource_samples=resource_samples)
    page_title = title or f"AutoTavern RL - {run_dir.name}"

    xs = [float(r["iteration"]) if _is_finite(r.get("iteration")) else float(idx + 1) for idx, r in enumerate(rows)]
    places: list[float | None] = [float(r["avg_placement"]) if _is_finite(r.get("avg_placement")) else None for r in rows]
    eval_places: list[float | None] = [
        float(r["eval_avg_placement"]) if _is_finite(r.get("eval_avg_placement")) else None for r in rows
    ]
    top1s: list[float | None] = [float(r["top1_rate"]) * 100.0 if _is_finite(r.get("top1_rate")) else None for r in rows]
    top4s: list[float | None] = [float(r["top4_rate"]) * 100.0 if _is_finite(r.get("top4_rate")) else None for r in rows]
    evs: list[float | None] = [
        float(r["explained_variance"]) if _is_finite(r.get("explained_variance")) else None for r in rows
    ]
    paccs: list[float | None] = [float(r["placement_acc"]) if _is_finite(r.get("placement_acc")) else None for r in rows]
    ents: list[float | None] = [float(r["entropy"]) if _is_finite(r.get("entropy")) else None for r in rows]
    norm_ents: list[float | None] = [
        float(r["norm_entropy"]) if _is_finite(r.get("norm_entropy")) else None for r in rows
    ]
    kls: list[float | None] = [float(r["approx_kl"]) * 100.0 if _is_finite(r.get("approx_kl")) else None for r in rows]
    fps_list: list[float | None] = [
        float(r["decisions_per_sec"]) if _is_finite(r.get("decisions_per_sec")) else None for r in rows
    ]
    dec_per_game_list: list[float | None] = [
        float(r["decisions_per_game"])
        if _is_finite(r.get("decisions_per_game"))
        else (
            (float(r.get("aligned_samples_per_rank", 0.0)) * float(r.get("world_size", 1.0)))
            / max(1.0, float(r.get("completed_games", 1.0)))
        )
        for r in rows
    ]
    iter_s_list: list[float | None] = [float(r["iter_s"]) if _is_finite(r.get("iter_s")) else None for r in rows]
    roll_s_list: list[float | None] = [float(r["rollout_s"]) if _is_finite(r.get("rollout_s")) else None for r in rows]
    upd_s_list: list[float | None] = [float(r["update_s"]) if _is_finite(r.get("update_s")) else None for r in rows]

    tb_dec_accs: list[float | None] = [
        float(r["tb_decision_acc"]) * 100.0 if _is_finite(r.get("tb_decision_acc")) else None for r in rows
    ]
    tb_full_accs: list[float | None] = [
        float(r["tb_full_acc"]) * 100.0 if _is_finite(r.get("tb_full_acc")) else None for r in rows
    ]

    action_series: list[tuple[str, list[float | None], str]] = []
    for key, label, color in _ACTION_CHART_SPECS:
        ys = [
            float(r["action_fracs"][key]) * 100.0
            if (
                isinstance(r.get("action_fracs"), dict)
                and _is_finite(r["action_fracs"].get(key))
                and 0.0 <= float(r["action_fracs"][key]) <= 1.0
            )
            else None
            for r in rows
        ]
        action_series.append((label, ys, color))

    run_mode = str(rows[-1].get("mode", "bots")) if rows else "bots"
    if _is_pfsp_selfplay(rows):
        place_title = "Avg Placement (PFSP Self-Play vs Pool, Lower is Better)"
        train_place_label = "train_pfsp_place"
    elif run_mode == "mixed":
        place_title = "Avg Placement (4v4 Train vs 1v7 Greedy Eval, Lower is Better)"
        train_place_label = "train_4v4_place"
    elif run_mode == "selfplay":
        place_title = "Avg Placement (8-Seat Self-Play vs 1v7 Eval, Lower is Better)"
        train_place_label = "train_selfplay_place"
    else:
        place_title = "Avg Placement (1v7 Bots, Lower is Better)"
        train_place_label = "train_place"

    eval_hier_places = [
        float(r["eval_hier_avg_placement"]) if _is_finite(r.get("eval_hier_avg_placement")) else None for r in rows
    ]
    place_series: list[tuple[str, Sequence[float | None], str]] = [(train_place_label, places, "#38bdf8")]
    if any(v is not None for v in eval_places):
        place_series.append(("eval_1v7_place", eval_places, "#4ade80"))
    if any(v is not None for v in eval_hier_places):
        place_series.append(("eval_hier_place", eval_hier_places, "#22d3ee"))

    has_pfsp, pfsp_xs, pfsp_init, pfsp_min, pfsp_mean, _ = _extract_pfsp_series(rows)
    eval_records = load_eval_summaries(run_dir / "evals")

    place_hint = (
        "怎么看：训练桌内平均名次（1～8名，越低越好）。自博弈时对手同步变强，所以稳在 3.2～3.5 平线是正常的，看真进步请看右侧 PFSP 胜率和上方 R1/R2/R3。"
        if _is_pfsp_selfplay(rows)
        else "怎么看：训练桌平均名次（1.0=局局吃鸡，8.0=速八），越低越好；绿虚线 3.5 为前期及格门槛。"
    )
    charts = [
        _svg_line_chart(
            place_title,
            xs,
            place_series,
            y_min=1.0,
            y_max=8.0,
            target_y=3.5,
            target_label="Rung 1 Gate (3.5)",
            help_key="avg_placement",
            hint=place_hint,
        ),
    ]
    if has_pfsp:
        charts.append(
            _svg_line_chart(
                "PFSP Win Rate vs Opponent Pool (%)",
                pfsp_xs,
                [
                    ("vs init (L-600)", pfsp_init, "#38bdf8"),
                    ("pool_mean", pfsp_mean, "#4ade80"),
                    ("pool_min", pfsp_min, "#f87171"),
                ],
                y_min=0.0,
                y_max=100.0,
                target_y=50.0,
                target_label="Parity (50%)",
                val_fmt=".1f",
                unit="%",
                card_attr=' data-chart="pfsp-winrate"',
                help_key="pfsp_winrate",
                hint="怎么看：蓝线=打起跑线 L-600 胜率，绿线=打历史池均胜率，红线=打最难历史对手胜率。蓝线稳步高于 50% 虚线即稳定变强。",
            )
        )
    charts.extend([
        _svg_line_chart(
            "Top-4 & Top-1 Rates (%)",
            xs,
            [("top4 %", top4s, "#4ade80"), ("top1 %", top1s, "#facc15")],
            y_min=0.0,
            y_max=100.0,
            unit="%",
            help_key="top4_top1",
            hint="怎么看：前四率（绿线，进前四算上分）与吃鸡率（黄线，拿第一），越高越好；自博弈模式前四率 65%～75% 属健康。",
        ),
        _svg_line_chart(
            "Value Explained Variance & Placement Acc",
            xs,
            [("EV", evs, "#a78bfa"), ("p_acc", paccs, "#fb923c")],
            y_min=-0.2,
            y_max=1.05,
            help_key="explained_var",
            hint="怎么看：EV（紫线，裁判预测最终名次的准度，健康 >0.55，掉破 0.4 说明裁判估不准）；p_acc（橙线，辅助头直接猜中 1～8 名的准确率）。",
        ),
        _svg_line_chart(
            "Normalized Entropy (H / ln(K_valid), K>=2)",
            xs,
            [("norm_entropy", norm_ents, "#34d399")],
            y_min=0.0,
            y_max=1.0,
            target_y=0.12,
            target_label="Collapse Warning (0.12)",
            empty_text="Waiting for normalized entropy metrics...",
            help_key="norm_entropy",
            hint="怎么看：归一化策略熵（0=彻底死板，1=闭眼乱点），健康区间 0.15～0.35；跌破 0.12 虚线说明策略过早僵化不探索了。",
        ),
        _svg_line_chart(
            "Tavern Action Breakdown (%)",
            xs,
            action_series,
            y_min=0.0,
            y_max=100.0,
            val_fmt=".1f",
            unit="%",
            card_attr=' data-chart="action-breakdown"',
            empty_text="Waiting for action breakdown metrics...",
            help_key="action_breakdown",
            hint="怎么看：全 10 类操作占比（合计 100%）——Play/Mag(打牌/磁力)、Choose/Act(选英雄/饰品/发现/目标/激活)、Buy(买牌)、Hero/Gift(英雄技能/黑暗之赐/取消)、Move(调站位)、EndTurn(结束)、Refresh(刷新)、Freeze(冻结)、Sell(卖牌)、Upgrade(升本)。",
        ),
        _svg_line_chart(
            "TavernBench 30-Task Accuracy (%)",
            xs,
            [("decision_acc %", tb_dec_accs, "#38bdf8"), ("full_play_acc %", tb_full_accs, "#c084fc")],
            y_min=0.0,
            y_max=100.0,
            unit="%",
            empty_text="Waiting for periodic TavernBench evaluation...",
            help_key="r2_tavernbench",
            hint="怎么看：训练中抽查的 30 道残局速测题准确率（越高越好）；未开速测时请直接看上方完整的 288 题 R2 考分。",
        ),
        _svg_line_chart(
            "Policy Entropy & Approx KL",
            xs,
            [("entropy", ents, "#f472b6"), ("approx_kl x100", kls, "#2dd4bf")],
            help_key="approx_kl",
            hint="怎么看：粉线=原始策略熵；青线=单轮更新步幅（KL × 100），平稳在 0.2～2.0 说明更新稳健，飙太高会触发熔断保护。",
        ),
        _svg_line_chart(
            "Decisions / Game (Action-Loop Health Monitor)",
            xs,
            [("dec/game", dec_per_game_list, "#fbbf24")],
            y_min=0.0,
            target_y=600.0,
            target_label="Loop Warning (600)",
            help_key="dec_per_game",
            hint="怎么看：平均每局点多少下操作（正常 250～380）。飙破 600 虚线说明卡在免费动作死循环里，超 1500 会急停。",
        ),
        _svg_line_chart(
            "Throughput (dec/s) & Iteration Timing",
            xs,
            [("dec/s", fps_list, "#60a5fa")],
            y_min=0.0,
            help_key="throughput_timing",
            hint="怎么看：训练吞吐速度（每秒决策步数 dec/s，越高越快）；随着历史快照池变大，推理开销会让速度略有下降。",
        ),
    ])
    if any(v is not None and v > 0 for v in iter_s_list):
        charts.append(
            _svg_line_chart(
                "Iteration Duration Breakdown (seconds)",
                xs,
                [
                    ("total_s", iter_s_list, "#e2e8f0"),
                    ("rollout_s", roll_s_list, "#38bdf8"),
                    ("update_s", upd_s_list, "#f87171"),
                ],
                y_min=0.0,
                unit="s",
                help_key="throughput_timing",
                hint="怎么看：每轮耗时拆解（秒）——白线=整轮总耗时，蓝线=对局采样 rollout_s，红线=神经网络更新 update_s。",
            )
        )

    dpg = summary["decisions_per_game"]
    dpg_cls = "warn" if (dpg is not None and dpg > 600.0) else ""
    nent = summary.get("norm_entropy")
    nent_cls = "warn" if (nent is not None and nent < 0.12) else ""
    place_str = f"{summary['avg_placement']:.2f}" if summary["avg_placement"] is not None else "-"
    best_str = f"best {summary['best_placement']:.2f}" if summary["best_placement"] is not None else "-"
    top4_str = f"{summary['top4_rate'] * 100:.1f}%" if summary["top4_rate"] is not None else "-"
    top1_str = f"top1 {summary['top1_rate'] * 100:.1f}%" if summary["top1_rate"] is not None else "-"
    ev_str = f"{summary['explained_variance']:.3f}" if summary["explained_variance"] is not None else "-"
    nent_str = f"{nent:.3f}" if nent is not None else "-"
    ent_str = f"{summary['entropy']:.2f}" if summary["entropy"] is not None else "-"
    tb_str = f"{summary['tb_decision_acc'] * 100:.1f}%" if summary.get("tb_decision_acc") is not None else "-"
    eval_pl_str = (
        f"eval {summary['eval_avg_placement']:.2f}" if summary.get("eval_avg_placement") is not None else "no eval yet"
    )
    fps_str = f"{summary['decisions_per_sec']:.0f}/s" if summary["decisions_per_sec"] is not None else "-"
    dpg_str = f"{dpg:.0f}/g" if dpg is not None else "-"

    health_banner = _render_health_banner(summary)
    task_brief_html = _render_task_brief_section(
        run_dir.name,
        summary.get("task_brief") if isinstance(summary.get("task_brief"), dict) else infer_task_brief(run_dir.name, metrics_rows=rows),
        page_kind="train",
    )
    gpu_section_html = _render_gpu_monitor_section(
        run_dir.name,
        summary.get("gpu_ids") or [],
        rows,
        resource_samples,
    )
    eval_section_html = _render_eval_progress_section(
        run_dir.name,
        eval_records,
        rows,
        include_pfsp_chart=False,
        show_standalone_link=True,
    )
    stage2c_section_html = _render_stage2c_library_section(rows)
    quoted_run = urllib.parse.quote(run_dir.name, safe="")
    gpu_hdr_path = f"/runs/{quoted_run}/gpu.html" if run_dir.name.endswith(".gpu") else f"/runs/{quoted_run}.gpu.html"
    gpu_header_link = (
        f' | <a href="{html.escape(gpu_hdr_path)}" '
        f'onclick="location.href=this.getAttribute(\'href\')+location.search;return false;">GPU Monitor</a>'
    )
    eval_header_link = ""
    if eval_records or has_pfsp:
        eval_hdr_path = f"/runs/{quoted_run}/evals.html"
        eval_header_link = (
            f' | <a href="{html.escape(eval_hdr_path)}" '
            f'onclick="location.href=this.getAttribute(\'href\')+location.search;return false;">R1/R2/R3 Evals</a>'
        )
    log_tail = html.escape(read_log_tail(run_dir / "train.log", max_lines=log_tail_lines))

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30">
<title>{html.escape(page_title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family: -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f141e; color:#e5e7eb; }}
  .wrap {{ max-width:1240px; margin:0 auto; padding:16px; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline; gap:8px; margin-bottom:12px; border-bottom:1px solid #242c3c; padding-bottom:10px; }}
  h1 {{ font-size:20px; margin:0; color:#f8fafc; }}
  .meta {{ font-size:12px; color:#94a3b8; }}
  .banner {{ border-radius:10px; padding:12px 14px; margin-bottom:14px; border:1px solid #242c3c; background:#161d2b; }}
  .banner.ok {{ border-color:#15803d; background:#0d1f17; }}
  .banner.wait {{ border-color:#2563eb; background:#0f1a2e; }}
  .banner.warn {{ border-color:#d97706; background:#231b0e; }}
  .banner.halt {{ border-color:#dc2626; background:#281115; }}
  .b-top {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; letter-spacing:0.4px; }}
  .pill-healthy {{ background:#16a34a; color:#fff; }}
  .pill-waiting_gpu {{ background:#2563eb; color:#fff; }}
  .pill-warning {{ background:#d97706; color:#111827; }}
  .pill-halted {{ background:#dc2626; color:#fff; }}
  .pill-st {{ background:#242c3c; color:#cbd5e1; }}
  .b-reason {{ font-size:13px; color:#e2e8f0; }}
  .b-note {{ font-size:12px; color:#93c5fd; margin-top:6px; }}
  .b-alerts {{ margin:8px 0 0 0; padding-left:18px; font-size:12px; line-height:1.5; }}
  .b-alerts li {{ margin-bottom:4px; }}
  .al-sug {{ color:#cbd5e1; opacity:0.9; margin-top:2px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-bottom:16px; }}
  .kpi {{ background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:12px; }}
  .kpi .lbl {{ font-size:11px; color:#94a3b8; text-transform:uppercase; }}
  .kpi .val {{ font-size:21px; font-weight:700; margin-top:4px; color:#f8fafc; }}
  .kpi .sub {{ font-size:11px; color:#94a3b8; margin-top:2px; }}
  .kpi.warn {{ border-color:#f59e0b; }}
  .kpi.warn .val {{ color:#fbbf24; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:12px; }}
  .card {{ background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:12px; }}
  .card-hd {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px; }}
  .card h3 {{ font-size:13px; margin:0; color:#cbd5e1; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:10px; font-size:11px; color:#cbd5e1; }}
  .leg i {{ display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:4px; vertical-align:middle; }}
  svg.chart {{ width:100%; height:auto; display:block; }}
  .empty {{ padding:36px 12px; text-align:center; color:#64748b; font-size:13px; }}
  .logbox {{ margin-top:14px; background:#0b0f17; border:1px solid #242c3c; border-radius:10px; padding:12px; }}
  .logbox h3 {{ font-size:13px; margin:0 0 8px 0; color:#cbd5e1; }}
  pre {{ margin:0; font-size:11px; line-height:1.45; color:#cbd5e1; overflow-x:auto; max-height:360px; white-space:pre-wrap; word-break:break-word; }}
  a {{ color:#38bdf8; text-decoration:none; }}
  .gpu-section {{ margin-bottom:16px; background:#121824; border:1px solid #243044; border-radius:12px; padding:14px; }}
  .gpu-sec-hd {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; }}
  .gpu-sec-title {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; }}
  .gpu-sec-title h2 {{ font-size:15px; margin:0; color:#f8fafc; }}
  .gpu-badge {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:11px; font-weight:700; background:#1e3a5f; color:#7dd3fc; }}
  .gpu-sec-right {{ display:flex; flex-wrap:wrap; align-items:center; gap:12px; }}
  .gpu-host {{ font-size:12px; color:#94a3b8; }}
  .gpu-host b {{ color:#e2e8f0; }}
  .gpu-open-link {{ font-size:12px; font-weight:600; padding:4px 10px; border-radius:7px; background:#1b283d; border:1px solid #2e4363; color:#7dd3fc; }}
  .gpu-open-link:hover {{ border-color:#38bdf8; color:#e0f2fe; }}
  .gpu-cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:10px; margin-bottom:12px; }}
  .gpu-card {{ background:#161d2b; border:1px solid #242c3c; border-top:3px solid #38bdf8; border-radius:10px; padding:11px 12px; }}
  .gpu-card-hd {{ display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:8px; }}
  .gpu-name {{ font-size:13px; font-weight:700; color:#f8fafc; display:inline-flex; align-items:center; gap:6px; }}
  .gpu-dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; }}
  .gpu-hd-right {{ display:inline-flex; align-items:center; gap:6px; }}
  .gpu-util-val {{ font-size:18px; font-weight:800; color:#f8fafc; }}
  .gpu-pill-warn {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:10px; font-weight:700; background:#dc2626; color:#fff; }}
  .gpu-metric-row {{ display:flex; justify-content:space-between; align-items:center; font-size:11px; color:#cbd5e1; margin-top:6px; margin-bottom:4px; }}
  .gpu-muted {{ color:#94a3b8; }}
  .gpu-bar {{ width:100%; height:6px; border-radius:999px; background:#232b3b; overflow:hidden; }}
  .gpu-bar-fill {{ height:100%; border-radius:999px; }}
  .gpu-foot {{ display:flex; justify-content:space-between; align-items:center; font-size:11px; color:#94a3b8; margin-top:9px; padding-top:7px; border-top:1px solid #222a3a; }}
  .gpu-foot b {{ color:#e2e8f0; }}
  .gpu-temp-warm {{ color:#fbbf24; }}
  .gpu-temp-hot {{ color:#f87171; }}
  .gpu-wave-card {{ margin-bottom:12px; }}
  .gpu-iter-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:10px; }}
  {_TASK_BRIEF_CSS}
  {_EVAL_PROGRESS_CSS}
  {_GLOSSARY_CSS}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{html.escape(page_title)}</h1>
    <div class="meta">Updated: {html.escape(summary['updated_at_cn'])} | Auto-refresh 30s{gpu_header_link}{eval_header_link} | <a href="/" onclick="location.href='/'+location.search;return false;">All Runs</a></div>
  </header>
  {task_brief_html}
  {health_banner}
  <section class="kpis">
    <div class="kpi"><div class="lbl">Iteration<span class="cn-lbl">训练轮次</span>{_help_dot("iteration_elapsed")}</div><div class="val">{summary['iteration']}</div><div class="sub">{summary['total_decisions']:,} dec</div></div>
    <div class="kpi"><div class="lbl">Elapsed<span class="cn-lbl">已跑时长</span>{_help_dot("iteration_elapsed")}</div><div class="val">{format_duration(summary['elapsed_s'])}</div><div class="sub">{summary.get('world_size', 1)} GPU ({html.escape(str(summary.get('precision', 'fp32')))})</div></div>
    <div class="kpi"><div class="lbl">Avg Placement<span class="cn-lbl">训练名次↓</span>{_help_dot("avg_placement")}</div><div class="val">{place_str}</div><div class="sub">{best_str} (goal &le; 3.5)</div></div>
    <div class="kpi"><div class="lbl">Top-4 Rate<span class="cn-lbl">前四率↑</span>{_help_dot("top4_top1")}</div><div class="val">{top4_str}</div><div class="sub">{top1_str}</div></div>
    <div class="kpi"><div class="lbl">TavernBench<span class="cn-lbl">残局考分↑</span>{_help_dot("r2_tavernbench")}</div><div class="val">{tb_str}</div><div class="sub">{eval_pl_str}</div></div>
    <div class="kpi {nent_cls}"><div class="lbl">Norm Entropy<span class="cn-lbl">多样性</span>{_help_dot("norm_entropy")}</div><div class="val">{nent_str}</div><div class="sub">raw ent {ent_str}</div></div>
    <div class="kpi"><div class="lbl">Explained Var<span class="cn-lbl">裁判准度↑</span>{_help_dot("explained_var")}</div><div class="val">{ev_str}</div><div class="sub">fps {fps_str}</div></div>
    <div class="kpi {dpg_cls}"><div class="lbl">Dec / Game<span class="cn-lbl">每局步数</span>{_help_dot("dec_per_game")}</div><div class="val">{dpg_str}</div><div class="sub">halt &gt; 1500 x3</div></div>
  </section>
  {gpu_section_html}
  {eval_section_html}
  {stage2c_section_html}
  <section class="grid">
    {"".join(charts)}
  </section>
  <section class="logbox">
    <h3>Recent train.log (last {log_tail_lines} lines)</h3>
    <pre>{log_tail}</pre>
  </section>
</div>
{_render_glossary_widget()}
</body>
</html>
"""
    return doc, summary


def write_dashboard(run_dir: Path, title: str | None = None) -> tuple[Path, str, dict[str, Any]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    doc, summary = render_dashboard_html(run_dir, title=title)
    target = run_dir / "dashboard.html"
    tmp = run_dir / f".dashboard.{os.getpid()}.tmp.html"
    tmp.write_text(doc, encoding="utf-8")
    os.replace(tmp, target)
    return target, doc, summary


def _build_dashboard_opener() -> urllib.request.OpenerDirector:
    no_proxy = os.environ.get("AUTOTAVERN_DASHBOARD_NO_PROXY", "1").strip().lower() not in ("0", "false", "no")
    return (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if no_proxy
        else urllib.request.build_opener()
    )


def _derive_eval_upload_url(push_url: str) -> str:
    parsed = urllib.parse.urlparse(push_url)
    path = parsed.path or "/upload"
    if path.endswith("/upload"):
        new_path = path[: -len("/upload")] + "/upload_eval"
    else:
        new_path = path.rstrip("/") + "/upload_eval"
    return urllib.parse.urlunparse(parsed._replace(path=new_path))


def _derive_worker_upload_url(push_url: str) -> str:
    parsed = urllib.parse.urlparse(push_url)
    path = parsed.path or "/upload"
    if path.endswith("/upload"):
        new_path = path[: -len("/upload")] + "/upload_worker"
    else:
        new_path = path.rstrip("/") + "/upload_worker"
    return urllib.parse.urlunparse(parsed._replace(path=new_path))


def push_dashboard_if_configured(
    run_dir: Path,
    html_content: str,
    summary: dict[str, Any],
    timeout_s: float = 8.0,
) -> bool:
    """Best-effort HTTP POST push to a private dashboard receiver (with gzipped metrics.jsonl); never raises."""
    url = os.environ.get("AUTOTAVERN_DASHBOARD_PUSH_URL", "").strip()
    if not url:
        return False
    token = os.environ.get("AUTOTAVERN_DASHBOARD_TOKEN", "").strip()
    body_obj: dict[str, Any] = {"run_name": run_dir.name, "html": html_content, "summary": summary}

    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        try:
            raw_metrics = metrics_path.read_bytes()
            if raw_metrics:
                gz = gzip.compress(raw_metrics, compresslevel=6)
                if len(gz) <= 3 * 1024 * 1024:
                    body_obj["metrics_jsonl_gz_b64"] = base64.b64encode(gz).decode("ascii")
        except OSError:
            pass

    payload = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if token:
        headers["X-Auth-Token"] = token
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    opener = _build_dashboard_opener()
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[dashboard] Push failed (non-fatal): {exc}", flush=True)
        return False


def push_eval_json_if_configured(
    run_name: str,
    eval_data: dict[str, Any],
    timeout_s: float = 8.0,
) -> bool:
    """Best-effort HTTP POST push of standalone eval_bench JSON to the private VPS receiver; never raises."""
    push_url = os.environ.get("AUTOTAVERN_DASHBOARD_PUSH_URL", "").strip()
    if not push_url:
        return False
    url = _derive_eval_upload_url(push_url)
    token = os.environ.get("AUTOTAVERN_DASHBOARD_TOKEN", "").strip()
    payload = json.dumps({"run_name": run_name, "eval": eval_data}, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if token:
        headers["X-Auth-Token"] = token
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    opener = _build_dashboard_opener()
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[dashboard] Eval JSON push failed (non-fatal): {exc}", flush=True)
        return False


def push_side_worker_status_if_configured(
    *,
    worker_name: str,
    state: str,
    n_gpus: int,
    gpus: Sequence[int] | None = None,
    kind: str = "task",
    target_run: str | None = None,
    detail: str = "",
    summary: str = "",
    launch: int = 0,
    rc: int | None = None,
    reason: str = "",
    timeout_s: float = 5.0,
) -> bool:
    """Best-effort HTTP POST push of side-worker queue/lifecycle status to the VPS receiver; never raises."""
    try:
        push_url = os.environ.get("AUTOTAVERN_DASHBOARD_PUSH_URL", "").strip()
        if not push_url:
            return False
        url = _derive_worker_upload_url(push_url)
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            print(f"[dashboard] Side-worker status push skipped (invalid URL scheme/host)", flush=True)
            return False
        token = os.environ.get("AUTOTAVERN_DASHBOARD_TOKEN", "").strip()
        body: dict[str, Any] = {
            "worker_name": str(worker_name),
            "state": str(state),
            "n_gpus": int(n_gpus),
            "gpus": [int(g) for g in (gpus or ())],
            "kind": str(kind),
            "detail": str(detail)[:200],
            "launch": int(launch),
            "updated_at": time.time(),
        }
        if target_run:
            body["target_run"] = str(target_run)
        if summary:
            body["summary"] = str(summary).strip()[:240]
        if rc is not None:
            body["rc"] = int(rc)
        if reason:
            body["reason"] = str(reason)[:200]
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if token:
            headers["X-Auth-Token"] = token
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        opener = _build_dashboard_opener()
        with opener.open(req, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except Exception as exc:
        print(f"[dashboard] Side-worker status push failed (non-fatal): {exc}", flush=True)
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate (and optionally push) training dashboard HTML")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    path, doc, summary = write_dashboard(run_dir, title=args.title)
    print(f"Wrote dashboard: {path}")
    if args.push:
        ok = push_dashboard_if_configured(run_dir, doc, summary)
        print(f"Push status: {'OK' if ok else 'SKIPPED_OR_FAILED'}")


if __name__ == "__main__":
    main()
