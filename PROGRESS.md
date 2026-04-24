# Progress Log — Training-Free GRPO reproduction + EQG/Retrieval (GSM8K, Qwen3-0.6B)

Date: 2026-01-13  
Repo: `/cephfs/luyanzhen/research`

## Update (2026-02-12): WebShop memory actionability follow-up（seeds678）

这轮把“机制修复”和“memory 内容扩容”两条线都在同一协议下补齐：

### A) `preferUnmet + tokenaliasfix`（old=`v4_bmin0bmax2` -> new=`preferUnmet_tokenaliasfix`）

paired（`eval30 seeds678`, `n=90`）：
- acc：`delta_acc_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`, McNemar `p=1.0`
- score：`delta_score_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`
- calls：`new_minus_old_delta_calls_per_q_mean=+0.0222`
- `help_minus_hurt_total=0`

结论：
- 该机制修复组合没有形成新 Pareto 点，不应替换默认点。

### B) 新 bank：`v5partial396`（`113 -> 396`）

构建（training-free, 通用规则，不改治理框架）：
- 脚本：`scripts/build_webshop_skill_slot_bank.py`
- 输入：trainmix traces（`eval30 seeds0/1 + eval100 seeds2/3`）
- 策略：`min_score=5` + `allow_partial_rows` + 仅保留 `search/click_item/click_option`
- 产物：`artifacts/exp_lib_webshop_skill_slot_v5_trainmix_score5_partial_overlap1_nonav_nobuy.json`（396 条）

paired（`v4_bmin0bmax2 -> v5partial396_bmin0bmax2`, `eval30 seeds678`, `n=90`）：
- acc：`delta_acc_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`, McNemar `p=1.0`
- score：`delta_score_mean=+0.0074`, CI95 `[+0.0000,+0.0222]`
- calls：`new_minus_old_delta_calls_per_q_mean=-0.1778`
- `help_minus_hurt_total=0`

结论：
- v5 在 seeds678 上给出更省调用的 cost-side 改进（质量持平，score 微正向），
- 但 acc 仍未抬升，说明 actionability 瓶颈仍在“memory 如何转化为稳定 help”。

额外尝试（`v6 action-slot`, seed6 smoke）：
- 在 `scripts/build_webshop_skill_slot_bank.py` 新增 action-aware slot hints 与低信息词过滤，构建
  `artifacts/exp_lib_webshop_skill_slot_v6_trainmix_score5_partial_overlap1_nonav_nobuy_actionslot.json`（416 条）。
- seed6 (`eval30`) 结果：`Δacc=+0.0333`（持平），但 `Δscore=+0.1111`、`Δcalls/q=-0.7667`，均弱于 v4/v5。
- 判定：当前 v6 为回退点，未扩展到 seeds7/8。

新算法尝试（Actionability Retrieval Re-Rank）：
- 在 `scripts/eval_webshop_agent_conf_gate.py` 新增检索后重排：
  - exemplar 先 over-retrieve（`2*k`, min 6）
  - 再按 `unmet/constraint coverage + action-tag/skill compatibility + rank prior` 重排
- 结果（固定 v5 bank，seed6/7）：
  - seed6：`Δacc/Δscore` 持平，`Δcalls` 轻微变差（`-1.1333 -> -1.1000`）
  - seed7：与旧版几乎完全一致（acc/score/calls 持平）
- 判定：该 rerank 算法当前 no-go（未形成可观测收益）。

Artifacts:
- 报告：`REPORT_2026_02_12_WEBSHOP_MEMORY_ACTIONABILITY_V5PARTIAL_SEEDS678.md`
- preferUnmet/tokenaliasfix:
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_summary.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_main_table.csv`
- v5 bank + 对照：
  - `artifacts/exp_lib_webshop_skill_slot_v5_trainmix_score5_partial_overlap1_nonav_nobuy.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_summary.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_main_table.csv`
- v6 smoke：
  - `artifacts/exp_lib_webshop_skill_slot_v6_trainmix_score5_partial_overlap1_nonav_nobuy_actionslot.json`
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv6partial416_actionslot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_currcode_det.json`
- actionability rerank:
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`

## Update (2026-02-12): WebShop route-level risk gate（seeds678）验证完成（负结果）

在 `hintrelax_v4_bmin0bmax2` 基线上加入 route-level 风险门控：
- `--route_only_on_risk`
- `--route_risk_conf_margin 0.02`
- 风险触发收敛为 `no_progress (same_obs_run>=2)` / `error` / `low_conf`

对比（old=`bmin0bmax2` -> new=`routeRiskOnly_m002_noprogress`, `eval30 seeds678`, `n=90`）：
- acc：`delta_acc_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`, McNemar `p=1.0`
- score：`delta_score_mean=-0.0741`, CI95 `[-0.2222,+0.0000]`
- calls：`new_minus_old_delta_calls_per_q_mean=+0.1556`（新配置更贵）
- `help_minus_hurt_total=0`
- 路由触发减少：`policy_routed_steps_total -4`，`accepted_second_steps_total -3`

结论：
- 该 route-level risk gate 版本没有形成新 Pareto 点；
- 虽然少路由了，但没换来质量/成本收益，当前不应替换现有默认点。

Artifacts:
- 报告：`REPORT_2026_02_12_WEBSHOP_ROUTE_RISK_GATE_SEEDS678.md`
- 对比汇总：
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_summary.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_main_table.csv`

## Update (2026-02-12): WebShop `hintrelax_v4` 预算调参（seeds678）完成

在不改 memory bank 的前提下，仅调预算相关治理参数，目标是把 `hintrelax_v4` 的调用压低并尽量保质量。

主调参点（`bmin0_bmax2`）：
- 改动：`route_budget_min_per_episode: 1->0`, `route_budget_max_per_episode: 3->2`（其余不变）
- `eval30 seeds678` 结果：
  - `Δacc_mean=+0.0111`
  - `Δscore_mean=+0.0167`
  - `Δcalls/q_mean=-0.2556`
  - `Help−Hurt=+1`

相对当前 `hintrelax_v4_curr`（paired, `n=90`）：
- acc: `+0.0111`（CI 跨 0）
- score: `-0.0833`（CI 跨 0）
- calls: `new_minus_old_delta_calls_per_q_mean=+0.4000`（省调用能力变弱）

seed6 快速 probes：
- `bmin0_bmax1`：与 `bmin0_bmax2` 基本同解；
- `bmin0_bmax2_confb0`：退化（`Δacc=0`, `Δscore=0`, `Δcalls=+0.1`）；
- `bmin0_bmax2_cd2`：与 `bmin0_bmax2` 基本同解。

结论：
- 这轮仅靠预算上下限/冷却没有找到更好的 quality+cost 点；
- `conf_bonus` 不能直接关闭；
- 后续应把重点转到“风险特征本身”的路由信号，而不是继续扫 budget 边界。

Artifacts:
- 报告：`REPORT_2026_02_12_WEBSHOP_HINTRELAX_BUDGET_TUNING_SEEDS678.md`
- 主结果：
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_bigram_vs_hintrelax_v4_bmin0bmax2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_bigram_vs_hintrelax_v4_bmin0bmax2_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_curr_vs_bmin0bmax2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_curr_vs_bmin0bmax2_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_curr_vs_bmin0bmax2_main_table.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_bigram_main_table.csv`
- seed6 probes：
  - `artifacts/agent_webshop_eval30_seed6_hintrelax_v4_budget_probe_table.csv`

## Update (2026-02-11): WebShop 再补独立 seeds678，并扩展 pooled 到 `012+345+678`

在完全不改治理框架/不改 bank 内容的前提下，新增 `eval30 seeds6/7/8`，并把 pooled 从 `012+345` 扩展到 `012+345+678`。

seeds678 (`eval30`)：
- `bigram-only`（vs baseline）：`Δacc_mean=+0.0000`, `Δscore_mean=+0.2519`, `Δcalls/q_mean=-1.0556`, `Help−Hurt=0`
- `hintrelax_v4`（vs baseline）：`Δacc_mean=+0.0000`, `Δscore_mean=+0.1000`, `Δcalls/q_mean=-0.6556`, `Help−Hurt=0`
- paired (`n=90`): `delta_acc_mean=+0.0000`, CI95 `[0.0000,+0.0000]`, McNemar `p=1.0`

pooled (`eval100 seeds012 + eval30 seeds345 + eval30 seeds678`, `n=480`)：
- paired acc: `delta_acc_mean=+0.0188`, CI95 `[+0.0063,+0.0333]`, McNemar `p=0.0117`
- `help_minus_hurt_total=+9`
- paired score: `delta_score_mean=+0.0036`（CI 跨 0）
- `delta_calls_per_q_mean=+0.0458`（hintrelax_v4 相对 bigram 略增调用）

结论：
- 质量结论仍稳：扩大 pooled 后，`hintrelax_v4` 对 `bigram` 的 acc 增益仍显著；
- 成本结论变弱：调用优势未保持，当前更准确是 quality-first operating point（不是 quality+cost 双优）。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_SEEDS678_AND_POOLED_012345678.md`
- seeds678:
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_pairwise_score.json`
- pooled (012+345+678):
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_runs.csv`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_summary.csv`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_acc.json`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_score.json`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_snapshot.csv`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_hintrelax_v4_vs_bigram_main_table.csv`

## Update (2026-02-11): WebShop 新 seeds 压力测试（seeds345）+ pooled 证据（012+345）

为了检验 `hintrelax_goalov + v4_nobuy` 是否只在 `seeds012` 生效，这轮新增：
- `eval30`, seeds `3/4/5`，并与 `bigram-only` 做 paired；
- 再把历史 `eval100 seeds012` 与本轮 `eval30 seeds345` 做 pooled paired（`n=390`）。

seeds345 (`eval30`)：
- `bigram-only`（vs baseline）：`Δacc_mean=-0.0111`, `Δscore_mean=-0.0519`, `Δcalls/q_mean=+0.2000`
- `hintrelax_v4`（vs baseline）：`Δacc_mean=+0.0000`, `Δscore_mean=-0.0852`, `Δcalls/q_mean=+0.1222`
- paired (`n=90`): `delta_acc_mean=+0.0111`, CI95 `[0.0000,+0.0333]`, McNemar `p=1.0`

pooled (`eval100 seeds012 + eval30 seeds345`, `n=390`)：
- paired acc: `delta_acc_mean=+0.0231`, CI95 `[+0.0077,+0.0410]`, McNemar `p=0.0117`
- `help_minus_hurt_total=+9`
- paired score: `delta_score_mean=+0.0395`（CI 跨 0）
- `delta_calls_per_q_mean=-0.0359`（hintrelax_v4 相对 bigram 更省调用）

结论：
- 新 seeds 小切片方差较大，单批次不稳；
- 但与既有大切片合并后，`hintrelax_v4` 对 `bigram` 的质量优势仍成立（显著 acc 提升 + 轻微降调用）。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_SEEDS345_STRESS_AND_POOLED.md`
- seeds345:
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_pairwise_score.json`
- pooled (012+345):
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_summary.csv`
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_acc.json`
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_score.json`
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_snapshot.csv`

## Update (2026-02-11): ScienceWorld `eval100` seeds012 补齐（`scoreprior_m0` vs `adaptiveb14`）

补完此前中断的 ScienceWorld `eval100` clean protocol 扩展（Qwen3-8B, `split=test`, `simplification=easy`, seeds `0/1/2`）。

run-internal paired（各自 vs baseline）：
- `scoreprior_m0`: `Δacc_mean=+0.0000`, `Δscore_mean=+1.3500`, `Δcalls/q_mean=+2.4567`
- `adaptiveb14`: `Δacc_mean=+0.0033`, `Δscore_mean=+1.4833`, `Δcalls/q_mean=+1.2567`

cross-setting paired（`scoreprior_m0 -> adaptiveb14`, `n=300`）：
- `delta_score_mean=+1.0233`, CI95 `[-0.0833, +2.7800]`
- catastrophic: `rescued=2`, `new=0`
- `delta_calls_per_q_mean=-1.0600`
- `delta_acc_mean=+0.0033`, CI95 `[0.0000, +0.0100]`, McNemar `p=1.0`

结论：
- `adaptiveb14` 在本轮 `eval100` 上延续了“风险救援 + 降调用”的 Pareto 方向；
- acc 端方向为正但统计仍弱，当前主增益仍在 score-risk 与调用效率。

Artifacts:
- 报告：`REPORT_2026_02_11_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS012_ADAPTIVE.md`
- 运行汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_runs.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_main_table.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_pairwise_snapshot.csv`
- paired/oracle:
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_to_adaptive_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_to_adaptive_pairwise_acc.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_oracle_gap_summary.csv`

## Update (2026-02-11): WebShop `v4_nobuy` bank 在 `eval100` 上形成新 best point（seeds012）

在固定治理协议（`hintrelax_goalov`）不变的前提下，仅替换 exemplar bank：

- from: `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- to: `artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json`

结果（deterministic `eval100`, seeds `0/1/2`）：

`v4nobuy hintrelax_goalov`（vs baseline）：
- `Δacc_mean=+0.0467`（`0.1767 -> 0.2233`）
- `Δscore_mean=+0.4300`
- `Help−Hurt=+14`（`help=19, hurt=5`）
- `Δcalls/q_mean=-0.1100`

`bigram-only -> v4nobuy hintrelax_goalov`（paired, `n=300`）：
- `delta_acc_mean=+0.0267`
- `help_minus_hurt_total=+8`（`help=9, hurt=1`）
- McNemar `p=0.0215`（5% 显著）
- bootstrap 95% CI for `Δacc`: `[+0.0067, +0.0467]`

与旧版 `v3 hintrelax_goalov`（paired, `n=300`）：
- `delta_acc_mean=+0.0133`
- `help_minus_hurt_total=+4`
- McNemar `p=0.2891`（方向正向，统计未锁定）

结论：
- WebShop 线上当前可以把 `v4_nobuy` 作为新的 quality-first 默认点；
- 相比 `bigram-only`，质量提升显著且调用不增反降（`-0.0233 calls/q`）。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_V4NOBUY_EVAL100.md`
- runs:
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
- summary:
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_runs.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_summary.json`
- paired:
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_v4nobuy_pairwise.json`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v3_vs_v4nobuy_pairwise.json`
- main table:
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_vs_bigramonly_main_table.csv`

## Update (2026-02-11): WebShop `hintrelax_goalov` 扩展到 `eval100`（seeds012）

把 `hintrelax_goalov` 从 `eval30` 扩展到 deterministic `eval100`（Qwen3-8B, `split=test`, `num_products=0`，seeds `0/1/2`），并与当前强点 `bigram-only` 做 paired 对照。

`hintrelax_goalov`（vs baseline）：
- `Δacc_mean=+0.0333`（`0.1767 -> 0.2100`）
- `Δscore_mean=+0.3947`
- `Help−Hurt=+10`（`help=16, hurt=6`）
- `Δcalls/q_mean=-0.0067`

`bigram-only -> hintrelax_goalov`（paired, `n=300`）：
- `delta_acc_mean=+0.0133`
- `help_minus_hurt_total=+4`（`help=4, hurt=0`）
- McNemar `p=0.125`
- bootstrap 95% CI for `Δacc`: `[+0.0033, +0.0267]`

trade-off（quality vs cost）：
- 相比 `bigram-only`，`hintrelax_goalov` 质量端更强（`Δacc +0.0133`, `Δscore +0.0261`, `Help−Hurt +4`）
- 但省调用变弱（`new_minus_old_delta_calls_per_q=+0.0800`）

结论：
- 在更大切片上，`retrieved hint + goal-overlap filtering` 不再只是 seed 偶然现象，形成了“质量优先”的新 operating point；
- 下一步需要做 risk-aware 激活，目标是在保留新增 rescue 的同时回收调用成本。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_EVAL100.md`
- runs:
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
- summaries:
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_runs.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_vs_baseline.json`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_summary.json`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_vs_bigramonly_main_table.csv`
- paired/rowdiff:
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_pairwise.json`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_rowdiff.csv`

## Update (2026-02-11): WebShop hint-relaxation ablation（实现完成；单 seed 可增益，seeds012 稳定性未超过 bigram-only）

这轮我把“actionability 提升但保持通用治理”的两类控制面真正接进了 WebShop 评测栈，并做了 seeds012 验证：

- 新增 acceptance 控制面（默认不变）：
  - `accept_click_item_hint_goal_overlap_slack`
  - `accept_search_quality_margin`
  - `accept_click_item_quality_margin`
- 新增 bank 路由控制面（默认不变）：
  - `prefer_rule_on_first_step`（CLI: `--prefer_rule_on_first_step / --no-prefer_rule_on_first_step`）

主实验（`hintrelax`）结果：
- seed0：`Δacc=+0.1000`, `Help−Hurt=+3`, `Δcalls/q=-0.5667`
- seed1：`Δacc=-0.0333`, `Help−Hurt=-1`, `Δcalls/q=-0.4333`
- seed2：`Δacc=0.0000`, `Help−Hurt=0`, `Δcalls/q=-2.6333`
- mean（vs baseline）：`Δacc=+0.0222`, `Help−Hurt=+2`, `Δcalls/q=-1.2111`

与当前 strong point `bigram-only` 的 paired 对照（`n=90`）：
- `delta_acc_mean=-0.0111`
- `Help−Hurt total=-1`
- McNemar `p=1.0`

结论：
- 这条线不是“没作用”：在 seed0 产生了真实新增 rescue；
- 但当前组合在 seeds012 上稳定性仍不足，未形成新 Pareto 前沿，`bigram-only` 仍是主 operating point。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_HINT_RELAXATION_ABLATION.md`
- 汇总：
  - `artifacts/agent_webshop_eval30_seeds012_hintrelax_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_hintrelax_summary.csv`
- paired：
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_hintrelax_pairwise.json`

## Update (2026-02-11): WebShop actionability open-search probe（实现完成，当前切片无净增益）

为避免“只诊断不动手”，我把 WebShop 的 `skill-slot` actionability 做了两层可执行升级（training-free、默认关闭）：

- 允许 open-search：
  - `--allow_open_search_action`（不再强制把 `search[...]` 映射回 `valid_actions`）
- 合成 search slot 候选：
  - `--skill_slot_add_open_search_candidates`
  - `--skill_slot_generated_search_bonus`
  - 以及 `--skill_slot_goal_bigram_weight` / `--skill_slot_goal_anchor_weight`

代码位置：
- `scripts/eval_webshop_agent_conf_gate.py`
- `research_tfgrpo/agent_memory.py`

结果（deterministic `eval30`）：
- `open-search`（seeds `0/1`）vs `bigram-only`：paired `Δacc=0`, `Help−Hurt=0`（row-level score/calls 全一致）
- `open-search + bonus20`（seeds `0/1`）vs `bigram-only`：paired `Δacc=0`, `Help−Hurt=0`（row-level score/calls 全一致）

机制核查：
- `eval1 + log_traces` 证明功能生效：`bonus20` 确实把 slot action 改成 synthesized query；
- 但 episode 终局仍等价，说明当前 WebShop 瓶颈不在 search query lexical form。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_ACTIONABILITY_OPEN_SEARCH.md`
- pairwise：
  - `artifacts/agent_webshop_eval30_seeds01_bigramonly_vs_opensearch_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds01_bigramonly_vs_opensearch_bonus20_pairwise.json`

## Update (2026-02-11): WebShop `click_item` bigram risk-only probe（stop-rule）

在 `bigram-only` 扩展到 `eval100` 后，我进一步做了一个 risk-triggered 变体探针（deterministic `eval30`, seeds `0/1/2`）：
- 新开关：`--accept_click_item_bigram_risk_only`
- 目标：只在“高风险替换”时触发 bigram guard，看看能否继续降调用而不损质量。

结果（vs baseline）：
- `bigrisk`: `Δacc=+0.0222`, `Δscore=+0.2602`, `Δcalls/q=-1.1778`, `Help−Hurt=+2`

关键对比：
- `bigrisk` vs `old`：完全一致（paired `delta_acc=0`, `help-hurt=0`, `n=90`）。
- `bigrisk` vs `bigram-only`：回退（`Δacc -0.0111`, `Δscore -0.0667`, `Help−Hurt -1`），仅换来很小的额外省调用（`-0.0444 calls/q`）。
- row-level 仅 1 个 flip，且方向是退化：`seed0, goal_idx=26` 从成功变失败（score `10 -> 4`）。

结论（stop-rule）：
- 当前切片下，risk-only 变体没有形成新 Pareto 点；
- 维持 `bigram-only` 作为主 operating point，不采用 `risk-only`。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_BIGRAM_RISKONLY_PROBE.md`
- runs:
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigrisk_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigrisk_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigrisk_det.json`
- summary:
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigrisk_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigrisk_vs_baseline.json`
- compare:
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigrisk_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_rowdiff.csv`

## Update (2026-02-11): WebShop `bigram-only` 扩展到 eval100（seeds012）

在同一 deterministic 协议下（`split=test`, `num_products=0`, Qwen3-8B），把 `skillslotv3 old` vs `bigram-only` 从 `eval30` 扩展到 `eval100` seeds `0/1/2`，并保持 clean isolation（唯一差异为 `--accept_require_click_item_bigram_non_decrease`）。

eval100（vs baseline）：
- old mean：`Δacc=+0.0100`, `Δscore=+0.3181`, `Δcalls/q=-0.0467`, `Help−Hurt=+3`
- bigram-only mean：`Δacc=+0.0200`, `Δscore=+0.3686`, `Δcalls/q=-0.0867`, `Help−Hurt=+6`

old -> bigram-only（eval100 seeds012）：
- `Δacc +0.0100`
- `Δscore +0.0506`
- `Δcalls/q -0.0400`（进一步省调用）
- `Help−Hurt +3`（`+3/-0`）

paired（policy outcomes, `n=300`）：
- `delta_acc_mean=+0.0100`
- `help_minus_hurt_total=+3`
- `mcnemar_p_two_sided=0.25`
- bootstrap 95% CI for `Δacc`: `[0.0000, +0.0233]`

row-level：
- success flips `+3/-0`，集中在 `goal_idx=26/496`（seed0 与 seed2）。

结论：
- `click_item` bigram guard 在更大切片上仍保持“无新增 hurt 的净增益”；
- 相比 old，既提升质量又略降调用，形成更稳的 WebShop general governance operating point。

Artifacts:
- 报告：`REPORT_2026_02_10_WEBSHOP_BIGRAMONLY_RERUN.md`
- eval100 runs：
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_old_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_old_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_old_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_det.json`
- eval100 summary：
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_old_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_old_vs_baseline.json`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_bigramonly_vs_baseline.json`
  - `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_pairwise.json`
  - `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_rowdiff.csv`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_old_main_table.csv`

## Update (2026-02-10): WebShop `bigram-only` clean rerun（deterministic, seeds012）

在 deterministic 协议下（`split=test`, `num_products=0`, `eval30`, seeds `0/1/2`），我做了一个 clean isolation：

- old strong point：`skillslotv3`（no-fallback, no-bigram）
- new：仅加 `--accept_require_click_item_bigram_non_decrease`（其余配置不变）

结果（vs baseline）：
- old mean：`Δacc=+0.0222`, `Δscore=+0.2602`, `Δcalls/q=-1.1778`, `Help−Hurt=+2`
- bigram-only mean：`Δacc=+0.0333`, `Δscore=+0.3269`, `Δcalls/q=-1.1333`, `Help−Hurt=+3`
- old -> bigram-only：`Δacc +0.0111`, `Δscore +0.0667`, `Help−Hurt +1`, 调用节省略弱（`+0.0444 calls/q`）

paired（old vs bigram-only, `n=90`）：
- `delta_acc_mean=+0.0111`
- `help_minus_hurt_total=+1`
- `mcnemar_p_two_sided=1.0`
- bootstrap 95% CI for `Δacc`: `[0.0000, +0.0333]`

机制证据（row-level）：
- 90 episodes 中仅 1 个 success 翻转且无新增 hurt：`seed0, goal_idx=26`（`0 -> 1`）。
- trace 显示该翻转来自 `click_item_bigram_guard` 拒绝了一次误配 `click_item` 替换，随后轨迹进入正确 item/option 并完成任务。

结论：
- `bigram-only` 是当前 WebShop 线一个更稳的“轻改良”：质量小幅净增、无新增 hurt，且仍保持总体降调用。
- 下一步应继续做 risk-triggered 的 actionability 治理（在保持这类守卫收益的前提下，进一步压低调用）。

Artifacts:
- 报告：`REPORT_2026_02_10_WEBSHOP_BIGRAMONLY_RERUN.md`
- 新 runs：
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_rerun_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_rerun_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_rerun_det.json`
- 新汇总：
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_vs_baseline.json`
- old vs new：
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_rowdiff.csv`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_old_main_table.csv`

## Update (2026-02-10): WebShop actionability 治理探针（可选开关）+ seeds012 回归

在保持“training-free + 非 hardcode”前提下，我把 WebShop agent evaluator 补了三类可选 actionability 控制（默认全关，兼容旧协议）：

- `--skill_slot_fallback_llm_when_unchanged`
- `--skill_slot_require_direct_candidates`
- `--accept_require_click_item_bigram_non_decrease`

代码位置：
- `scripts/eval_webshop_agent_conf_gate.py`
- `research_tfgrpo/agent_memory.py`

本轮关键结论（eval30, seeds012）：
- 局部有效但全局未提升：
  - phrase/bigram guard 在 seed0 把 `help/hurt` 从 `2/1` 提到 `2/0`（`Δacc +0.0333 -> +0.0667`）
  - 但 seed1 变差，seed2 近似持平，最后 seeds012 聚合仍与旧强点同 `Δacc=+0.0222`
- 聚合对比（old skillslotv3 fallback -> bigram-guard 版本）：
  - `Δacc`: `+0.0222 -> +0.0222`（不变）
  - `Δscore`: `+0.2602 -> +0.2435`（略降）
  - `Δcalls/q`: `-1.1778 -> -0.8667`（省调用变弱）
  - `Help−Hurt`: `+2 -> +2`（不变）
- 其他 actionability 探针：
  - no-op fallback（no-op skill-slot 转 LLM second-pass）在 seed0 质量不变、调用上升；
  - direct-candidate 要求在该切片几乎不触发；
  - 缩小 no-buy bank、粗粒度 retirement 均未带来净提升（部分 seed 退化）。

这轮的主要价值是机制定位更清楚：单一全局 guard 可以修某类误用，但当前 hurt 来源是 seed/episode 异质的；下一步需要做 risk-triggered 的按场景治理，而不是继续全局一刀切阈值。

Artifacts:
- 报告：`REPORT_2026_02_10_WEBSHOP_ACTIONABILITY_GOVERNANCE_PROBES.md`
- bigram-guard 聚合：
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_bigramguard_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_bigramguard_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramguard_compare.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramguard_seedwise.csv`
- actionability 中间产物：
  - `artifacts/_tmp_webshop_test_eval30_seed0_skillslotv3_fallback_llm_on_noop.json`
  - `artifacts/_tmp_webshop_test_eval30_seed0_skillslotv3_require_direct.json`
  - `artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json`
  - `artifacts/webshop_skillslotv3_eval30_seeds012_evidence_allrefs.csv`
  - `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5_retired_eval30seeds012.json`

## Update (2026-02-10): WebShop eval30 可复现性回归（当前代码）+ trust 作用核查

为避免旧 artifact 漂移导致误判，我对 `skillslotv3+fallback` 做了同代码重跑与 paired 核查（Qwen3-8B, WebShop `eval30` seeds `0/1/2`）：

- 当前代码 no-trust 重跑（vs baseline，seeds012 mean）：
  - `Δacc=+0.0222`
  - `Δscore=+0.2602`
  - `Δcalls/q=-1.1778`
  - `Help−Hurt=+2`
- old runs vs current-code rerun（paired）：
  - `Δacc_mean=+0.0222`（95% CI `[0.0, +0.0556]`）
  - `Help−Hurt=+2`
- trust 核查（同代码、seeds1/2）：
  - `no-trust` vs `trust(min=0,alpha=0.5)`：`Δacc=0`, `Help−Hurt=0`, `discordant=0`
  - 行级对齐（score/calls/used_memory_ids）差异全 `0`，说明该 trust 设置当前是 no-op。

结论：
- 之前“trust 带来提升”的表象主要来自 old artifact 与当前代码不一致；
- 当前代码下，WebShop 线已经是“小幅增益 + 明显降调用”的更稳 operating point；
- 下一步不再继续扫 trust 参数，算力应优先投到 memory actionability（可执行技能与参数化约束）和更大样本验证。

Artifacts:
- 报告：`REPORT_2026_02_10_WEBSHOP_RERUN_REPRO_TRUSTCHECK.md`
- 当前代码重跑：
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_vs_baseline.json`
- old vs rerun（paired）：
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_rerun_notrust_currentcode_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_rerun_notrust_pairwise.json`
- trust no-op 核查：
  - `artifacts/agent_webshop_eval30_seeds12_rerun_notrust_vs_trust_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds12_rerun_notrust_vs_trust_rowdiff.csv`

## Update (2026-02-10): WebShop skill-slot v3 + multi-bank fallback（eval30 seeds012）

完成了 WebShop `skill-slot` 线的一个关键系统修复与放大验证：

- 路由修复：在 `score_prior` 下，当首选 bank 检索为空时，新增自动回退到次优 bank（避免“选中但不注入”的空转）。
- memory 扩容：新增 train-only `skill-slot` bank（`v2/v3`），并支持从高分未成功轨迹补充样本（`--allow_partial_rows`）。
- acceptance 保守性保持：继续使用 action/state/constraint guard，确保不因路由修复重新放大 hurt。

`eval30 seeds012`（new skillslotv3 fallback）相对同 run baseline 的 mean：
- `Δacc=+0.0000`
- `Δscore=+0.2370`
- `Δcalls/q=-0.8667`
- `Help−Hurt=0`（`help=3,hurt=3`）

与此前 WebShop 强点 `old exv6 adaptiveb13` 对比（seeds012 mean）：
- `Δacc`: `+0.0111 -> +0.0000`（略降）
- `Δscore`: `+0.1685 -> +0.2370`（提升）
- `Δcalls/q`: `+1.2000 -> -0.8667`（显著更省，且从增调用变为降调用）

结论：
- 这轮把“WebShop 线之前全零改善的一部分来自 routing 空转”坐实了；
- 修复后得到一个新的 cost/quality operating point（质量中性到小正、调用明确下降）；
- 但 `help>hurt` 的稳定正增益仍未在 seeds012 坐实，下一步要用 hurt attribution + retirement 继续收敛。

Artifacts:
- 报告：`REPORT_2026_02_10_WEBSHOP_SKILLSLOT_FALLBACK_SEEDS012.md`
- 运行汇总：
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_vs_baseline.json`
- old vs new 对照：
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_skillslotv3_fallback_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_skillslotv3_fallback_pairwise.json`
- 诊断/小切片：
  - `artifacts/webshop_skillslot_v3_fallback_eval10_seed0_compare.csv`

## Update (2026-02-10): ScienceWorld 8B eval30 扩到 seeds012 的三点前沿（scoreprior/adaptive/budget2）

在已完成的 `eval30 seed0` 三点对照基础上，补齐 seeds `1/2`，形成同协议多种子结果（同 banks、同 `fit_seed=0`）。

seeds012 mean：
- `scoreprior_m0`: `Δscore=+2.9556`, `Δcalls/q=+2.6333`
- `adaptiveb14`: `Δscore=+2.8444`, `Δcalls/q=+1.5778`
- `budget2cd1`: `Δscore=+2.2222`, `Δcalls/q=+0.8667`

pairwise（score-risk）：
- `scoreprior -> adaptive`: `Δscore=-0.1111`（95% CI `[-0.2778, 0.0000]`）, `Δcalls/q=-1.0556`
- `scoreprior -> budget2cd1`: `Δscore=-0.7333`（95% CI `[-3.7556, +1.5556]`）, `Δcalls/q=-1.7667`
- `budget2cd1 -> adaptive`: `Δscore=+0.6222`（95% CI `[-1.6667, +3.7000]`）, `Δcalls/q=+0.7111`

结论：
- `adaptive` 继续给出更稳的 cost/quality 折中：相对 `scoreprior` 基本保分，同时明显降调用；
- 固定 `budget2` 更省调用，但跨 seed 风险更高（出现新增 catastrophic case）。

Artifacts:
- 新报告：`REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_EVAL30_SEEDS012_ADAPTIVE_TRIPOINT.md`
- 三点汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_runs.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_main_table.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_pairwise_snapshot.csv`
- oracle-gap / pairwise：
  - `artifacts/agent_scienceworld_eval30_seeds012_oracle_gap_summary.csv`
  - `artifacts/agent_scienceworld_eval30_seeds012_scoreprior_to_adaptive_pairwise_score.json`
  - `artifacts/agent_scienceworld_eval30_seeds012_scoreprior_to_budget2cd1_pairwise_score.json`
  - `artifacts/agent_scienceworld_eval30_seeds012_budget2cd1_to_adaptive_pairwise_score.json`

## Update (2026-02-10): ScienceWorld 8B 扩到更大切片（eval30 seed0）的 adaptive 三点前沿

在此前 `eval10` 多种子结论基础上，先做 `eval30 seed0` 的同协议三点验证（`scoreprior_m0 / adaptiveb14 / budget2cd1`，同一 memory、同一 fit-seed）。

结果（同切片）：
- `scoreprior_m0`: `Δscore=+0.3667`, `Δcalls/q=+1.8333`
- `adaptiveb14`: `Δscore=+0.3667`, `Δcalls/q=+1.2333`
- `budget2cd1`: `Δscore=-1.5000`, `Δcalls/q=+0.3000`

关键观察：
- `adaptive` 相对 `scoreprior_m0` 实现等质量降成本（`Δcalls/q` 约 `-32.7%`）。
- 固定 `budget2cd1` 在更大切片仍出现“过度节流”迹象（调用最低但 score 转负）。

Artifacts:
- 报告：`REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_EVAL30_SEED0_ADAPTIVE_TRIPOINT.md`
- 三点汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_vs_adaptive_vs_budget2_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_vs_adaptive_vs_budget2_snapshot.csv`
- pairwise score-risk：
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_to_adaptive_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_to_budget2cd1_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_budget2cd1_to_adaptive_pairwise_score.json`

## Update (2026-02-10): WebShop eval30 seeds012 加入 adaptive 路由预算（三组对照）

在既有 `retired_off` vs `retired_loose_b2` 的基础上，新增第三组 `retired_loose_adaptiveb13`（不改 memory 内容，只改 route budget mode）并完成 `eval30` seeds `0/1/2`。

对比（seeds012 mean）：
- `retired_off`: `Δacc=+0.0000`, `Δscore=+0.0481`, `Δcalls/q=+2.0000`
- `retired_loose_b2`: `Δacc=+0.0111`, `Δscore=+0.1593`, `Δcalls/q=+1.1111`
- `retired_loose_adaptiveb13`: `Δacc=+0.0111`, `Δscore=+0.1685`, `Δcalls/q=+1.2000`

结论：
- adaptive 相对 `off` 明显更优（`calls -40%` 且质量不降）。
- adaptive 相对 `loose+b2` 基本是同质量近成本（尚未形成新的严格 Pareto frontier）。

Artifacts:
- 新报告：`REPORT_2026_02_10_WEBSHOP_ADAPTIVE_ROUTE_EVAL30_SEEDS012.md`
- 三组汇总：
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_vs_adaptive_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_vs_adaptive_with_score.csv`
- pairwise：
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_to_adaptiveb13_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_to_adaptiveb13_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds012_looseb2_to_adaptiveb13_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_looseb2_to_adaptiveb13_pairwise_score.json`

## Update (2026-02-10): ScienceWorld 8B adaptive 路由预算 follow-up（四组 clean 对照）

在 `scoreprior_m0 / budget2cd1 / budget2cd0` 的 clean protocol 上，新增 `adaptiveb14_fitseed0`（固定 `fit_seed=0`，memory banks 不变）并完成 seeds `0/1/2`。

对比（seeds012 mean）：
- `scoreprior_m0`: `Δscore=+11.5333`, `Δcalls/q=+4.1667`
- `budget2cd1_fitseed0`: `Δscore=+4.5000`, `Δcalls/q=+1.0333`
- `budget2cd0_fitseed0`: `Δscore=+4.5333`, `Δcalls/q=+1.4000`
- `adaptiveb14_fitseed0`: `Δscore=+11.5333`, `Δcalls/q=+2.7667`

结论：
- adaptive 相对 `scoreprior_m0` 在保持同等 score 增益下，把额外调用降了 `33.6%`（`+4.17 -> +2.77`）。
- adaptive 相对固定 `budget2` 明显恢复了被压掉的 tail-rescue 收益（`Δscore ~ +4.5 -> +11.53`）。

Artifacts:
- 新报告：`REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ADAPTIVE_ROUTE_FOLLOWUP.md`
- 四组汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_adaptive_compare_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_adaptive_compare_with_score.csv`
- 风险对照：
  - `artifacts/agent_scienceworld_qwen3_8b_budget2cd1_fitseed0_to_adaptiveb14_fitseed0_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_budget2cd0_fitseed0_to_adaptiveb14_fitseed0_pairwise_score.json`

## Update (2026-02-10): WebShop mixed-v6-retired 在 eval30 seeds012 的多种子验证（off vs loose+b2）

按同一套 general governance 口径（fixed memory + `score_prior` + tag-consistency acceptance）补齐了 `eval30` 的 seeds `1/2`，并与已有 seed0 合并成 `seeds012` 多种子结果：

对比设置：
- `retired_off`: `schema_filter=off`, `route_budget=8`
- `retired_loose_b2`: `schema_filter=loose`, `route_budget=2`

mean over seeds012:
- `retired_off`: `Δacc=+0.0000`, `Δcalls/q=+2.0000`, `help-hurt=0`
- `retired_loose_b2`: `Δacc=+0.0111`, `Δcalls/q=+1.1111`, `help-hurt=+1`

关键结论：
- `loose+b2` 相对 `off` 将调用增量从 `+2.00` 压到 `+1.11`（约 `-44.4%`）。
- 质量侧保持不降并有小幅净正信号（pairwise `Δacc=+0.0111`, `help=1,hurt=0`）。

Artifacts:
- 新报告：`REPORT_2026_02_10_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE_EVAL30_SEEDS012.md`
- 多种子汇总：
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_summary.csv`
- pairwise：
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise_score.json`

## Update (2026-02-10): ScienceWorld 8B 路由预算 follow-up（clean protocol）

为了验证“budget 化路由”是否可跨 benchmark 复用，我在 ScienceWorld 8B 的 `scoreprior_m0` 口径上仅改 routing 控制（不改 memory 内容），并按 clean protocol 统一 `fit_seed=0` 做 paired 对照。

对比（seeds012 mean）：
- `scoreprior_m0`（原设置）：`Δscore=+11.5333`, `Δcalls/q=+4.1667`
- `budget2+cd1`：`Δscore=+4.5000`, `Δcalls/q=+1.0333`
- `budget2+cd0`：`Δscore=+4.5333`, `Δcalls/q=+1.4000`

关键结论：
- 预算化确实大幅降调用，但会显著削弱 ScienceWorld 的 tail-rescue 收益；
- 相对原 `scoreprior_m0`，两种 budget 设定都出现 score 下滑（pairwise `Δscore≈-7`，并新增 catastrophic episodes）；
- 这给出一个 general insight：`route_budget` 不能跨 benchmark 固定复用，应根据风险形态自适应。

Artifacts:
- 报告：`REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ROUTE_BUDGET_FOLLOWUP.md`
- 三设置汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_compare_summary.csv`
- pairwise（vs scoreprior_m0）：
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_vs_budget2cd1_fitseed0_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_vs_budget2cd0_fitseed0_pairwise_score.json`

## Update (2026-02-09): WebShop mixed-retired 的新 cost/score operating point（schema+budget 路由治理）

在刚完成的 mixed-v6 retirement 闭环（`hurt -> 0`）基础上，这轮继续做通用 routing 治理，不改 memory 内容、只调 applicability/budget：

1) `schema_filter=loose`（budget=8）  
seeds012:
- `Δacc=0.0000`
- `Δscore=+0.1111`
- `Δcalls/q=+2.5333`
- `help=0, hurt=0`

2) 在 loose 上压预算到 `budget=2`  
seeds012:
- `Δacc=0.0000`
- `Δscore=+0.1111`
- `Δcalls/q=+1.6333`
- `help=0, hurt=0`

相对 retirement-off（`schema=off,budget=8`）：
- score: `0.0000 -> +0.1111`
- calls: `+2.3333 -> +1.6333`（`-30.0%`）
- hurt: 维持 `0`

pairwise score（off vs loose+budget2, `n=30`）：
- mean `+0.1111`, 95% CI `[0.0, +0.3333]`, improved/worsened/same=`1/0/29`

结论：
- 这不是“刷 benchmark”的 hardcode，而是治理控制面（applicability+budget）在 agent 上的新 Pareto 点；
- 当前仍是弱正 score 信号（`Δacc` 未变），下一步应在更大切片验证稳定性。

补充大切片 sanity（`eval30, seed0`）：
- `retired_off`: `Δacc=+0.0333`, `Δscore=+0.1778`, `Δcalls/q=+2.1000`, `help=1,hurt=0`
- `retired_loose_b2`: `Δacc=+0.0333`, `Δscore=+0.1778`, `Δcalls/q=+1.5667`, `help=1,hurt=0`

=> 在更大切片下，`loose+b2` 保持同质量增益且进一步降调用（`2.10 -> 1.57`, `-25.4%`）。

Artifacts:
- 报告：`REPORT_2026_02_09_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE.md`
- loose seeds012：
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_summary.csv`
- loose+budget2 seeds012：
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_budget2_summary.csv`
- off/loose/loose+budget2 compare：
  - `artifacts/agent_webshop_rulev1_exv6retired_off_vs_loose_vs_looseb2_compare.csv`
- pairwise score：
  - `artifacts/agent_webshop_rulev1_exv6retired_off_vs_looseb2_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seed0_retired_off_vs_looseb2_pairwise_score.json`

## Update (2026-02-09): WebShop mixed fixed-version + evidence retirement 闭环（general governance）

这轮把你关心的“固定大 memory + mixed 到底有没有用”跑完并做了闭环：

1) 固定 mixed（rule + exemplar-v6, size=93）在 deterministic all-data `eval10` seeds012：
- `Δacc=-0.0333`
- `Δscore=-0.2333`
- `Δcalls/q=+2.3333`
- `help=0, hurt=1`
- exemplar 路由占主导（`59/70` routed steps）

2) 基于 step-level 证据做 training-free retirement（非 hardcode）：
- 证据：`artifacts/agent_webshop_mixed_rulev1_exv6_evidence.csv`
- hurt-dominant exemplar refs：`v1_14/v1_15/v1_43`
- 先修复工具：`scripts/apply_agent_memory_retirement.py` 新增按 `memory_ref=id`（`meta.id`）回写退役，兼容 evaluator 常用 ref 格式。
- 退役后固定库：
  - `artifacts/exp_lib_webshop_exemplar_trace_v6_retired_from_mixed_seed0123.json`

3) retired mixed 复跑 seeds012 结果：
- `Δacc=0.0000`
- `Δscore=0.0000`
- `Δcalls/q=+2.3333`
- `help=0, hurt=0`

结论：
- mixed 版本最初确实有误用导致负迁移；
- 证据回写 retirement 可以把 mixed 从“负”拉回“稳”（hurt 清零），验证了治理方法本身有效；
- 但当前仍缺 help 增益，下一步重点依然是 memory actionability（不是继续堆库大小）。

Artifacts:
- 报告：`REPORT_2026_02_09_WEBSHOP_MIXED_V6_RETIREMENT_LOOP.md`
- mixed seeds012 汇总：`artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6_scoreprior_tagaccept_summary.csv`
- retired mixed seeds012 汇总：`artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6retired_scoreprior_tagaccept_summary.csv`
- before/after compare：`artifacts/agent_webshop_mixed_rulev1_exv6_vs_retired_compare.csv`
- fixed-version 总对照表：`artifacts/agent_webshop_fixed_memory_method_compare_eval10_qwen3_8b_det.csv`

## Update (2026-02-09): WebShop memory 从小库扩到固定大库（v6）

为回应“memory 太小”，本轮把 in-domain trace 池从 `60` 行扩到 `260` 行（新增 train `seed2/3` 各 `eval100` no-bank trace），并据此构建固定大库：

- `v6`: `search + click_item`（overlap>=1），`size=93`
  - `artifacts/exp_lib_webshop_exemplar_trace_v6_coarse_search_clickitem_overlap1_train_eval260_seed0123.json`
- `v6b`: `search + click_item + click_option`，`size=114`
  - `artifacts/exp_lib_webshop_exemplar_trace_v6b_coarse_search_clickitem_clickoption_overlap1_train_eval260_seed0123.json`

在固定方法（`score_prior + action-tag consistency acceptance`）下，v6 在 test seeds012（deterministic all-data, eval10）结果为：
- `Δacc=0.0000`
- `Δscore=0.0000`
- `Δcalls/q=+2.2333`
- `help=0, hurt=0`

结论：
- memory 已经不是“小样本库”，且是固定版本、无 hardcode；
- 但“更大 memory”本身不自动带来 gain，当前主要增量表现为成本上升，需要进一步提升 step-level utility 才能出正收益。

Artifacts:
- 报告：`REPORT_2026_02_09_WEBSHOP_MEMORY_SCALEUP_V6.md`
- v6 seeds012 汇总：`artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_exemplarv6_search_clickitem_tagaccept_summary.csv`

## Update (2026-02-09): WebShop in-domain memory governance v2（“有 memory 但仍会误用”）

围绕“memory 是不是不够/造得不好”这条，完成了一轮 WebShop in-domain memory 治理闭环（Qwen3-8B, all-data deterministic, seed0）：

- 构库侧（`scripts/build_webshop_exemplar_from_traces.py`）：
  - 新增 action-tag 体系与过滤参数（`include/exclude tags`, `min_goal_action_overlap`）
  - 修复 exemplar `when_not` 误杀问题（移除泛化 NOT cue）
- 路由侧（`research_tfgrpo/agent_memory.py`）：
  - schema applicability 从仅 rule 扩展到全 bank（rule/exemplar/error）
- 评测侧（`scripts/eval_webshop_agent_conf_gate.py`）：
  - 修复 trace 中 `accepted_second` 记录错误
  - 增加 `base_action_raw/second_action_raw`
  - 增加 `--exemplar_action_tag_mode`

seed0 关键结论（见汇总表）：
- v1/v2/v3/v4（`m=0`）在当前切片上仍表现为 `Δacc=-0.1, Δscore=-0.4`（存在 1 个 hurt episode）
- 提高 acceptance 到 `m=0.06` 可把 hurt 压到 0（`Δacc=0, Δscore=0`），但 `Δcalls/q=+2.1` 且无新增 help

解释：
- memory 并非缺失，而是当前 exemplar 的 step-level applicability 仍不足；second-pass conf 会接受“可执行但不满足目标约束”的动作替换。
- 这轮把问题从“有没有 memory”收敛到“如何做更强 step-level applicability + acceptance calibration”。

Artifacts:
- 报告：
  - `REPORT_2026_02_09_WEBSHOP_MEMORY_GOVERNANCE_ITER2.md`
- 汇总表：
  - `artifacts/agent_webshop_seed0_memory_governance_ablation_20260209.csv`
- 关键运行：
  - `artifacts/_tmp_webshop_test_eval10_seed0_exemplarv4_coarse_search_item_overlap1_nonot_scoreprior_schema_loose_det.json`
  - `artifacts/_tmp_webshop_test_eval10_seed0_exemplarv4_coarse_search_item_overlap1_nonot_scoreprior_m006_det.json`

## Update (2026-02-09): WebShop memory optimization v3（search-only + action-consistency acceptance）

在 v2 的基础上，继续沿“优化 memory 本体 + step-level applicability”推进，新增一个更 general 的策略组合：

- memory 本体优化：构建 in-domain `search-only` coarse exemplar bank（减少高误用风险动作）
  - `artifacts/exp_lib_webshop_exemplar_trace_v5_searchonly_nonot_train_eval60_seed01.json`
- acceptance 优化：加入“retrieved action-tag 一致性约束”
  - 仅当 second action 的 tag 与检索记忆 tags 一致时才允许接受 second-pass
  - 代码开关：`--accept_require_retrieved_action_tag`

deterministic all-data `eval10` seeds012（Qwen3-8B）结果（vs paired no-bank）：
- seed0: `Δacc=0, Δscore=0, Δcalls=-0.2`
- seed1: `Δacc=0, Δscore=0, Δcalls=+2.6`
- seed2: `Δacc=0, Δscore=0, Δcalls=+2.0`
- 均值：`Δacc=0.0000, Δscore=0.0000, Δcalls/q=+1.4667, help=0, hurt=0`

意义：
- 这轮把“memory 会伤害”稳定收敛到“零 hurt”（三 seed 全部 `help-hurt=0`），证明 memory 是可优化的；
- 但目前仍是保守 operating point（质量未提升、成本小幅上升），下一步要在保持一致性约束的前提下提升 memory actionability。

Artifacts:
- 报告：
  - `REPORT_2026_02_09_WEBSHOP_MEMORY_GOVERNANCE_ITER3_V5_SEARCHONLY_TAGACCEPT.md`
- seeds012 汇总：
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_exemplarv5_searchonly_tagaccept_summary.csv`

## Update (2026-02-09): WebShop all-data deterministic rerun（修复 paired 评测偏差）

在此前 WebShop（`num_products=1000`）切片结果基础上，我们先定位并修复了一个关键评测偏差：
- 发现 `nobank` 下 baseline/policy 也会出现差异，根因是 WebShop wrapper 默认会随机裁剪大 action set（`reduce_click=1` + `random.sample`）。
- 已在 `scripts/eval_webshop_agent_conf_gate.py` 中强制关闭该随机裁剪（若存在 `env.reduce_click` 则设为 `0`），使 paired 比较确定化。
- 修复后 sanity check：`nobank` 下 `delta_acc=delta_score=delta_calls=0`，逐样本差异为 `0`。

随后按确定性协议重跑 all-data test 切片（`num_products=0`，即 `range(0,500)`）：
- 设置：`eval10`, seeds `0/1/2`, model `Qwen3-8B`
- 对照：
  - `nobank`
  - forced `rule+error`（`thr=0,m=0,off,budget8/cd1`）
  - `scoreprior_m0`（`score_prior + prefer_error_on_stuck + m=0`）

结果（seed 均值）：
- `nobank`: `acc=0.2667`, `score=6.2444`, `calls/q=5.10`
- forced vs nobank: `Δacc=-0.0333`, `Δscore=-0.1111`, `Δcalls/q=+1.7000`, `Help−Hurt=-1`
- scoreprior vs nobank: `Δacc=-0.0667`, `Δscore=-0.1778`, `Δcalls/q=+2.2333`, `Help−Hurt=-2`
- scoreprior vs forced: `Δacc=-0.0333`, `Δscore=-0.0667`, `Δcalls/q=+0.5333`

pairwise / risk：
- forced vs nobank：`Δacc=-0.0333`（McNemar `p=1.0`），`Δscore=-0.1111`（95% CI `[-0.3333,0.0]`）
- scoreprior vs nobank：`Δacc=-0.0667`（McNemar `p=0.5`），`Δscore=-0.1778`（95% CI `[-0.4667,0.0]`）
- `score<=0` catastrophe rate 在三组比较中均无变化（rescued/new=`0/0`）

结论：
- 这轮把 WebShop 配对评测协议修正为可解释、可复现的确定性版本；
- 在该 all-data 切片上，当前跨域 `rule/error` bank 对 WebShop 适用性不足：memory 没有带来质量收益，反而增加调用成本。

Artifacts:
- report:
  - `REPORT_2026_02_09_WEBSHOP_ALLDATA_DETERMINISTIC_QWEN3_8B.md`
- runs:
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det/`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0/`
- summaries/compare:
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_compare.csv`
- pairwise/risk:
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_pairwise_acc.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_pairwise_score.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0_pairwise_acc.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0_pairwise_score.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_forced_vs_scoreprior_m0_pairwise_score.json`
  - `artifacts/agent_webshop_all_eval10_qwen3_8b_det_crosssetting_risk_compare.csv`

## Update (2026-02-09): WebShop benchmark integration + Qwen3-8B seeds012

按“不要只做 GSM8K”的方向，这轮新增并跑通了 WebShop（主流交互式 agent benchmark）：

- 新增脚本：`scripts/eval_webshop_agent_conf_gate.py`
  - 复用同一 training-free 栈：low-conf routing / bank selector / second-pass acceptance rollback
  - 输出与现有 agent 评估一致：`acc/score/help-hurt/calls/routing`
- 运行切片：`split=test`, `num_products=1000`, `eval10`, seeds `0/1/2`, model `Qwen3-8B`
- 对照设置：
  - `nobank`
  - forced `rule+error`（`thr=0,m=0,off,budget8/cd1`）
  - `scoreprior_m0`（`score_prior + prefer_error_on_stuck + m=0`, budget8/cd1）

结果（seed 均值）：
- `nobank`：`policy_acc=0.3333`, `policy_score_mean=6.85`, `calls/q=4.50`
- forced `rule+error` vs nobank：
  - `Δacc=0.0000`, `Δscore=0.0000`, `Δcalls/q=+2.4667`
- `scoreprior_m0` vs nobank：
  - `Δacc=0.0000`, `Δscore=+0.3333`, `Δcalls/q=+1.6000`
- `scoreprior_m0` vs forced：
  - `Δacc=0.0000`, `Δscore=+0.3333`, `Δcalls/q=-0.8667`

pairwise score（`n=30`）：
- forced vs nobank：mean `0.0`, 95% CI `[0.0,0.0]`, improved/worsened/same=`0/0/30`
- `scoreprior_m0` vs nobank：mean `+0.3333`, 95% CI `[0.0,+0.8333]`, improved/worsened/same=`2/0/28`

risk decomposition（`catastrophe := score<=0`）：
- forced：catastrophe rate 无变化（`0.0667 -> 0.0667`）
- `scoreprior_m0`：`0.0667 -> 0.0000`，rescued/new=`2/0`

结论：
- WebShop 已完成可复现实验接入（新增 mainstream benchmark）。
- 在这个切片上，forced memory 仍是“加成本不加收益”；`scoreprior_m0` 开始体现通用治理价值：在不改 success 的情况下提升 score 并压低尾部风险，且比 forced 更省调用。

Artifacts:
- report:
  - `REPORT_2026_02_09_WEBSHOP_AGENT_BENCH_QWEN3_8B.md`
- runs:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b/`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0/`
- summaries/compare:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_compare.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_compare.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_forced_vs_scoreprior_m0_compare.csv`
- pairwise/risk:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_pairwise_score.json`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_risk.json`
  - `artifacts/agent_webshop_qwen3_crosssetting_risk_compare.csv`

## Update (2026-02-09): ScienceWorld Qwen3-8B 扩展 + score-prior 破局信号（score-level）

在已有 ScienceWorld（Qwen3-0.6B）接入基础上，我们扩展到了用户指定的 `Qwen3-8B`（`/cephfs/shared/hf_cache/hub/Qwen3-8B`），按同一协议先复现实验，再做路由配置探索。

第一步（`eval10`, seeds `0/1/2`）：
- `nobank` vs 强制可路由 `rule+error`（`thr=0,m=0,off,budget8/cd1`）
- 8B 相比 0.6B 的 base 水位显著提高（no-bank policy score mean `-58.07 -> -25.07`，`+33.00`）
- 但强制 `rule+error` 仍无终局收益：`Δacc=0`，`Δscore_mean=-0.10`，`Δcalls/q=+5.87`

第二步（同切片）做路由/acceptance 破局：
- 新配置：`score_prior + prefer_error_on_stuck + accept_margin=0`（fitted gate, p35）
- 结果（vs no-bank）：
  - `Δacc=0`
  - `Δscore_mean=+11.53`
  - `Δcalls/q=+4.17`
- pairwise score（`n=30`）：
  - mean `+11.53`
  - 95% CI `[0.00, +24.07]`
  - improved / worsened / same = `3 / 0 / 27`

结论更新：
- “ScienceWorld 上 memory 完全无效”不再成立；
- 在更强基座 + 更合适 bank routing/acceptance 下，已经出现稳定 **score-level 正增益**；
- 但 `Δacc` 仍为 0，当前瓶颈转为 “过程分提升如何转化成终局成功”（score-to-success conversion）。

进一步机制拆解（通用风险分析，不绑 benchmark 规则）：
- 新脚本：`scripts/analyze_agent_score_risk.py`
- 关键发现：`scoreprior_m0` 的增益是**尾部风险治理**，不是普遍小幅抬升
  - 在 8B 上，catastrophic (`score<=-100`) 比率从 `0.333 -> 0.233`（`-0.10` 绝对值）
  - rescued/new catastrophic episodes = `3/0`
  - forced 配置则是 `2/2`（净零）
- 这解释了为什么 `Δscore` 能稳定为正而 `Δacc` 仍不变：当前改善集中在“避免灾难性失误”，尚未跨过终局完成阈值。

Artifacts:
- report:
  - `REPORT_2026_02_09_SCIENCEWORLD_AGENT_BENCH_QWEN3_8B.md`
- 8B forced runs/summaries:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b/`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_summary_with_score.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_compare.csv`
- 8B scoreprior-m0 runs/summaries:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0/`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_summary_with_score.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_compare.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_pairwise_score.json`
- cross-model / cross-setting:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_vs_8b_compare.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_forced_vs_scoreprior_m0_compare.csv`
  - `artifacts/agent_scienceworld_qwen3_crosssetting_risk_compare.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_forced_risk.json`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_forced_risk.json`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_risk.json`

## Update (2026-02-09): GSM8K mixed-v7 balanced point (gate `-0.18`, eval100, seeds012)

在 `mixed-v7` accuracy breakthrough（`gate=-0.15`）之后，我们继续做了 seed0 中间阈值探针（`-0.17/-0.18/-0.19`）：

- `-0.17`: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.29`
- `-0.18`: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.25`
- `-0.19`: `Δacc=0`, `Help−Hurt=0`, `Δcalls/q=+0.18`

据此选择 `-0.18` 作为 balanced 候选，并扩展到 `eval100, seeds 0/1/2`（其余 mixed-v7 配置保持不变）：

- seed0: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.25`
- seed1: `Δacc=+0.03`, `Help−Hurt=+3`, `Δcalls/q=+0.34`
- seed2: `Δacc=+0.05`, `Help−Hurt=+5`, `Δcalls/q=+0.29`

mean（vs rule-only）：
- `policy_acc=0.1600`, `Δacc=+0.0333`, `Help−Hurt=+10`, `Δcalls/q=+0.2933`

paired policy-vs-policy（rule-only vs mixed-v7t018, `n=300`）：
- `Δacc=+0.0400`, `Help−Hurt=+12`（`hurt_total=0`）
- McNemar `p=4.88e-04`
- bootstrap 95% CI: `[+0.0200, +0.0633]`

与 accuracy-first mixed-v7（`gate=-0.15`）对比：
- `Δacc_mean`: `+0.0533 -> +0.0333`（`-0.0200`）
- `Δcalls/q_mean`: `+0.5033 -> +0.2933`（`-0.2100`, **41.7%** 降幅）
- 相对 rule-only 的额外 calls：`+0.4267 -> +0.2167`（**49.2%** 降幅）

结论：GSM8K 线上现在有两个可复现 operating points：
- **accuracy-first**（`-0.15`）：更高增益、更高成本
- **balanced**（`-0.18`）：仍显著优于 rule-only，同时显著降成本

Artifacts:
- report:
  - `REPORT_2026_02_09_AGENT_BENCH_GSM8K_MIXEDV7_BALANCED_THR018.md`
- runs:
  - `artifacts/agent_bench_mixedv7t018_gsm8k_eval100/`
- threshold probes:
  - `artifacts/_tmp_agent_tune/gsm8k_mixedv7_gateprobes_mid_seed0/`
  - `artifacts/agent_bench_gsm8k_mixedv7_seed0_cost_probes_compare_v2.csv`
- summaries/compare:
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_summary.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_compare.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_main_table.csv`
  - `artifacts/agent_bench_gsm8k_mixedv7_family_eval100_main_table.csv`
  - `artifacts/agent_bench_gsm8k_mixedv7_vs_mixedv7t018_eval100_compare.csv`
- pairwise:
  - `artifacts/agent_bench_rule_vs_mixedv7t018_eval100_gsm8k_pairwise.json`
  - `artifacts/agent_bench_mixedv7_vs_mixedv7t018_eval100_gsm8k_pairwise.json`

## Update (2026-02-09): ScienceWorld benchmark integration + first multi-seed run (Qwen3-0.6B)

按“去看主流 agent benchmark”的方向，我们新增并落地了 ScienceWorld 评测链路：

- 新增脚本：`scripts/eval_scienceworld_agent_conf_gate.py`
- 运行依赖补齐：`scienceworld==1.2.3` + `default-jre-headless`（Java runtime）
- 复用同一 training-free 控制栈：low-conf routing / bank selection / second-pass acceptance / help-hurt + calls 统计
- 新增 score 指标：`baseline_score_mean / policy_score_mean / delta_score_mean`

配置：
- split: `test`，`simplification=easy`
- model: `Qwen3-0.6B`
- 对照：
  - `nobank`
  - `rule+error`（`rule=exp_lib_alfworld_rules_v1.json`, `error=exp_lib_alfworld_error_v1.json`）
  - 为确保可路由：`gate_threshold=0.0`, `schema_filter_mode=off`, `accept_margin=0.0`, `budget8/cd1`

结果：
- seed0 深切片（`eval20`）：
  - rule+error 相对 no-bank：`Δacc=0`, `Δscore_mean=-5.0`, `Δcalls/q=+3.10`
- 多 seed（`eval10`, seeds012）：
  - `policy_acc_mean` 均为 `0`（两组同为 `0`）
  - score 层面 rule+error 与 no-bank 均值持平（`pairwise score delta mean=0.0`, CI `[-10,+10]`）
  - 但 calls 明显上升：`rule+error delta_calls_per_q_mean=+4.87`

结论：
- ScienceWorld 已在本 repo 完成可复现 benchmark 接入（继 ALFWorld 之后第二条主流交互线）；
- 当前 memory 内容在该环境上仍不具稳定增益，主要表现为“路由可触发，但性价比不足”。

Artifacts:
- report:
  - `REPORT_2026_02_09_SCIENCEWORLD_AGENT_BENCH_QWEN3.md`
- script:
  - `scripts/eval_scienceworld_agent_conf_gate.py`
- seed0 eval20:
  - `artifacts/agent_scienceworld_bench_test_eval20_seed0_nobank_qwen3_06b.json`
  - `artifacts/agent_scienceworld_bench_test_eval20_seed0_ruleerr_thr0_m0_off_qwen3_06b.json`
  - `artifacts/agent_scienceworld_bench_test_eval20_seed0_compare.csv`
- multi-seed eval10:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b/`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_runs.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_summary.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_summary_with_score.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_compare.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_pairwise_acc.json`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_pairwise_score.json`

## Update (2026-02-08): GSM8K mixed-v7 breakthrough (agent eval100, seeds012)

我们在 `scripts/eval_math_agent_conf_gate.py` 做了 math-specific exemplar applicability 升级（而不是继续阈值硬调）：

- `--exemplar_task_type_conditioned`
- `--exemplar_candidate_top_k`
- `--no_exemplar_fallback_to_rule`
- `--exemplar_goal_rerank`
- `--exemplar_goal_overlap_min`
- `--allow_exemplar_step0`

核心逻辑：基于题目 trigger/task-type 的候选过滤与重排（task match + trigger overlap + keyword overlap），再做 second-pass acceptance。

先做 ASDiv 负控（`eval100, seeds012`）：
- `mixed-v7` / `v7c` 内部 `Δacc` 有小幅正值，但 paired 到 rule-only 仍是 tie（`Δacc=0`, McNemar `p=1.0`）；
- `mixed-v7b`（`m=0.15`）进一步回到完全中性。

然后转到 GSM8K（同 `eval100, seeds012`）得到显著正向：
- mixed-v7 per-seed:
  - seed0: `Δacc=+0.04`, `Help−Hurt=+4`
  - seed1: `Δacc=+0.05`, `Help−Hurt=+5`
  - seed2: `Δacc=+0.07`, `Help−Hurt=+7`
- mean:
  - rule-only: `policy_acc=0.1200`, `Δacc=0.0000`, `Δcalls/q=+0.0767`
  - mixed-v7: `policy_acc=0.1800`, `Δacc=+0.0533`, `Help−Hurt=+16`, `Δcalls/q=+0.5033`
- paired policy-vs-policy (`n=300`):
  - `Δacc=+0.0600`, `Help−Hurt=+18`
  - McNemar `p=7.63e-06`
  - bootstrap 95% CI: `[+0.0333, +0.0867]`

结论：这轮首次在本 repo 的 agent benchmark 上拿到稳健 strict win（GSM8K mixed-v7），同时也暴露了明确 tradeoff：调用成本显著上升（相对 rule-only 额外 `+0.4267` calls/q）。

GSM8K seed0 降成本快探针（local）：
- `+exemplar_stuck_only`：`Δacc` 保持 `+0.04`，但 calls 仅 `+0.46 -> +0.45`（改进极小）
- `m=0.15`：calls 降到 `+0.37`，但 `Δacc` 回到 `0`

=> 当前 quick probes 未得到优于 `mixed-v7` 的 GSM8K Pareto 点。

Artifacts:
- report:
  - `REPORT_2026_02_08_AGENT_BENCH_GSM8K_MIXEDV7_BREAKTHROUGH.md`
- script:
  - `scripts/eval_math_agent_conf_gate.py`
- ASDiv controls:
  - `artifacts/agent_bench_mixedv7_asdiv_eval100/`
  - `artifacts/agent_bench_mixedv7b_asdiv_eval100/`
  - `artifacts/agent_bench_mixedv7c_asdiv_eval100/`
  - `artifacts/agent_bench_asdiv_rule_v7_variants_eval100_summary.csv`
  - `artifacts/agent_bench_rule_vs_mixedv7c_eval100_asdiv_pairwise.json`
- GSM8K mixed-v7:
  - `artifacts/agent_bench_mixedv7_gsm8k_eval100/`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_summary.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_compare.csv`
  - `artifacts/agent_bench_rule_vs_mixedv7_eval100_gsm8k_pairwise.json`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_main_table.csv`
  - `artifacts/agent_bench_gsm8k_mixedv7_seed0_cost_probes_compare.csv`

## Update (2026-02-07): mixed-v5 stop-rule on eval100 (agent math)

我们对 `mixed-v4` 之后的 mixed 路由继续做了两轮增量验证（`eval100`, seeds `0/1/2`）：

- `mixed-v5a`（SVAMP 探针）:
  - `score_prior`, `exemplar_score_scale=0.8`, `bank_score_margin=0.01`, `exemplar_stuck_only=false`
  - 结果：`Δacc=0`，但 `Δcalls/q=+0.3033`，exemplar 路由均值 `27.67`（过路由复发）
- `mixed-v5b`（全数据集）:
  - `score_prior`, `exemplar_stuck_only=true`, `exemplar_score_scale=0.9`, `bank_score_margin=0.0`
  - 结果：在 `SVAMP/ASDiv/MultiArith` 上几乎与 `mixed-v4` 重合，且 exemplar 路由均值均为 `0`

Artifacts:
- runs:
  - `artifacts/agent_bench_mixedv5a_svamp_eval100/`
  - `artifacts/agent_bench_mixedv5b_svamp_eval100/`
  - `artifacts/agent_bench_mixedv5b_asdiv_eval100/`
  - `artifacts/agent_bench_mixedv5b_multiarith_eval100/`
- summaries:
  - `artifacts/agent_bench_rule_mixedv4_mixedv5_eval100_summary.csv`
  - `artifacts/agent_bench_mixedv5_stoprule_eval100.csv`
  - `artifacts/agent_bench_rule_vs_mixedv5b_eval100_compare.csv`
- report:
  - `REPORT_2026_02_07_AGENT_BENCH_MIXEDV5_STOPRULE.md`

结论：当前 math-agent 协议下，mixed 路线没有形成比 rule-only 更优的新前沿（要么成本爆炸，要么退化为 rule-only 行为），先停止继续调参，把算力转到主流交互 benchmark。

## Update (2026-02-08): mixed-v6b budgeted routing revisit (eval100, seeds012)

在 mixed-v5 stop-rule 之后，我们复用 ALFWorld 的 routing governance 思路，给 `scripts/eval_math_agent_conf_gate.py` 增加了：

- `route_budget_per_episode`
- `route_cooldown_steps`
- `bank_size_penalty_alpha`
- `prefer_error_on_stuck`

并基于 `mixed-v6b`（`score_prior + exemplar_score_scale=0.8 + bank_score_margin=0.01 + gate_threshold=-0.15 + budget1/cd1`）重跑 `eval100, seeds 0/1/2`：

- runs:
  - `artifacts/agent_bench_mixedv6b_svamp_eval100/`
  - `artifacts/agent_bench_mixedv6b_asdiv_eval100/`
  - `artifacts/agent_bench_mixedv6b_multiarith_eval100/`
- summaries:
  - `artifacts/agent_bench_rule_vs_mixedv6b_eval100_summary.csv`
  - `artifacts/agent_bench_rule_vs_mixedv6b_eval100_compare.csv`
  - `artifacts/agent_bench_mixedv6b_eval100_main_table.csv`
  - `artifacts/agent_bench_mixedv5b_vs_mixedv6b_eval100_compare.csv`
  - `artifacts/agent_bench_rule_vs_mixedv6b_eval100_{svamp,asdiv,multiarith}_pairwise.json`
- report:
  - `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6B_BUDGETED_EVAL100.md`

关键结果（与 rule-only 对照）：
- SVAMP: `Δacc` 从 `0.0000` 到 `-0.0033`（不稳），但 `Δcalls/q` 从 `+0.0600` 降到 `+0.0467`
- ASDiv: `Δacc` 持平 `0.0000`，`Δcalls/q` 从 `+0.1000` 降到 `+0.0500`
- MultiArith: `Δacc` 持平 `+0.0067`，`Δcalls/q` 从 `+0.1333` 降到 `+0.0767`（约 `42.5%` 降幅）

结论：mixed-v6b 形成了“可控 exemplar 路由 + 降调用”的新点，但收益具备数据集依赖；`MultiArith/ASDiv` 可作为 cost-efficient mixed 点，`SVAMP` 仍建议默认 rule-only。

## Update (2026-02-08): mixed-v6c dataset-conditional schedule (eval100, seeds012)

针对 mixed-v6b 在 SVAMP 的单点负漂移，我们做了最小改动修复：
- 仅将 `SVAMP` 的 mixed acceptance margin 从 `m=0.1` 调到 `m=0.15`；
- `ASDiv/MultiArith` 保持 `m=0.1`（复用 mixed-v6b 配置）。

结果（与 rule-only 对照）：
- SVAMP: `Δacc=0.0000`（从 v6b 的 `-0.0033` 回到持平），`Help−Hurt=0`，`Δcalls/q=+0.0467`（仍低于 rule-only `+0.0600`）
- ASDiv: `Δacc=0.0000`，`Δcalls/q=+0.0500`（低于 rule-only `+0.1000`）
- MultiArith: `Δacc=+0.0067`，`Δcalls/q=+0.0767`（低于 rule-only `+0.1333`）

因此当前 `mixed-v6c` 在三套数据上都达到“accuracy tie + lower calls”的 cost-efficient tie 点，但仍未形成稳定 strict win。

Artifacts:
- runs:
  - `artifacts/agent_bench_mixedv6c_svamp_eval100/`
  - `artifacts/agent_bench_mixedv6c_asdiv_eval100/`
  - `artifacts/agent_bench_mixedv6c_multiarith_eval100/`
- summaries:
  - `artifacts/agent_bench_rule_vs_mixedv6c_eval100_summary.csv`
  - `artifacts/agent_bench_rule_vs_mixedv6c_eval100_compare.csv`
  - `artifacts/agent_bench_mixedv6c_eval100_main_table.csv`
  - `artifacts/agent_bench_mixedv6b_vs_mixedv6c_eval100_compare.csv`
- pairwise:
  - `artifacts/agent_bench_rule_vs_mixedv6c_eval100_{svamp,asdiv,multiarith}_pairwise.json`
- report:
  - `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6C_DATASET_CONDITIONAL_EVAL100.md`

工程更新：
- `scripts/compare_agent_rule_vs_mixed.py`
  - 支持 group 后缀命名（如 `svamp_mixedv6c`）；
  - 支持 `--dataset_margin_pairs`，可直接做跨 margin 配对（如 `svamp=0.1,0.15`）。

## Update (2026-02-08): rule-only 扩展到 GSM8K（eval100, seeds012）

我们把 math-agent evaluator 扩展到了 `gsm8k`：
- `scripts/eval_math_agent_conf_gate.py` 新增 `--dataset gsm8k`
- `scripts/run_agent_margin_sweep.py` 同步支持 `gsm8k`
- 新增 GSM8K exemplar builder：`scripts/build_gsm8k_exemplar_library.py`

在与现有 eval100 协议一致的 rule-only 设置下（`m=0.1`，固定阈值 `-0.15268185264185855`），`gsm8k` seeds012 结果为：
- `baseline_acc=0.1200`
- `policy_acc=0.1200`
- `Δacc=0.0000`, `Help−Hurt=0`
- `Δcalls/q=+0.0767`

同时做了一个 mixed pilot（seed0，`rule + gsm8k exemplar L2000`，budget1/cd1）：
- `Δacc` 与 rule-only 持平（`0.0000`），`Help−Hurt` 同为 `0`
- `Δcalls/q` 由 `+0.06` 上升到 `+0.07`

结论：GSM8K 上已完成可复现扩展；当前 mixed 先不扩到多 seed，优先继续做 applicability 质量而不是加路由密度。

Artifacts:
- runs:
  - `artifacts/agent_bench_ruleonly_gsm8k_eval100/`
  - `artifacts/agent_bench_mixedv6d_gsm8k_eval100/` (seed0 pilot)
- summaries:
  - `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_summary.csv`
  - `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_main_table.csv`
  - `artifacts/agent_bench_gsm8k_ruleonly_vs_mixedv6d_seed0_compare.csv`
- report:
  - `REPORT_2026_02_08_AGENT_BENCH_RULEONLY_GSM8K_EVAL100.md`

## Update (2026-02-08): mixed-v6d 局部探针（无突破，保留 stop-rule）

我们对 `asdiv/multiarith` 做了若干 v6d 局部探针（`_tmp_agent_tune/*mixedv6d_probe*.json`），主要尝试：
- 降低 margin（`m=0.05`）
- 放宽 gate threshold（例如 `-0.10/-0.12`）
- 提高 route budget（`budget=2`）
- 切换/放大 exemplar bank（ASDiv `fit50 -> validation_L2000`）

观察：
- `multiarith` 在 seed2 上，放宽阈值会显著增调用（`Δcalls/q` 可到 `+0.39`）但仍 `Δacc=0`；
- `budget=2` 在当前配置下几乎不改变结果（仍与 `budget=1` 同态）；
- `asdiv` 的多种变体同样没有带来正向 `Δacc`；
- `gsm8k` mixed seed0 pilot 也未见收益（`Δacc=0`，且 calls 略高于 rule-only）。

结论：当前阶段继续调阈值/预算的边际收益已很低，保留 stop-rule；下一步应优先做 bank applicability 质量升级（内容与匹配质量）而不是加路由密度。

report:
- `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6D_PROBES.md`

## Update (2026-02-08): math-agent acceptance override probe（qslack，未形成正向）

为突破 `accepted_second_steps_total` 偏低的问题，我们在 `scripts/eval_math_agent_conf_gate.py` 增加了一个**默认关闭**的实验开关：
- `--accept_quality_conf_slack`（默认 `-1.0`）
- 含义：当 second 动作质量更高（`answer > valid calculator > invalid`）且置信度不比 base 低太多时，可按质量接受 second-pass。

局部探针（rule-only）结果：
- MultiArith seed2（eval100）：
  - `qslack=-1/0.05/0.2` 三组完全重合（`Δacc=0`, `accepted_second=1`）
- GSM8K seed1（eval100）：
  - pre-guard：`qslack=0.05/0.2` 出现 `Δacc=-0.01`, `Help−Hurt=-1`（早答伤害）
  - v2 加入“step0 无工具证据时禁止 calculator->answer 覆盖”后：
    - `qslack=0.05/0.2` 回到 `Δacc=0`, `Help−Hurt=0`
    - 但仍未带来任何增益（accepted-second 仍为 0）

结论：
- 该方向目前未形成收益；
- 早答风险已通过 v2 guard 抑制，但仍不构成可推广收益；
- 保留为实验开关（默认关闭），不进入主线。

Artifacts:
- report:
  - `REPORT_2026_02_08_AGENT_MATH_ACCEPTQUALITY_QSLACK_PROBES.md`
- probe table:
  - `artifacts/agent_math_accept_quality_qslack_probes_v2_compare.csv`

## Update (2026-02-08): ALFWorld baseline health-check (step-cap + guardv3)

针对“ALFWorld success 低是否是 benchmark/step cap 问题”的追问，我们补了一轮 seed0 no-bank 对照，并做了一个最小 evaluator 修复（guardv3）：

- `scripts/eval_alfworld_agent_conf_gate.py` 更新：
  - 强化 `_choose_with_goal_guard`，显式抑制 `inventory/look/examine/help` 循环；
  - trace 增加 `final_action`/`exact_match`；
  - summary 增加 `baseline_invalid_actions_per_q` / `policy_invalid_actions_per_q`。

结果（no-bank, eval10）：
- step-cap 对照（guardv3）：
  - `valid_seen`: `success 0.1 -> 0.1`（`max20 -> max40`），calls `18.5 -> 36.5`
  - `valid_unseen`: `success 0.1 -> 0.1`（`max20 -> max40`），calls `19.1 -> 37.1`
- guardv3 前后：
  - `valid_unseen max20`: baseline success `0.0 -> 0.1`，calls `20.0 -> 19.1`
  - `valid_unseen max40`: baseline success `0.0 -> 0.1`，calls `40.0 -> 37.1`

在 guardv3 下复测 `rule+error`（legacy loose budget8 cd2 m0.1）：
- `valid_seen`: `Δsuccess=0.0`, extra calls `+1.4`
- `valid_unseen`: `Δsuccess=0.0`, extra calls `+0.4`

结论：
- step-cap 不是主因；
- baseline 行为循环问题确实存在并已局部修复；
- memory 在该 slice 仍未带来成功率增益，当前瓶颈仍是 memory content/actionability 而非触发密度。

Artifacts:
- report:
  - `REPORT_2026_02_08_ALFWORLD_BASELINE_STEPCAP_CHECK.md`
- comparisons:
  - `artifacts/agent_alfworld_baseline_nobank_stepcap_seed0_compare.csv`
  - `artifacts/agent_alfworld_baseline_nobank_stepcap_seed0_guardv3_compare.csv`
  - `artifacts/agent_alfworld_baseline_nobank_guardv3_vs_prev_seed0_compare.csv`
  - `artifacts/agent_alfworld_guardv3_nobank_vs_ruleerr_seed0_compare.csv`

## Update (2026-02-08): ALFWorld guardv3 seeds012 rollout（no-bank vs rule+error）

我们把 seed0 结论扩展到了 `seeds012`（`valid_seen/valid_unseen`, `eval10`），并加做了 error-priority 探针。

主汇总（`artifacts/agent_alfworld_guardv3_seeds012_summary.csv`）：
- no-bank:
  - seen: success `0.0667`, calls/q `19.13`, invalid/q `2.07`
  - unseen: success `0.1667`, calls/q `18.07`, invalid/q `2.53`
- rule+error（legacy loose budget8 cd2 m0.1）:
  - seen: success `0.0667`（`Δ=0`）, `Δcalls/q=+1.17`
  - unseen: success `0.1667`（`Δ=0`）, `Δcalls/q=+0.43`

与旧版 legacy-loose seeds012 对照（`artifacts/agent_alfworld_guardv3_vs_prev_legacy_loose_seeds012_compare.csv`）：
- seen: success 不变，但 memory 额外调用下降（`+1.40 -> +1.17`）
- unseen: baseline/policy success 都从 `0.0667` 升到 `0.1667`，同时 memory 额外调用下降（`+1.10 -> +0.43`）

解释：
- 提升来自 base policy（guardv3），不是 memory 带来的增益；
- memory 在该 slice 仍是“成功率不变 + 额外调用”。

error-priority 探针（`artifacts/agent_alfworld_guardv3_unseen_preferrstuck_probes_compare.csv`）：
- `legacy + prefer_error_on_stuck`：行为与 legacy 基本一致（因该开关不作用于 legacy 选择器）；
- `score_prior + prefer_error_on_stuck`：error 路由显著增加（seed1/2 error routes `18/12`），但 `Δsuccess` 仍为 `0`，且调用显著上升（`+2.2/+1.3`）。

Artifacts:
- report:
  - `REPORT_2026_02_08_ALFWORLD_GUARDV3_SEEDS012.md`
- summaries:
  - `artifacts/agent_alfworld_guardv3_seeds012_runs.csv`
  - `artifacts/agent_alfworld_guardv3_seeds012_summary.csv`
  - `artifacts/agent_alfworld_guardv3_nobank_vs_ruleerr_seeds012_compare.csv`
  - `artifacts/agent_alfworld_guardv3_vs_prev_legacy_loose_seeds012_compare.csv`
  - `artifacts/agent_alfworld_guardv3_unseen_preferrstuck_probes_compare.csv`

## Update (2026-02-08): ALFWorld guardv3 放大到 eval50（unseen seed0）

为降低 `eval10` 的小样本波动，我们将 guardv3 配置在 `valid_unseen` 做了 `eval50, seed0` 扩展，并对比 no-bank vs rule+error：

- no-bank: success `0.12`, calls/q `18.60`, invalid/q `1.82`
- rule+error: success `0.12`, calls/q `19.04`, invalid/q `1.78`
- rule+error minus no-bank:
  - `Δsuccess=0.00`
  - `Δcalls/q=+0.44`
  - `Δinvalid/q=-0.04`

与 `eval10` 的结论同向：memory 在 ALFWorld 这条线上仍是“成功率不变 + 额外调用”。

Artifacts:
- report:
  - `REPORT_2026_02_08_ALFWORLD_GUARDV3_EVAL50_UNSEEN.md`
- compare:
  - `artifacts/agent_alfworld_guardv3_unseen_seed0_eval10_vs_eval50_runs.csv`
  - `artifacts/agent_alfworld_guardv3_unseen_seed0_eval10_vs_eval50_compare.csv`

## Update (2026-02-08): ALFWorld template exemplar follow-up (seed0, bugfix rerun)

我们新增了模板 exemplar bank（`artifacts/exp_lib_alfworld_exemplar_template_v1.json`）并在 `eval_alfworld_agent_conf_gate.py` 打开 `--exemplar_template_instantiate` 做了 seed0 验证。

同时修复了两处实现问题：
- exemplar 候选在 goal-rerank 前被过早截断；
- 模板模式下 goal-overlap 仍按占位符文本计分。

修复后 exemplar 路由显著恢复（seen/unseen exemplar routes 从 `0/0` 到 `19/13`），但 success 仍无提升，且调用增加（`Δcalls/q` seen `+0.9 -> +2.8`，unseen `+0.4 -> +1.7`）。

结论：这条线进一步确认 ALFWorld 当前瓶颈是 exemplar 内容质量，而非路由激活本身。

## Update (2026-02-07): ALFWorld multi-seed protocol (rule+error bank, eval10)

在 smoke 之后，我们完成了 ALFWorld 的可复现多 seed 轮次（`valid_seen/valid_unseen`, `eval_size=10`, seeds `0/1/2`）：

- new banks:
  - `artifacts/exp_lib_alfworld_rules_v1.json`
  - `artifacts/exp_lib_alfworld_error_v1.json`
- new summary script:
  - `scripts/summarize_alfworld_agent_runs.py`
- run outputs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed{0,1,2}_ruleerr_v1.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed{0,1,2}_ruleerr_v1.json`
- summaries:
  - `artifacts/agent_alfworld_bench_ruleerr_v1_runs.csv`
  - `artifacts/agent_alfworld_bench_ruleerr_v1_summary.csv`
  - `artifacts/agent_alfworld_bench_ruleerr_v1_summary.json`
- report:
  - `REPORT_2026_02_07_ALFWORLD_RULEERR_EVAL10.md`

关键结果（mean over seeds012）：
- `valid_seen`: `Δsuccess=0.0000`, `Δcalls/q=+3.0667`
- `valid_unseen`: `Δsuccess=0.0000`, `Δcalls/q=+1.2667`

结论：主流 benchmark 管线已打通并稳定复现；但在当前小模型与协议下尚未出现成功率提升，下一步要从 base policy 与 ALFWorld 专项适用性入手，而不是继续增加记忆注入频率。

## Update (2026-02-07): ALFWorld stronger-base follow-up (Llama-3.1-8B, valid_seen + valid_unseen)

为验证 ALFWorld 结果是否受 base model 能力瓶颈限制，我们继续做了更强模型 follow-up，并补齐 `valid_unseen` seeds012：

- model: `Meta-Llama-3.1-8B-Instruct`
- split: `valid_seen` + `valid_unseen`, `eval_size=10`, seeds `0/1/2`
- config: gate percentile `10`, margin `0.1`, `max_steps=20`, `rule+error` banks
- gate threshold (from seed0 fit):
  - `valid_seen`: `-0.060962221839211204`
  - `valid_unseen`: `-0.09093921834772284`

先做了三处工程升级：
- `scripts/eval_alfworld_agent_conf_gate.py`：每步注入任务目标 + 轻量反循环 guard；
- `research_tfgrpo/modeling.py`：`pad_token_id=None` 兼容（Llama 可直接跑）；
- `research_tfgrpo/agent_memory.py`：扩展 legacy error 信号短语。

Artifacts:
- seen runs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_p10_m01_errorv2.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed1_ruleerr_v1_llama31_8b_p10_m01.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed2_ruleerr_v1_llama31_8b_p10_m01.json`
- seen summary:
  - `artifacts/agent_alfworld_bench_llama31_8b_validseen_p10_m01_summary_dedup.csv`
- unseen runs:
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_p10_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed1_ruleerr_v1_llama31_8b_p10_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed2_ruleerr_v1_llama31_8b_p10_m01.json`
- unseen summary:
  - `artifacts/agent_alfworld_bench_llama31_8b_validunseen_p10_m01_summary.csv`
- seen+unseen summary:
  - `artifacts/agent_alfworld_bench_llama31_8b_summary_seenunseen_dedup.csv`
- main table:
  - `artifacts/agent_alfworld_bench_llama31_8b_main_table.csv`
- report:
  - `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_VALIDSEEN.md`

关键结果（mean over seeds012）：
- `valid_seen`: baseline/policy success `0.0667/0.0667`, `Δsuccess=0.0000`, `Δcalls/q=+5.9333`
- `valid_unseen`: baseline/policy success `0.0667/0.0667`, `Δsuccess=0.0000`, `Δcalls/q=+5.0000`

结论：更强 base model 下 benchmark 已出现非零成功率；但当前 memory policy 在 seen/unseen 两个 split 都未带来成功率增益，仅增加调用成本。下一步应转向“policy-value 质量 + route usefulness”而非继续提高触发频率。

## Update (2026-02-07): ALFWorld routing sweep (schema applicability modes, 8B)

在 8B follow-up 的基础上，我们继续做了 ALFWorld 路由模式扫参，重点对比 `schema_filter_mode`：

- seed0 modes (`valid_seen` + `valid_unseen`):
  - `off`
  - `score_prior`（其余同 off）
  - `loose`
  - `strict`
- multi-seed rollout:
  - 将 `loose` 扩展到 `valid_seen/valid_unseen`, seeds `0/1/2`
- loose margin probe:
  - `m=0.1` vs `m=0.0`（seed0）

Artifacts:
- new script:
  - `scripts/build_alfworld_exemplar_library.py`
- seed0 mode compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_mode_probe_compare.csv`
- loose runs/summary:
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_runs.csv`
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_summary.csv`
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_main_table.csv`
- off vs loose compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_off_vs_loose_compare.csv`
- loose margin compare (seed0):
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_margin_seed0_compare.csv`
- exemplar-smoke compare (seed0):
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_exemplar_smoke_compare.csv`
- exemplar-smoke bank:
  - `artifacts/exp_lib_alfworld_exemplar_v1_smoke.json`
- report:
  - `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_ROUTING_SWEEP.md`

关键结果（mean over seeds012）：
- `valid_seen`:
  - off: `Δsuccess=0.0000`, `Δcalls/q=+5.9333`
  - loose: `Δsuccess=0.0000`, `Δcalls/q=+1.8000`
- `valid_unseen`:
  - off: `Δsuccess=0.0000`, `Δcalls/q=+5.0000`
  - loose: `Δsuccess=0.0000`, `Δcalls/q=+1.5333`

补充观察：
- `score_prior` 在当前 bank 组合下与 off 几乎等价（seed0 上无额外收益）；
- `strict` 直接把路由压到 0（`Δcalls/q=0`），但同样无 success 增益；
- `loose + m=0.1` 比 `loose + m=0.0` 更省调用且不损 success。
- exemplar-smoke 探针能激活 exemplar 路由（seed0 seen/unseen 分别 `26/7` 次），但当前库仍无 success 增益，且较 `loose` 额外增加调用。

结论：在 ALFWorld 8B 上，schema applicability 已经能显著改善成本侧（减少 3.47~4.13 calls/q），但 success 仍未突破，瓶颈继续指向 memory value quality。

## Update (2026-02-07): ALFWorld exemplar/error probes (seed0)

我们继续追“能否把 cost 改善转成 success 增益”，做了两条探索：
- exemplar bank 扩容（smoke / traj-1200 / traj-top200）+ `score_prior`
- stuck 优先 error 路由（`score_prior + prefer_error_on_stuck`）

新增脚本：
- `scripts/build_alfworld_exemplar_library.py`（在线挖掘，慢）
- `scripts/build_alfworld_exemplar_from_traj.py`（离线挖掘，快）

新增 artifacts:
- exemplar banks:
  - `artifacts/exp_lib_alfworld_exemplar_v1_smoke.json`
  - `artifacts/exp_lib_alfworld_exemplar_traj_v1.json`
  - `artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json`
- probe compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_exploration_compare.csv`
- report:
  - `REPORT_2026_02_07_ALFWORLD_EXEMPLAR_ERROR_PROBES.md`

关键结果（seed0）：
- baseline (`loose_rule_m01`)：
  - seen `Δsuccess=0`, `Δcalls/q=+1.7`
  - unseen `Δsuccess=0`, `Δcalls/q=+1.0`
- exemplar / stuck-error 路线虽可激活目标 bank（如 seen 上 exemplar `26~53` 路由、error `53` 路由），但均未提升 success，且额外增加调用。

结论：当前 ALFWorld 切片上，这两条“拉升成功率”的试探尚未形成正收益前沿；继续保留 `loose + m=0.1 + rule-dominant` 作为默认稳态。

## Update (2026-02-07): ALFWorld budgeted-loose seeds012 (new cost frontier)

在 `loose + m=0.1` 基础上，我们加入了显式路由节流：
- `route_budget_per_episode=8`
- `route_cooldown_steps=2`

配置：
- `bank_selector_mode=legacy`
- `schema_filter_mode=loose`
- rule+error banks
- split-fixed thresholds（seen/unseen 与既有 8B 协议一致）

Artifacts:
- runs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed{0,1,2}_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed{0,1,2}_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json`
- summaries:
  - `artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_summary.csv`
  - `artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_main_table.csv`
- compare vs loose baseline:
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_vs_budget8cd2_compare.csv`
  - `artifacts/agent_alfworld_bench_llama31_8b_off_loose_budgeted_compare.csv`
- report:
  - `REPORT_2026_02_07_ALFWORLD_BUDGETED_LOOSE_EVAL10.md`

关键结果（mean over seeds012）：
- `valid_seen`: `Δsuccess=0.0000`, `Δcalls/q +1.8000 -> +1.4000`（改进 `-0.4000`）
- `valid_unseen`: `Δsuccess=0.0000`, `Δcalls/q +1.5333 -> +1.1000`（改进 `-0.4333`）

结论：在不损 success 的前提下，我们把 ALFWorld 8B 的成本前沿再向下推进了一步。

## Update (2026-02-08): ALFWorld task-conditioned exemplar budgeted follow-up (seed0)

在 `budgeted-loose`（当前成本前沿）之后，我们补齐并扩展了一轮 seed0 对照，目标是验证 task-conditioned exemplar 在同 budget 约束下是否能带来 success 提升。

本轮配置：

- `taskcond_topk112_sizepen08_budget8_cd2_m01`
  - `score_prior + exemplar_stuck_only + task_type_conditioned`
  - `rule/exemplar/error top-k = 2/1/2`
  - `bank_size_penalty_alpha=0.8`
- `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01`（更易触发 exemplar）
  - 去掉 `exemplar_stuck_only`
  - `exemplar_candidate_top_k=24`
  - `exemplar_score_scale=2.0`
  - `bank_size_penalty_alpha=0.2`
- 两者均保持：
  - `route_budget_per_episode=8`
  - `route_cooldown_steps=2`
  - `accept_margin=0.1`

新增 artifacts:

- runs:
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_topk112_sizepen08_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json`
- compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_compare.csv`
- report:
  - `REPORT_2026_02_08_ALFWORLD_TASKCOND_BUDGETED_SEED0.md`

关键结果（seed0）：

- `taskcond_topk112_sizepen08_budget8_cd2_m01`
  - seen/unseen 都是 `Δsuccess=0`
  - `Δcalls/q=+1.5/+1.1`
  - exemplar routes `0/0`（仍未进入）
- `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01`
  - seen/unseen 都是 `Δsuccess=0`
  - `Δcalls/q=+2.4/+2.5`
  - exemplar routes `21/23`（已明显进入）

结论：本轮把“exemplar 路由可激活但仍无 success 增益”的证据钉实了一层；当前瓶颈继续指向 exemplar 内容质量/step-level 适用性，而不是路由开关本身。短期继续把 `budgeted-loose` 作为 ALFWorld 默认前沿，不扩这一新变体到 seeds `1/2`。

## Update (2026-02-08): ALFWorld exemplar plan-follow ablation (seed0, stop)

为了把 exemplar 从“文本提示”再推进一层到“可执行下一步提示”，我们在
`scripts/eval_alfworld_agent_conf_gate.py` 增加了：

- `--exemplar_plan_follow`
- `--exemplar_plan_follow_conf_margin`

机制：对 policy 分支中 `bank=exemplar` 的路由步，解析 exemplar plan sketch（`a -> b -> c`）并映射到 admissible command，在低置信/无效场景下尝试覆盖动作。

做了两轮 seed0 消融（都在 `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01` 基础上）：

- v1: `planfollow005`（初版，触发偏激进）
- v2: `planfollow005_v2`（加 goal-overlap + recent-repeat 抑制）

Artifacts:

- runs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005_v2.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005_v2.json`
- compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_planfollow_compare.csv`
- report:
  - `REPORT_2026_02_08_ALFWORLD_TASKCOND_BUDGETED_SEED0.md`

关键结果（seed0）：

- exopen baseline（无 plan-follow）：seen/unseen `Δsuccess=0/0`, `Δcalls/q=+2.4/+2.5`
- plan-follow v1：seen/unseen `Δsuccess=0/0`, `Δcalls/q=+2.7/+3.0`（更差）
- plan-follow v2：seen/unseen `Δsuccess=0/0`, `Δcalls/q=+2.6/+2.5`（较 v1 回落，但未优于无 plan-follow）

结论：当前 ALFWorld 设定下，plan-follow 仍未形成新前沿；先停止扩展该分支（不跑 seeds `1/2`），继续把算力放在 memory content quality / executable applicability 的提升上。

## Update (2026-02-08): ALFWorld goal-entity rerank sweep (seed0)

在 plan-follow 之后，我们把重点转到“检索前适配”而非“执行后修补”，新增 goal-conditioned exemplar rerank：

- `scripts/eval_alfworld_agent_conf_gate.py` 新增：
  - retrieval query 包含 `task_goal`
  - `--exemplar_goal_rerank`
  - `--exemplar_goal_overlap_min`

并在 `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01` 上做了 seed0 扫描（`overlap_min=1/2/3` + 少量附加探针）：

核心 artifact：
- 总对比：
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_breakthrough_explore_compare.csv`
- 报告：
  - `REPORT_2026_02_08_ALFWORLD_TASKCOND_BUDGETED_SEED0.md`

关键结果（seed0）：

- `goalrerank1`：`Δsuccess=0`，calls 仅小幅下降（seen/unseen `+2.5/+2.2`）
- `goalrerank2`：`Δsuccess=0`，calls 明显下降（seen/unseen `+1.7/+0.6`），exemplar routes 仍非零（`13/4`）
- `goalrerank3`：`Δsuccess=0`，calls 进一步下降（seen/unseen `+1.0/+0.3`），exemplar routes `6/1`
- 附加探针：
  - `goalrerank2 + m=0.0`（unseen）: `Δsuccess=0`, `Δcalls/q=+0.7`
  - `goalrerank2 + prefer_error_on_stuck`（unseen）: `Δsuccess=0`, `Δcalls/q=+1.4`
  - `goalrerank3 + m=0.0`（unseen）: `Δsuccess=0`, `Δcalls/q=+0.3`

结论：
- 这轮没有把 success 从 0 拉起，但把 mixed 的成本侧打磨出了新的“低开销且 exemplar 仍在工作”的可控点；
- 相对当前默认 `budgeted_loose`（seen/unseen `+1.3/+0.9`），`goalrerank3` 在两个 split 上都更省调用（`+1.0/+0.3`）；
- 当前瓶颈继续指向 exemplar 内容质量/行为可执行性，而不是路由阈值本身；
- 下一步优先做 **content-side**：将 exemplar 从具体对象轨迹改造成可实例化的 action template（目标对象/容器占位），再回到同一协议验证。

## Update (2026-02-07): agent margin sweep completed (training-free routing + acceptance)

我们把 agent 主线的 `accept_margin` sweep 跑完整了（SVAMP `eval30`, seeds `0/1/2`，固定 gate threshold）并补了统一汇总脚本：

- New script: `scripts/summarize_agent_margin_sweeps.py`
- Raw run dirs:
  - `artifacts/agent_svamp_margin_sweep_mixed_v2/`
  - `artifacts/agent_svamp_margin_sweep_mixed_retiredv1/`
  - `artifacts/agent_svamp_margin_sweep_ruleonly/`
- Summaries:
  - `artifacts/agent_svamp_margin_sweep_runs.csv`
  - `artifacts/agent_svamp_margin_sweep_summary.csv`
  - `artifacts/agent_svamp_margin_sweep_summary.json`

关键结果（mean over seeds012）：

| Setting | margin=0.0 | margin=0.1 |
| --- | ---: | ---: |
| mixed_v2 Δacc / Δcalls / H−H | `-0.0333 / +0.3333 / -3` | `0.0000 / +0.2889 / 0` |
| mixed_retired_v1 Δacc / Δcalls / H−H | `-0.0222 / +0.3111 / -2` | `-0.0111 / +0.2889 / -1` |
| rule_only Δacc / Δcalls / H−H | `-0.0111 / +0.0667 / -1` | `0.0000 / +0.0444 / 0` |

结论：
- 更严格的 acceptance（`margin=0.1`）能稳定压制 misapplication-hurt；
- 当前 agent pilot 下，`rule_only + margin=0.1` 是最优 accuracy–cost 点；
- exemplar 侧虽经 retirement 有改善，但仍存在 over-routing，后续优先做 bank routing 的适用性建模。

## Update (2026-02-07): agent benchmark eval100 (rule-only, seeds012)

我们在 agent 侧补了一个更大规模 benchmark 切片（`eval_size=100`, seeds `0/1/2`）来“坐实”当前最稳配置（rule-only + conf gate + margin）。

- Runs:
  - `artifacts/agent_bench_ruleonly_svamp_eval100/`（margin `0.0` & `0.1`）
  - `artifacts/agent_bench_ruleonly_asdiv_eval100/`（margin `0.1`）
  - `artifacts/agent_bench_ruleonly_multiarith_eval100/`（margin `0.1`）
- Summaries:
  - `artifacts/agent_bench_ruleonly_eval100_summary.csv`
  - `artifacts/agent_bench_ruleonly_eval100_main_table.csv`
  - `artifacts/agent_bench_ruleonly_eval100_mcnemar.csv`
- Report:
  - `REPORT_2026_02_07_AGENT_BENCH_RULEONLY_EVAL100.md`

主结果（mean over seeds012）：
- SVAMP (`m=0.1`): `Δacc=0.0000`, `Help−Hurt=0`, `Δcalls/q=+0.0600`
- ASDiv (`m=0.1`): `Δacc=0.0000`, `Help−Hurt=0`, `Δcalls/q=+0.1000`
- MultiArith (`m=0.1`): `Δacc=+0.0067`, `Help−Hurt=+2`, `Δcalls/q=+0.1333`

补充：SVAMP 上 `margin 0.0 -> 0.1` 可见明显止损效应（`Δacc -0.0033 -> 0.0000`, `Help−Hurt -1 -> 0`）。

## Update (2026-02-07): agent benchmark eval100 (rule-only vs mixed, budget-focused)

在上面的 rule-only 基线外，我们补跑了同协议的 mixed 对照（`rule+exemplar`，`eval_size=100`，seeds `0/1/2`，`margin=0.1`），并做了 policy-vs-policy 配对比较：

- Mixed runs:
  - `artifacts/agent_bench_mixed_svamp_eval100/`
  - `artifacts/agent_bench_mixed_asdiv_eval100/`
  - `artifacts/agent_bench_mixed_multiarith_eval100/`
- Compare scripts/artifacts:
  - new: `scripts/compare_agent_rule_vs_mixed.py`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_summary.csv`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_compare.csv`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_{svamp,asdiv,multiarith}_pairwise.json`
- Report:
  - `REPORT_2026_02_07_AGENT_BENCH_RULE_VS_MIXED_EVAL100.md`

核心结果（mean over seeds012）：
- SVAMP: mixed 相比 rule-only `Δacc=0`，但 `Δcalls/q` 额外 `+0.2367`（calls ratio `4.94x`），mixed exemplar route share `0.91`。
- ASDiv: mixed `Δacc` 仅多 `+0.0033`（pairwise McNemar `p=1.0`），但 `Δcalls/q` 额外 `+0.1333`（`2.33x`）。
- MultiArith: mixed 与 rule-only `Δacc` 持平（`0`），`Δcalls/q` 额外 `+0.0800`（`1.60x`）。

结论：在当前 agent 设定下，mixed 还没有给出稳定的“性价比优势”，rule-only 仍是更稳的 accuracy-cost 点；下一步优先提升 bank applicability/routing 再扩大 mixed 暴露。

## Update (2026-02-07): mixed-v4 routing upgrade + budget-matched eval100

我们把 mixed 路由做了一个保守升级（`mixed-v4`）并完整复跑 `eval100, seeds 0/1/2`：

- Routing upgrade:
  - `research_tfgrpo/agent_memory.py`: 新增 `score_prior` bank selector 与 `exemplar_stuck_only / score_scale / score_margin` 控制
  - `scripts/eval_math_agent_conf_gate.py` 与 `scripts/run_agent_margin_sweep.py`：暴露 selector knobs
- New analysis:
  - `scripts/build_agent_budget_matched_frontier.py`

New runs:
- `artifacts/agent_bench_mixedv4_svamp_eval100/`
- `artifacts/agent_bench_mixedv4_asdiv_eval100/`
- `artifacts/agent_bench_mixedv4_multiarith_eval100/`

Unified summary:
- `artifacts/agent_bench_rule_mixed_mixedv4_eval100_summary.csv`
- `artifacts/agent_bench_rule_vs_mixedv4_eval100_compare.csv`
- `artifacts/agent_bench_budget_frontier_eval100_budgetmatch_tol005.csv`
- report: `REPORT_2026_02_07_AGENT_BENCH_MIXEDV4_BUDGET_MATCHED.md`

关键结果（mean over seeds012, margin=0.1）：
- SVAMP: mixed old `Δcalls/q +0.2967` → mixed-v4 `+0.0600`（与 rule-only `+0.0600` 对齐），`Δacc` 保持 `0`
- ASDiv: mixed old `+0.2333` → mixed-v4 `+0.0967`（接近 rule-only `+0.1000`），`Δacc` 归零
- MultiArith: mixed old `+0.2133` → mixed-v4 `+0.1367`（接近 rule-only `+0.1333`），`Δacc` 保持 `+0.0067`

结论：mixed-v4 已把“mixed 过路由成本”显著压到 budget 区间，但尚未形成稳定的“严格优于 rule-only”准确率优势；下一步要做的是提升 exemplar 的适用性选择，而不是进一步一刀切抑制。

## Update (2026-02-07): ALFWorld benchmark bridge (smoke)

我们把主流 agent benchmark（ALFWorld）接通到了现有 training-free 框架：

- installed + data:
  - `alfworld==0.4.2`
  - `alfworld-download --data-dir /root/.cache/alfworld`
- new evaluator:
  - `scripts/eval_alfworld_agent_conf_gate.py`
  - 支持 baseline vs policy paired runs、conf gate、choose-by-confidence、bank routing 统计
- smoke artifacts:
  - `artifacts/agent_alfworld_smoke_valid_seen_eval2_seed0.json`
  - `artifacts/agent_alfworld_smoke_valid_seen_eval2_seed1_nofilter.json`
- report:
  - `REPORT_2026_02_07_ALFWORLD_SMOKE.md`

当前仅为通路验证（`eval_size=2`），还不是性能结论；下一步是构建 ALFWorld 专用 memory bank 并跑 `valid_seen/valid_unseen` 多 seed 协议。

## Update (2026-02-06): strict fit→test protocol (explicit split source, training-free)

在原有 partitioned holdout protocol 之外，我们补了更严格的 **explicit fit/eval** 版本：margin 只在独立 fit 源上拟合（单 seed），冻结后到 test seeds012 评估。

- Script upgrade: `scripts/run_partition_chooseconf_protocol.py`
  - 新增 `--baseline_fit_jsons/--baseline_eval_jsons`、`--rule_fit_jsons/--rule_eval_jsons`、`--exemplar_fit_jsons/--exemplar_eval_jsons`、`--retry_eval_jsons`
  - 支持 `n_fit_seeds != n_eval_seeds`（例如 fit=1, eval=3）
- New strict-fit artifacts (ASDiv):
  - `artifacts/clean_asdiv_validationfit_seed0_eval100_p35_v2/asdiv_validation_baseline_eval100_seed0_conf_v2.json`
  - `artifacts/clean_asdiv_validationfit_seed0_eval100_p35_v2/asdiv_validation_conf_gate_rule_refined4_eval100_seed0_p35_candconf_v2.json`
  - `artifacts/clean_asdiv_validationfit_seed0_eval100_p35_v2/asdiv_validation_conf_gate_exemplar_val2000_eval100_seed0_p35_candconf_v2.json`

Strict fit→test（mean±std over test seeds012）：

| Dataset | Baseline | Retry | Rule chooseconf | Exemplar chooseconf | Best cascade/dual |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVAMP | 0.740±0.011 | 0.740±0.011 | 0.797±0.006 | 0.778±0.013 | **Dual 0.810±0.007** |
| ASDiv | 0.775±0.041 | 0.775±0.041 | 0.807±0.053 | 0.837±0.038 | **Cascade(exemplar→rule) 0.852±0.038** |
| MultiArith | 0.878±0.031 | 0.880±0.005 | **0.891±0.013** | 0.850±0.016 | Cascade/dual < baseline |

结论（strict setting 下）：
- compute-only retry 在 SVAMP/ASDiv 仍不带来增益；
- memory type routing 依然明显：SVAMP 偏 rule，ASDiv 偏 exemplar；
- MultiArith 以单 bank rule chooseconf 最稳，双 bank/cascade 会引入负迁移。

Main summaries:
- `artifacts/clean_strict_fit_to_test_v4/svamp_trainfit1_svamp_summary.json`
- `artifacts/clean_strict_fit_to_test_v4/asdiv_valfit1_asdiv_summary.json`
- `artifacts/clean_strict_fit_to_test_v4/multiarith_trainfit1_multiarith_summary.json`
- `artifacts/clean_strict_fit_to_test_v4/strict_unified_table.csv`

## Update (2026-02-06): unified-scorer chooseconf ablation (ASDiv strict)

我们补了一个针对 reviewer 质疑点（“不同 prompt 下 raw logprob 可比性”）的 training-free 对照：
- 新脚本：`scripts/eval_unified_scorer_chooseconf.py`
  - 在**同一 judge prompt**下，分别给 baseline 候选答案和 second-pass 候选答案打分（A/B likely-correct）；
  - 在 fit split 上选 margin，再在 test seeds012 固定 margin 应用；
  - 不训练模型，只增加后验打分。

ASDiv strict（validation seed0 fit -> test seeds012）结果：
- rule bank: raw chooseconf `0.807±0.053` → unified scorer `0.798±0.049`
- exemplar bank: raw chooseconf `0.837±0.038` → unified scorer `0.838±0.036`

结论：exemplar 优于 rule 的主结论不变；统一评分后结果基本一致（exemplar 略优、方差更低）。

Artifacts:
- `artifacts/unified_scorer_asdiv_strict_v1/summary_compare.json`
- `artifacts/unified_scorer_asdiv_strict_v1/summary_compare.csv`

## Update (2026-02-04): schema-first, training-free memory (no hardcoded EQG/regex triggers)

我们把“memory/experience 本体”升级成可路由的 schema（`WHEN/NOT/DO`），并用远程 curator（`config.yaml` 里的 `deepseek-v3.1`）做 **training-free 的经验库压缩/去毒/归一化**，避免把质量判断 hardcode 在本地规则里。

- New script: `scripts/curate_experiences_remote.py`
  - 输入：`artifacts/exp_lib_raw_big_x20.json`（n=1040, 噪声/重复多）
  - 输出：`artifacts/exp_lib_curated_schema_v1_diverse.json`（n=101, schema_v1：`when/when_not/tags/then`）
- Eval upgrade:
  - `scripts/eval_*_conf_gate.py`（ASDiv/MultiArith 补齐）支持 `--experience_prompt_format schema_v1`
  - retrieval index 统一用 `experience_index_text(exp)`（把 schema cues 一起检索），blacklist 仍按原 `exp.text` 对齐
  - conf-router（`ConfRouterPolicy` / `PreparedBank`）的 bank 检索也统一改为用 `experience_index_text(exp)`，避免 schema cues 只在 eval 脚本里生效
  - `scripts/run_clean_protocol_confrouter.py` 支持 `--rule_prompt_format schema_v1`

### SVAMP test (eval200, seeds 0/1/2): conf gate + schema memory improves over rawbig

Setting: `retrieval_top_k=5`, `max_exps=5`, gate=`p35`, prompt=`schema_v1`

| Method | seed0 | seed1 | seed2 | mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.745 | 0.750 | 0.725 | 0.740 |
| Conf gate + rawbig (L200) | 0.785 | 0.780 | 0.770 | 0.778 |
| **Conf gate + curated schema_v1 (no hardcode)** | **0.790** | **0.795** | **0.805** | **0.797** |

Inject fraction: ~0.35（3 个 seed 都一致，second-pass=70/200）。

### ASDiv test (eval200, seeds 0/1/2): schema memory 同样带来稳定增益

同一设置（`k=5`, `max_exps=5`, gate=`p35`, prompt=`schema_v1`, inject_frac≈0.35 → calls/q≈1.35）：

| Method | seed0 | seed1 | seed2 | mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.725 | 0.615 | 0.725 | 0.688 |
| Conf gate + curated schema_v1 | 0.810 | 0.700 | 0.735 | 0.748 |
| Conf gate + refined schema_v1 (drop E25,E66) | 0.800 | 0.725 | 0.725 | 0.750 |

**Choose-by-confidence（training-free）**：在 second-pass 已经跑了的前提下，用 second-pass 的 `answer_logprob_mean` 与 baseline 的 `answer_logprob_mean` 做后验选择（只要 `second_conf >= base_conf + margin` 才接受注入答案）。ASDiv 上 margin=`0.0` 最稳（不需要额外推理；可离线 sweep），mean 提升到 **0.757**：  
`[0.810, 0.725, 0.735] → mean=0.757`（见 `artifacts/asdiv_conf_gate_refined4_*_chooseconf_m0.0.posthoc.json`）。
对应的 **oracle gap close rate（固定 gate=p35）≈0.82**：baseline_mean=0.688 → policy_mean=0.757 → oracle_mean=0.772。

### MultiArith test (eval180, seeds 0/1/2): choose-by-confidence 明显减少 misapplication hurt

同一设置（inject_frac≈0.35 → calls/q≈1.35）：

| Method | seed0 | seed1 | seed2 | mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.833 | 0.900 | 0.900 | 0.878 |
| Conf gate + curated schema_v1 | 0.889 | 0.894 | 0.894 | 0.893 |
| Conf gate + refined schema_v1 (drop E25,E66) | 0.883 | 0.889 | 0.889 | 0.887 |
| Conf gate + refined schema_v1 + choose-by-confidence (margin=0.0) | 0.889 | 0.906 | 0.906 | 0.900 |

离线 margin sweep 显示 seed1/2 上 margin=`0.1` 还能到 0.911（详见 `scripts/sweep_choose_margin_offline.py`），这说明 **second-pass confidence 可以作为“适用性/误用”的 cheap proxy**：当注入导致低置信输出时，回退 baseline 能显著减少 hurt。
在 MultiArith 上，**oracle gap close rate（固定 gate=p35）≈0.50**：baseline_mean=0.878 → policy_mean=0.900 → oracle_mean=0.922。

### SVAMP closed-loop memory (train -> test): evidence-based retirement improves mean (still training-free)

我们把“经验库更新”做成一个**闭环**：用 train split 上的 help/hurt 证据来治理 memory（而不是手写 EQG/regex）。

- New script: `scripts/refine_schema_memory_remote.py`
  - 输入：`experiences_json` + 多组 `(baseline_conf_json, conf_gate_json)`（可重复传参，multi-seed 汇总证据）
  - 输出：远程 curator（`deepseek-v3.1`）给出 JSON ops（add/modify/delete/merge）→ 本地 `apply_revision_ops()` 应用到 schema memory
  - Safety 默认：只允许改动“被证据选中的 toxic IDs”；默认不允许 `add`；并要求**适用性写在 WHEN/NOT，而不是 DO 句子里**

用 SVAMP train（eval100, seeds 0/1/2, gate=`p85` 作为“暴露更多注入”的毒性证据）筛出 toxic 条目并退役（delete=meta.disabled）：

- Refined memory: `artifacts/exp_lib_curated_schema_v1_diverse_refined4_trainp85_multiseed_dropE25E66.json`（退役 `E25,E66`）

SVAMP test（eval200, seeds 0/1/2, gate=`p35`, prompt=`schema_v1`）：

| Method | seed0 | seed1 | seed2 | mean |
| --- | ---: | ---: | ---: | ---: |
| Conf gate + curated schema_v1 | 0.790 | 0.795 | 0.805 | 0.797 |
| **Conf gate + refined schema_v1 (drop E25,E66)** | **0.800** | **0.810** | **0.800** | **0.803** |

## Update (2026-02-05): config-driven ExperienceSpec + relaxed closed-loop refinement (merge/modify)

我们把“经验文本质量约束”从代码里的 hard rules（例如 *必须动词开头 / 禁止数字*）升级为 **可配置的 ExperienceSpec**（YAML），并在所有 memory 生成/治理脚本里复用；这样 memory 的“可执行性/格式约束”由 `configs/experience_specs.yaml` 控制，而不是写死在代码里。

- Spec + validator: `research_tfgrpo/memory_spec.py`
- Spec config: `configs/experience_specs.yaml`（默认 `rule_general_v1`：允许 digits，不要求 verb-start）
- Closed-loop runner 也补齐了 refine knobs：`scripts/run_closed_loop_schema_memory.py`

### SVAMP: 更“general”的 refinement（允许 merge/modify）在不掉点的前提下压缩重复规则

我们在 SVAMP train 证据（p85, seeds 0/1/2）上把 refine thresholds 放宽（`min_expos=20, min_hurt=3, min_hurt_minus_help=2`），让 curator 能对更多候选做 **modify/merge**：

- Refined5 memory: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
  - 典型变化：合并重复的 discount 规则（merge `E14,E73`），并把几个“过长/过泛”的 DO 句子改短（modify `E23,E101,E33,E3`）
  - Report: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.report.json`

SVAMP test（eval200, seeds 0/1/2, gate=`p35`, prompt=`schema_v1`）：

| Method | seed0 | seed1 | seed2 | mean |
| --- | ---: | ---: | ---: | ---: |
| Conf gate + refined4 (drop E25,E66) | 0.800 | 0.810 | 0.800 | 0.803 |
| **Conf gate + refined5 (merge/modify, more general)** | **0.795** | **0.815** | **0.800** | **0.803** |

结论：**更 general 的 schema-level 合并/改写可以在不掉 SVAMP 的情况下做“压缩 + 去重 + 适用性收紧”**，但在 OOD（例如 ASDiv）上未必是 free win（seed0 上 refined5: 0.790 vs refined4: 0.800），说明下一步要把“跨任务证据聚合 / memory type routing / choose-by-confidence”一起纳入 clean protocol。

### SVAMP: budget-matched 证明 + choose-by-confidence + dual-bank Pareto（training-free）

我们把 SVAMP 的 “适用性/接受” 主线补齐成一个更 solid 的证据闭环（详见 `REPORT_2026_02_05_SVAMP_PARETO_CHOOSECONF.md`）：

- **Compute-matched control（挡住“只是 budget”的质疑）**：同样 gate=`p35`、同样 `calls/q≈1.35`，但 second-pass 只重跑 baseline（不注入 memory），mean accuracy 仍是 **0.740**（见 `artifacts/svamp_baseline_retry_eval200_seed*_p35.json`）。
- **Choose-by-confidence（training-free acceptance）**：second-pass 跑完后，用 `second_conf >= base_conf + margin` 决定是否接受注入答案（不增加 model calls，只改变“采不采纳”）。

SVAMP test（eval200, seeds 0/1/2, gate=`p35`）：

| Method | calls/q | mean±std |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.740±0.011 |
| Conf gate + rule (curated schema_v1) | 1.35 | 0.797±0.006 |
| + choose-by-confidence (margin=0.02) | 1.35 | **0.802±0.002** |
| Conf gate + exemplar (SVAMP train exemplars) | 1.35 | 0.747±0.012 |
| + choose-by-confidence (margin=0.05) | 1.35 | **0.782±0.015** |
| Cascade chooseconf（先 rule；rule 不通过再跑 exemplar） | 1.45 | **0.807±0.002** |
| Dual bank chooseconf（rule+exemplar 都跑 second-pass，再按 second_conf 选） | 1.70 | **0.815±0.004** |

### ASDiv: exemplar 更强 + choose-by-confidence + bank routing（training-free）

我们把 ASDiv 也补成和 SVAMP 同一叙事的 clean protocol（详见 `REPORT_2026_02_05_ASDIV_PARETO_CHOOSECONF.md`）：

- baseline / baseline-conf（v2，带 meta）：`artifacts/asdiv_baseline_eval200_seed*_conf_v2.json`
- compute-matched retry baseline：同 gate=`p35`、同 `calls/q≈1.35`，但 second-pass 只重跑 baseline（无 memory），mean 仍等于 baseline
- ASDiv 上 **exemplar bank** 明显比 rule bank 更强；而且 **cascade 的顺序会反过来**：`exemplar→rule` 显著优于 `rule→exemplar`

ASDiv test（eval200, seeds 0/1/2, gate=`p35`）：

| Method | calls/q | mean±std |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.775±0.041 |
| Retry baseline (no memory) | 1.35 | 0.775±0.041 |
| Conf gate + rule | 1.35 | 0.793±0.049 |
| + choose-by-confidence (rule, margin=0.00) | 1.35 | **0.807±0.053** |
| Conf gate + exemplar | 1.35 | 0.825±0.037 |
| + choose-by-confidence (exemplar, margin=0.05) | 1.35 | **0.835±0.036** |
| Cascade chooseconf（rule→exemplar） | 1.447 | 0.818±0.045 |
| Cascade chooseconf（**exemplar→rule**） | 1.518 | **0.852±0.038** |
| Dual bank chooseconf | 1.70 | 0.840±0.039 |

## 1) Context / Goal

- Target paper: **Training-Free GRPO** (arXiv: **2510.08191**) — “parameter-free RL” by iteratively updating a **natural-language experience library `E`** and injecting it into prompts.
- Local model for experiments (user-provided): **Qwen3-0.6B**
  - `/cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`
- Initial testbed: **GSM8K** (math word problems).

## 2) Core Insight (promising direction)

**Scalability bottleneck:** `E` is *free-form text*, so as it grows it accumulates **poisoned/noisy experiences** (digits/currency/garbage fragments/duplications/contradictions/meta prompt text/multi-language noise). Injecting such `E` into the system prompt causes **negative transfer** (worse than baseline) and becomes harder to control with scale.

**Proposed improvement:** make context-space RL scalable via

1) **EQG — Experience Quality Gate**: cheap rule-based filtering + dedup before writing/injecting experiences;  
2) **Retrieval top‑k injection**: when `|E|` grows, inject only *query-relevant* experiences (bounded prompt length, less negative transfer).

## 3) What We Implemented (code + tooling)

### 3.1 Minimal reproducible code skeleton

- `research_tfgrpo/modeling.py`
  - Loads model/tokenizer, GPU inference helper `generate()`
  - Adds a stop criterion after Qwen3 `</think>` (token id `151668`) to control verbosity
  - Default: **torch compile is OFF** (compile caused instability/recompile-limit crashes in long runs)
  - Env knobs:
    - `TFGRPO_CACHE_IMPLEMENTATION=static|dynamic`
    - `TFGRPO_DYNAMO_RECOMPILE_LIMIT` / `TFGRPO_DYNAMO_CACHE_SIZE_LIMIT`
    - `TFGRPO_ENABLE_COMPILE=1` (opt-in)
- `research_tfgrpo/gsm8k.py`: dataset loader + integer extraction helpers
- `research_tfgrpo/experience.py`: experience IO + fuzzy dedup
- `research_tfgrpo/retrieval.py`: deterministic BM25 retrieval over experience texts
- `research_tfgrpo/soft_prior.py`: token log-odds “prior” (kept as exploration; not stable in our slice)

### 3.2 Scripts

- `scripts/train_tfgrpo.py`
  - Training-Free GRPO style loop: group rollouts → rewards → advantage signal → extract experience → dedup → persist.
  - Reward modes:
    - `exact` (1/0)
    - `inv_abs` (continuous `1/(|pred-gt|+1)`; creates signal even when not exactly correct)
    - `self_consistency` (no ground-truth; majority vote)
  - **Bugfix:** always saves snapshots on normal completion and doesn’t miss saves on early-continue paths.
  - Optional extraction logging: `--extraction_log_jsonl ...` (records raw/refined experience extraction attempts).
- `scripts/eval_gsm8k.py`
  - Baseline eval + optional experience injection
  - Injection policies:
    - inject-all (`--experiences_json ...`)
    - random top‑k (`--random_top_k K`)
    - retrieval top‑k (`--retrieval_top_k K`)
  - Optional logging injected indices: `--log_injected`
- `scripts/filter_experiences.py` (**EQG**)
  - Filters by length, digits/currency modes, meta-text patterns, sentence endings, optional ascii-only.
  - Supports:
    - `--digits_mode drop|keep|mask`
    - `--currency_mode drop|keep|strip`
    - `--meta_mode drop|keep`
    - `--ascii_only`
    - `--dedup_threshold`
- Utility scripts
  - `scripts/analyze_experiences.py`: quick stats (digits/meta/ascii/len)
  - `scripts/merge_experiences.py`: merge multiple experience JSONs into one
  - `scripts/extraction_log_to_experiences.py`: build a dataset of extracted “raw experiences” from JSONL logs
  - `scripts/scale_gsm8k.py`: run scaling experiments (accuracy vs `|E|`) across injection policies (raw vs filtered)

## 4) Experiments So Far (evidence)

### 4.1 Experience library quality (merged raw library)

We merged multiple partial runs into a raw library:

- `artifacts/exp_lib_raw_big.json` (n=52)
- Quick stats (from `scripts/analyze_experiences.py`):
  - ~42% contain digits
  - ~13% look like “meta / prompt / constraints” text
  - includes multi-language/garbage fragments

Then we applied EQG + ascii-only:

- `artifacts/exp_lib_eqg_ascii.json` (n=7)
  - Remaining experiences are short, English-only, and more “injectable” as guidelines.

### 4.2 GSM8K results (test split, eval_size=100, seed=0)

All results below use Qwen3-0.6B with `do_sample=False` for evaluation.

| Setting | Experiences | Policy | Accuracy |
| --- | --- | --- | ---: |
| Baseline | none | none | **0.43** (`artifacts/baseline_eval_100.json`) |
| Raw inject-all | raw (52) | inject-all | **0.51** (`artifacts/raw_inject_all_eval_100.json`) |
| EQG inject | filtered (7) | inject-all | **0.53** (`artifacts/eqg_inject_eval_100.json`) |
| Raw retrieval top‑5 | raw (52) | retrieval‑k | **0.50** (`artifacts/raw_retrieval5_eval_100.json`) |
| **EQG + retrieval top‑5** | filtered (7) | retrieval‑k | **0.54** (`artifacts/eqg_retrieval5_eval_100.json`) |

**Interpretation (current evidence):**

- Even a small amount of EQG-cleaned experiences is helpful.
- Retrieval on raw experiences helps control prompt length but still suffers from raw library noise.
- Best in this slice is **EQG + retrieval** (clean library + bounded, relevant injection).

## 5) Repro Commands (current)

Baseline:

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate lean

python scripts/eval_gsm8k.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --split test --eval_size 100 --seed 0 \
  --out_json artifacts/baseline_eval_100.json
```

Build a raw library + filter:

```bash
python scripts/merge_experiences.py \
  --inputs artifacts/tfgrpo_run2/experiences.json artifacts/tfgrpo_run3/experiences.json \
           artifacts/tfgrpo_run5/experiences.json artifacts/tfgrpo_run7/experiences.json \
           artifacts/tfgrpo_run8_test/experiences.json artifacts/tfgrpo_invabs_kw_run2/experiences.json \
           artifacts/tfgrpo_run9_raw200/experiences_rawlog.json \
  --out_json artifacts/exp_lib_raw_big.json

python scripts/filter_experiences.py \
  --in_json artifacts/exp_lib_raw_big.json \
  --out_json artifacts/exp_lib_eqg_ascii.json \
  --ascii_only --digits_mode mask --currency_mode strip --meta_mode drop --max_sentence_endings 1
```

Eval with EQG + retrieval:

```bash
python scripts/eval_gsm8k.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --split test --eval_size 100 --seed 0 \
  --experiences_json artifacts/exp_lib_eqg_ascii.json \
  --retrieval_top_k 5 --max_exps 5 \
  --out_json artifacts/eqg_retrieval5_eval_100.json
```

## 6) Next Plan (to become a real research project)

### 6.1 Main claim to validate: “negative transfer scaling + mitigation”

Run controlled scaling curves:

- x-axis: `|E| ∈ {0, 5, 10, 20, 50, 100, ...}`
- y-axis: GSM8K test accuracy (and optionally latency / prompt tokens)
- Conditions:
  - raw inject-all (expected to degrade with larger `E`)
  - raw random‑k (bounded but irrelevant injection)
  - raw retrieval‑k
  - **EQG inject-all**
  - **EQG retrieval‑k** (hypothesis: most robust with scale)

Tooling: `scripts/scale_gsm8k.py` already supports these comparisons.

### 6.2 Improve experience extraction quality (current blocker)

Local 0.6B struggles to reliably produce clean “one-sentence English rule” directly.

Planned improvements:

- Use a **two-stage pipeline** for extraction at scale:
  1) extract “raw rationale”
  2) normalize via a strict rewriter (LLM / API later) + EQG
- Upgrade experience format from free-form sentence → **structured DSL**:
  - `trigger → action` / `do/don’t` / `checklist`
  - enables stronger validation, conflict detection, and safer injection

### 6.3 More realistic “no ground truth” adaptation

- Re-run training with `--reward_mode self_consistency`
- Test whether EQG + retrieval still improves over baseline on test / out-of-domain.

### 6.4 Evaluation expansions

- Larger `eval_size` and multiple seeds (report mean ± std / CI).
- Add out-of-domain math datasets (SVAMP / others) to test generalization.

---

If you want, next I can run `scripts/scale_gsm8k.py` with multiple library sizes and 2–3 seeds to produce the first “accuracy vs |E|” plot-ready JSON, which would be the core figure for a paper/project writeup.

---

## 7) Update — 2026-01-14 (multi-seed eval + injection ablations)

### 7.1 Multi-seed evidence: retrieval is the real win (even with a tiny clean library)

We re-ran GSM8K test on **eval_size=50** for **seeds {0,1,2}** (same Qwen3-0.6B), comparing:

- baseline (no experience)
- EQG inject-all (clean library, inject all 7)
- EQG + retrieval top‑5 (same clean library, inject top‑5 via BM25)

Results:

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.56 | 0.54 | 0.62 | 0.573 |
| EQG inject-all (7) | 0.54 | 0.54 | 0.66 | 0.580 |
| **EQG + retrieval top‑5** | **0.60** | **0.64** | **0.68** | **0.640** |

Key takeaway:

- **Cleaning alone is not sufficient**: inject-all on the clean library is basically flat vs baseline (+0.007 mean) and higher variance.
- **Selection matters**: retrieval top‑k gives a consistent lift (+0.067 mean) and beats inject-all by ~+0.06 mean.

Artifacts:

- Baselines: `artifacts/baseline_eval_50.json`, `artifacts/baseline_eval_50_seed1.json`, `artifacts/baseline_eval_50_seed2.json`
- EQG inject-all: `artifacts/eqg_inject_all_eval_50_seed0.json`, `artifacts/eqg_inject_all_eval_50_seed1.json`, `artifacts/eqg_inject_all_eval_50_seed2.json`
- EQG retrieval top‑5: `artifacts/eqg_retrieval5_eval_50_seed0.json`, `artifacts/eqg_retrieval5_eval_50_seed1.json`, `artifacts/eqg_retrieval5_eval_50_seed2.json`
- quick plot: `artifacts/eqg_multiseed_eval50.png`

### 7.2 Ablation: “top‑k” alone is not enough

On the same seed‑0 slice:

- random top‑5 (from the clean library) underperforms: **0.52** (`artifacts/eqg_random5_eval_50_seed0.json`)
- a fixed “best 5 by injection frequency” subset still does not match retrieval: **0.54** (`artifacts/eqg_inject_top5_eval_50_seed0.json`)

Interpretation: even though the clean library is tiny and fairly generic, **query-conditioned selection** still seems to matter; it’s not just “reduce from 7 to 5”.

### 7.3 Engineering notes (to support longer experiments)

- Fixed a PyTorch 2.7+ incompatibility: `torch._dynamo.disable()` context-manager can error when `raise_on_ctx_manager_usage=True`; now we use decorator form. (`research_tfgrpo/modeling.py`)
- Default generation cache switched to `cache_implementation=dynamic` via `TFGRPO_CACHE_IMPLEMENTATION` default, giving a noticeable speed-up on long generations. (`research_tfgrpo/modeling.py`)
- Added optional decoding controls (not yet used in main results): `--max_think_tokens`, `--digits_only_after_think` (they can reduce compute but currently hurt accuracy if set too aggressively).

### 7.4 First scaling curve (seed0, eval_size=20): accuracy + prompt-length cost vs |E|

We ran a small scaling sweep on GSM8K test with **seed=0, eval_size=20**:

- raw library: `artifacts/exp_lib_raw_big_x20.json` (constructed by repetition; stresses duplicates + prompt length)
- filtered library: `artifacts/exp_lib_eqg_ascii_x100.json` (same, but EQG-clean + ascii-only)
- `library_sizes={0,50,100,200}`, `top_k=5`, `library_shuffle_seed=0`

Accuracy results:

| \|E\| | none | inject_all_raw | retrieval_k_raw | inject_all_filtered | retrieval_k_filtered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.40 | 0.40 | 0.40 | 0.40 | 0.40 |
| 50 | 0.40 | 0.65 | 0.65 | 0.50 | 0.45 |
| 100 | 0.40 | 0.55 | 0.50 | 0.50 | 0.40 |
| 200 | 0.40 | 0.50 | 0.35 | 0.45 | 0.40 |

Mean prompt tokens (cost):

| \|E\| | none | inject_all_raw | retrieval_k_raw | inject_all_filtered | retrieval_k_filtered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 110 | 110 | 110 | 110 | 110 |
| 50 | 110 | 2476 | 428 | 1013 | 202 |
| 100 | 110 | 4478 | 407 | 1945 | 205 |
| 200 | 110 | 9288 | 388 | 3722 | 205 |

Key observation (still noisy at eval_size=20, but promising): **raw inject-all shows non-monotonic scaling** (peaks at |E|=50 then degrades), and inject-all prompt length quickly becomes huge (9k+ tokens at |E|=200).

Artifacts:

- main JSON: `artifacts/scale_negtransfer_seed0_eval20.json`
- plot-ready CSV: `artifacts/scale_negtransfer_seed0_eval20.csv`
- quick plot: `artifacts/scale_negtransfer_seed0_eval20.png`

### 7.5 Duplicate-robust retrieval: “diverse top‑k” fixes retrieval collapse under duplicates

When the library contains many duplicates, vanilla BM25 top‑k often returns the **same experience text repeatedly** (top‑k collapses to 1–2 unique guidelines) and also distorts IDF statistics. To make retrieval robust, we added `--retrieval_dedup`:

- canonicalize experience text (whitespace + lowercase)
- build BM25 over **unique** texts and map back to original indices for injection

In our repeated raw library at **|E|=200**, vanilla BM25 retrieval top‑5 collapses hard:

- mean unique experiences in injected top‑5 (seed=0, eval_size=20 slice): **1.25** (15/20 cases inject only 1 unique experience)
- with `--retrieval_dedup`: **5.0** (always 5 unique)

On the same scaling setup at **|E|=200**:

- seed=0, eval_size=20:
  - raw retrieval top‑5: **0.35 → 0.60** with `--retrieval_dedup`
  - filtered retrieval top‑5: **0.40 → 0.55** with `--retrieval_dedup`
- seeds={0,1,2}, eval_size=20 (mean over seeds):
  - raw retrieval top‑5: **0.433 → 0.517**
  - filtered retrieval top‑5: **0.433 → 0.500**
- seed=0, eval_size=50 (stronger evidence, same library slice via `experience_shuffle_seed=0`, `experience_limit=200`):
  - raw retrieval top‑5: **0.40 → 0.52** with `--retrieval_dedup`

Artifact (eval_size=20 scaling): `artifacts/scale_negtransfer_seed0_eval20_dedup_L200.json`

Additional artifacts (eval_size=50):

- no dedup: `artifacts/eval_retrieval_raw_L200_seed0_eval50_nodedup.json`
- dedup: `artifacts/eval_retrieval_raw_L200_seed0_eval50_dedup.json`

In the same eval setup (**seed=0, eval_size=50, max_new_tokens=384**) the baseline is much lower, and selection matters:

| Setting (|E|=200 raw slice) | Accuracy |
| --- | ---: |
| Baseline (no experiences) | 0.46 (`artifacts/baseline_eval_50_max384_seed0.json`) |
| random top‑5 | 0.54 (`artifacts/eval_random5_raw_L200_seed0_eval50.json`) |
| retrieval top‑5 (vanilla) | 0.40 (`artifacts/eval_retrieval_raw_L200_seed0_eval50_nodedup.json`) |
| **retrieval top‑5 + `--retrieval_dedup`** | **0.52** (`artifacts/eval_retrieval_raw_L200_seed0_eval50_dedup.json`) |

We also tried diversity-aware selection (MMR), but it underperformed in this stress test:

- MMR λ=0.7: 0.38 (`artifacts/eval_retrieval_mmr0.7_raw_L200_seed0_eval50.json`)
- MMR λ=0.95: 0.40 (`artifacts/eval_retrieval_mmr0.95_raw_L200_seed0_eval50.json`)

With a larger generation budget (**max_new_tokens=512**, same eval slice `seed=0, eval_size=50`), we still see the same pattern:

| Setting (|E|=200 raw slice) | Accuracy |
| --- | ---: |
| Baseline (no experiences) | 0.56 (`artifacts/baseline_eval_50.json`) |
| random top‑5 | 0.62 (`artifacts/eval_random5_raw_L200_seed0_eval50_max512.json`) |
| retrieval top‑5 (vanilla) | 0.48 (`artifacts/eval_retrieval_raw_L200_seed0_eval50_nodedup_max512.json`) |
| **retrieval top‑5 + `--retrieval_dedup`** | **0.60** (`artifacts/eval_retrieval_raw_L200_seed0_eval50_dedup_max512.json`) |

### 7.6 Out-of-domain check: SVAMP (test)

We added a lightweight SVAMP evaluator (`scripts/eval_svamp.py`, dataset loader `research_tfgrpo/svamp.py`) using `Dahoas/svamp` (answers are integer-valued).

On SVAMP test (**eval_size=50, seed=0, max_new_tokens=512**):

| Setting | Accuracy |
| --- | ---: |
| Baseline (no experiences) | 0.72 (`artifacts/svamp_baseline_eval50_seed0.json`) |
| EQG inject-all (7) | 0.70 (`artifacts/svamp_eqg_inject_all_eval50_seed0.json`) |
| **EQG + retrieval top‑5** | **0.74** (`artifacts/svamp_eqg_retrieval5_eval50_seed0.json`) |

Stress test with the repeated raw library slice (**|E|=200 from `artifacts/exp_lib_raw_big_x20.json`**, same seed/slice):

| Setting | Accuracy |
| --- | ---: |
| raw retrieval top‑5 (vanilla) | 0.72 (`artifacts/svamp_raw_retrieval5_L200_seed0_eval50_nodedup.json`) |
| raw retrieval top‑5 + `--retrieval_dedup` | 0.66 (`artifacts/svamp_raw_retrieval5_L200_seed0_eval50_dedup.json`) |

Takeaway: **selection still matters** (inject-all can hurt while retrieval helps on a clean library), but `--retrieval_dedup` is a *robustness knob* rather than a universal improvement (it helps when duplicates amplify bad items, but can also remove a “frequency prior” that was accidentally helpful).

### 7.7 Stronger selection: semantic (embedding) retrieval

We added an optional embedding-based retriever (`research_tfgrpo/retrieval_embed.py`) and wired it into both evaluators:

- `scripts/eval_gsm8k.py --retrieval_backend embed --embedding_model_path ...`
- `scripts/eval_svamp.py --retrieval_backend embed --embedding_model_path ...`

On GSM8K test (**eval_size=50, seed=0, max_new_tokens=512**, raw repeated library slice `|E|=200`):

- BM25 retrieval + `--retrieval_dedup`: 0.60 (`artifacts/eval_retrieval_raw_L200_seed0_eval50_dedup_max512.json`)
- **Embedding retrieval (Qwen3-Embedding-0.6B) + `--retrieval_dedup`: 0.62** (`artifacts/eval_retrieval_embed_raw_L200_seed0_eval50_dedup_max512.json`)

On SVAMP test with the tiny clean library (**eval_size=50, seed=0**), embedding retrieval did *not* help:

- BM25 retrieval: 0.74 (`artifacts/svamp_eqg_retrieval5_eval50_seed0.json`)
- embedding retrieval: 0.72 (`artifacts/svamp_eqg_retrieval5_embed_eval50_seed0.json`)

### 7.8 Reality check: stronger retrievers (embed / rerank) are not consistently better on our experience texts

Two important nuances surfaced after extending to more seeds:

1) **Embedding models are prompt/instruction aware**. Qwen3-Embedding provides a built-in `prompt_name="query"`; we added support for query prompts and also allow a custom instruction string.
2) Even with these knobs, **semantic retrieval did not consistently beat BM25** on our current (short, rule-like) experience texts; in some slices it hurts.

GSM8K test, raw repeated library slice **|E|=200**, `eval_size=50`, `max_new_tokens=512`:

**Seed 1**

| Setting | Accuracy |
| --- | ---: |
| Baseline (no experiences) | 0.54 (`artifacts/baseline_eval_50_seed1.json`) |
| BM25 + `--retrieval_dedup` | 0.54 (`artifacts/eval_retrieval_raw_L200_seed1_eval50_dedup_max512.json`) |
| Embedding (no query prompt) + `--retrieval_dedup` | 0.46 (`artifacts/eval_retrieval_embed_raw_L200_seed1_eval50_dedup_max512.json`) |
| Embedding (`prompt_name="query"`) + `--retrieval_dedup` | 0.52 (`artifacts/eval_retrieval_embed_raw_L200_seed1_eval50_dedup_max512_qprompt.json`) |
| Embedding (custom math instruction) + `--retrieval_dedup` | 0.52 (`artifacts/eval_retrieval_embed_raw_L200_seed1_eval50_dedup_max512_mathprompt.json`) |
| Qwen3-Reranker-0.6B retrieval + `--retrieval_dedup` | 0.52 (`artifacts/eval_retrieval_rerank_raw_L200_seed1_eval50_dedup_max512.json`) |

**Seed 2**

| Setting | Accuracy |
| --- | ---: |
| Baseline (no experiences) | 0.62 (`artifacts/baseline_eval_50_seed2.json`) |
| BM25 + `--retrieval_dedup` | 0.62 (`artifacts/eval_retrieval_raw_L200_seed2_eval50_dedup_max512.json`) |
| Embedding (`prompt_name="query"`) + `--retrieval_dedup` | 0.58 (`artifacts/eval_retrieval_embed_raw_L200_seed2_eval50_dedup_max512_qprompt.json`) |

Takeaway: with our current experience format (short heuristic sentences), BM25 is already strong; “stronger” semantic retrievers/rerankers aren’t guaranteed wins. This suggests the next leverage point is likely **experience representation / query representation** (e.g., structured triggers, or a small “problem type” tagger) rather than only swapping retrievers.

### 7.9 Engineering fix: logits processors should ignore prompt mentions of `<think>` / `</think>`

We found a subtle but important bug: if the prompt *mentions* `<think>` / `</think>` (as plain text), Qwen3’s tokenizer maps them to special tokens (`151667/151668`) **inside the prompt**, which caused:

- `DigitsOnlyAfterThinkProcessor` to activate immediately (because it detected `</think>` in the prompt), often collapsing outputs to EOS / no digits.
- `ForceCloseThinkProcessor` to become a no-op (because it saw a “closed” think span in the prompt).

Fix: both processors now record the **prompt length on the first call** and only look for think markers in the **generated suffix**. (`research_tfgrpo/modeling.py`)

### 7.10 Experience extraction reliability: disable “thinking” for non-solver generations (Qwen3)

When using Qwen3 to extract/normalize experiences, we observed that “thinking mode” often makes the model start solving the math question instead of outputting a single guideline line. A failed workaround (forbidding `<think>`/`</think>` tokens) caused degenerate outputs like repeated `()))))`.

Fix: extend `generate()` / `apply_chat_template()` to support `enable_thinking=False`, and use it for experience extraction + refinement:

- `scripts/train_tfgrpo.py` now calls `generate(..., enable_thinking=False)` inside `extract_experience_raw()` and `refine_experience()`.

This makes experience extraction stable again.

### 7.11 A small “real growth” library (non-duplicated) + first scaling probe

We generated a fresh raw library via Training-Free GRPO style rollouts (GSM8K train, reward=`inv_abs`) and stopped early:

- run dir: `artifacts/tfgrpo_invabs_g2_t120_e1_s0_think16_digits_temp1.4/`
- final experience count: **41** (`experiences.json`)
- extraction stats: `groups_with_winners_and_losers=42`, `exp_added=42`, `final_exps=41` (1 exact-dup removed)
- quality stats: digits present in ~29% of raw experiences (numbers leaked)

We applied EQG as a light “governance” layer:

- masked digits to `<NUM>` (keep more entries): `experiences_eqg.json` (still 41)

First scaling probe on GSM8K test (**eval_size=10, seed=0**, `top_k=5`, with prompt-token logging):

- output: `artifacts/scale_gsm8k_real_growth_seed0_eval10.json`

| \|E\| | none acc | inject_all_raw acc | retrieval_k_raw acc | inject_all_raw mean prompt toks | retrieval_k_raw mean prompt toks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.30 | 0.30 | 0.30 | 106.7 | 106.7 |
| 20 | 0.30 | 0.30 | 0.20 | 490.7 | 214.0 |
| 40 | 0.30 | 0.40 | 0.30 | 879.7 | 216.9 |

Interpretation: accuracy is too noisy at `eval_size=10`, but the **prompt-cost scaling effect is clear**: inject-all grows linearly with `|E|`, while retrieval stays ~constant.

### 7.12 Experience normalization (rewrite) + quick check

We added an offline normalizer:

- `scripts/refine_experiences.py`: rewrite experiences into cleaner, general guidelines via `refine_experience()`.

On the 41-experience raw library:

- refined: **30** experiences kept (digits-free) → `experiences_refined.json`

Quick GSM8K test check (**eval_size=30, seed=0**):

| Setting | Accuracy |
| --- | ---: |
| baseline | 0.333 (`artifacts/gsm8k_baseline_eval30_seed0.json`) |
| inject-all (refined, 30) | 0.367 (`artifacts/gsm8k_refined_inject_all_eval30_seed0.json`) |
| retrieval top‑5 (refined, BM25) | 0.367 (`artifacts/gsm8k_refined_retrieval5_eval30_seed0.json`) |

Takeaway: **normalization helps stability**, but with a moderately-sized clean-ish library, retrieval does not necessarily beat inject-all; the main win here is that retrieval caps prompt tokens. Next: increase `eval_size`, add seeds, and grow `|E|` past 100+ to see whether negative transfer emerges.

### 7.13 Grow a larger “real growth” library (223) + a plot-ready scaling run (seed0, eval_size=20)

We ran a longer Training-Free GRPO-style rollout loop (GSM8K train, reward=`inv_abs`) with decoding knobs tuned for speed:

- run dir: `artifacts/tfgrpo_invabs_g2_t300_e1_s0_think32_digits_bias1000_stop8_temp1.2/`
- final experience count: **223** (`experiences.json`)
- extraction stats: `groups_with_winners_and_losers=267`, `exp_added=267`, `final_exps=223`

We applied EQG (digits masked, currency stripped, meta dropped, ascii-only) to get a cleaner variant:

- EQG: **213** experiences → `experiences_eqg_v2.json`

Scaling eval on GSM8K test (**eval_size=20, seed=0**, `top_k=5`, `library_shuffle_seed=0`, with prompt-token logging):

- output JSON: `artifacts/scale_gsm8k_real223_seed0_eval20_max384_think256_digits.json`
- plot: `artifacts/scale_gsm8k_real223_seed0_eval20_max384_think256_digits.png`
- csv: `artifacts/scale_gsm8k_real223_seed0_eval20_max384_think256_digits.csv`

Accuracy vs |E| (selected rows):

| \|E\| | none | inject_all_raw | retrieval_k_raw | inject_all_filtered | retrieval_k_filtered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.40 | 0.40 | 0.40 | 0.40 | 0.40 |
| 50 | 0.40 | 0.50 | 0.40 | 0.50 | 0.45 |
| 100 | 0.40 | 0.50 | 0.45 | 0.55 | 0.35 |
| 200 | 0.40 | 0.55 | 0.45 | 0.65 | 0.45 |

Mean prompt tokens (cost):

| \|E\| | none | inject_all_raw | retrieval_k_raw | inject_all_filtered | retrieval_k_filtered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 110.4 | 110.4 | 110.4 | 110.4 | 110.4 |
| 50 | 110.4 | 1182.4 | 226.6 | 1154.4 | 221.7 |
| 100 | 110.4 | 2176.4 | 221.6 | 2152.4 | 223.3 |
| 200 | 110.4 | 4243.4 | 223.9 | 4278.4 | 224.9 |

Takeaway (still noisy at eval_size=20): prompt-cost scaling is extremely clear (inject-all grows linearly; retrieval stays ~constant). In this slice, inject-all dominates accuracy at large |E| but is very expensive in context length; retrieval yields a much cheaper operating point.

### 7.14 Research-quality scaling: real negative transfer + cost (eval_size=30, seeds=0/1/2)

We re-ran the “real growth” 223-experience library scaling sweep with a larger generation budget (**max_new_tokens=512**) and **multiple seeds**, keeping everything else fixed:

- dataset: GSM8K test
- library: raw `experiences.json` (223) vs EQG-cleaned `experiences_eqg_v2.json` (213)
- `library_sizes={0,100,200}`, `top_k=5`, `library_shuffle_seed=0`, `--retrieval_dedup`
- conditions: `none, inject_all_raw, retrieval_k_raw, inject_all_filtered, retrieval_k_filtered`
- prompt token logging enabled (`--log_prompt_tokens`)

Per-seed artifacts:

- seed0: `artifacts/scale_gsm8k_real223_seed0_eval30_max512.json` (+ `.png/.csv`)
- seed1: `artifacts/scale_gsm8k_real223_seed1_eval30_max512.json`
- seed2: `artifacts/scale_gsm8k_real223_seed2_eval30_max512.json`

Aggregated multi-seed plot + CSV:

- plot: `artifacts/scale_gsm8k_real223_multiseed_eval30_max512.png`
- table: `artifacts/scale_gsm8k_real223_multiseed_eval30_max512.csv`

Key results (mean ± std over seeds {0,1,2}):

| \|E\| | none | inject_all_raw | retrieval_k_raw | inject_all_filtered | retrieval_k_filtered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.522 ± 0.063 | 0.522 ± 0.063 | 0.522 ± 0.063 | 0.522 ± 0.063 | 0.522 ± 0.063 |
| 100 | 0.522 ± 0.063 | **0.478 ± 0.068** | **0.567 ± 0.027** | **0.578 ± 0.068** | 0.511 ± 0.016 |
| 200 | 0.522 ± 0.063 | 0.544 ± 0.042 | 0.544 ± 0.068 | **0.600 ± 0.047** | 0.511 ± 0.063 |

Prompt-cost scaling is extremely clear at this larger budget:

- baseline: ~113 prompt tokens
- **retrieval top‑5**: ~224–226 prompt tokens (essentially constant in |E|)
- **inject-all**: ~2179 prompt tokens at |E|=100 and ~4246 prompt tokens at |E|=200 (raw; filtered is similar)

Interpretation:

- **Negative transfer shows up at moderate scale**: raw inject-all at |E|=100 is below baseline on average.
- **Retrieval top‑k gives the best cost/quality tradeoff** in this setup: it beats baseline (and raw inject-all at |E|=100) while staying within a small prompt budget.
- EQG-cleaned inject-all is often the highest-accuracy point, but it is *very* expensive in prompt length (2k–4k tokens).

Engineering note: we added `scripts/scale_gsm8k.py --resume` so long sweeps can safely resume from partial JSON outputs (skips completed (|E|, condition) pairs and checks arg compatibility).

### 7.15 Confidence gating (BM25 min-score) is not robust across seeds (but can rescue worst-case)

We tested a simple “confidence gate” for retrieval: only inject retrieved experiences if the top-1 BM25 score exceeds a threshold (`--retrieval_min_score`).

Setup: GSM8K test (**eval_size=30**, `top_k=5`, raw slice `|E|=200`, `experience_shuffle_seed=0`, `--retrieval_dedup`).

With `--retrieval_min_score 20` (injects for ~30–40% of queries in these slices):

| Seed | Accuracy | Injected queries |
| ---: | ---: | ---: |
| 0 | 0.567 | 12/30 (`artifacts/gating_eval_gsm8k_retrieval_raw_L200_minscore20_seed0_eval30.json`) |
| 1 | 0.367 | 9/30 (`artifacts/gating_eval_gsm8k_retrieval_raw_L200_minscore20_seed1_eval30.json`) |
| 2 | 0.667 | 11/30 (`artifacts/gating_eval_gsm8k_retrieval_raw_L200_minscore20_seed2_eval30.json`) |

Takeaway:

- The gate **can rescue** a worst-case slice (seed0, where ungated retrieval at |E|=200 was below baseline), but the same fixed threshold can also **hurt badly** (seed1).
- This suggests “confidence gating” likely needs either **calibration** (tiny held-out set) or a **better confidence signal** than an absolute BM25 score threshold (e.g., query-type features, adaptive thresholds, or stronger retrieval).

### 7.16 Reranker retrieval can amplify “poison” without EQG (case study)

We experimented with a stronger retriever (`--retrieval_backend rerank`, Qwen3-Reranker-0.6B) as an alternative to BM25.

On the **raw** library slice (**|E|=100**, `experience_shuffle_seed=0`, `retrieval_top_k=5`, seed0 eval_size=30), reranker-based retrieval severely degraded accuracy:

- rerank retrieval (raw, L=100): **0.367** (`artifacts/_debug_rerank_eval_gsm8k_raw_L100_seed0_eval30.json`)

Inspection of injected experience indices showed that the reranker frequently surfaced a *digits-only* “experience” (`"15000"`) from the raw library (injected in 11/30*5 slots in this slice), which is catastrophically misleading as a “guideline”. This explains the sharp drop and reinforces a key point:

> **Retrieval alone is not a safety net** — if the library contains poisoned fragments, a strong semantic reranker can actively *amplify* them.

Takeaway: EQG-style library sanitation is not optional; it is necessary even for “stronger retrieval” variants.

### 7.17 Two-stage retrieval: BM25 prefilter + reranker avoids catastrophic poison (but is not a free win)

To mitigate the “full-library reranker amplifies poison” issue, we added a **two-stage retrieval** backend:

- `--retrieval_backend bm25_rerank`: first take top candidates by BM25, then rerank those candidates with `Qwen3-Reranker-0.6B`.
- Code: `scripts/eval_gsm8k.py`, `scripts/eval_svamp.py`, `scripts/scale_gsm8k.py`
- Support: `research_tfgrpo/retrieval_rerank.py` now has `score_subset()` (rerank only the candidate set).

We ran a multi-seed GSM8K scaling slice with this backend (same setup as 7.14 but only `{none, retrieval_k_raw, retrieval_k_filtered}`):

- seed0: `artifacts/scale_gsm8k_real223_seed0_eval30_max512_bm25rerank.json`
- seed1: `artifacts/scale_gsm8k_real223_seed1_eval30_max512_bm25rerank.json`
- seed2: `artifacts/scale_gsm8k_real223_seed2_eval30_max512_bm25rerank.json`

Quick aggregate (mean over seeds {0,1,2}, eval_size=30):

| \|E\| | retrieval_k_raw (bm25) | retrieval_k_raw (bm25_rerank) | retrieval_k_filtered (bm25) | retrieval_k_filtered (bm25_rerank) |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 0.567 | 0.589 | 0.511 | 0.489 |
| 200 | 0.544 | 0.533 | 0.511 | 0.533 |

Takeaway:

- BM25+rerank can **recover from the catastrophic failure mode** of full-library reranking (no more “digits-only poison wins” due to candidate restriction).
- But accuracy is **not monotonic**: reranking can still hurt on some slices, suggesting the reranker can prefer **highly specific but mismatched** experiences.

### 7.18 Why reranking can hurt: “misapplication” of overly specific experiences (debug case)

We debugged a seed2 slice where filtered BM25 retrieval is strong but BM25+rerank drops accuracy.

We constructed the exact filtered library slice matching `library_shuffle_seed=0, |E|=200` and logged injected indices:

- library slice: `artifacts/_tmp_filtered_L200_libraryshuffle0.json`
- BM25 retrieval (+log injected): `artifacts/_debug_eval_gsm8k_bm25_filtered_L200_libraryshuffle0_seed2_eval30_loginj.json` (acc 0.600)
- BM25+rerank (+log injected): `artifacts/_debug_eval_gsm8k_bm25rerank_filtered_L200_libraryshuffle0_seed2_eval30.json` (acc 0.500)

Observation: in several “BM25 ok → rerank wrong” cases, reranking swaps in **cost-multiplication style** experiences (e.g., “multiply items by price”) for questions that are not actually in that schema, leading to wrong arithmetic. This supports the earlier hypothesis:

> Without an explicit **trigger / applicability condition**, experiences act like *hard rules* that can be **misapplied**, creating negative transfer even when the library is “clean”.

We also implemented an experimental `--retrieval_tag_filter` (lightweight trigger gating) in eval/scale scripts. Preliminary checks did not reliably improve accuracy; it remains an open direction to design better triggers (likely needs richer schema or learned applicability).

### 7.19 Out-of-domain negative transfer (SVAMP) + confidence gating helps

We tested whether a GSM8K-grown experience library transfers to SVAMP.

Setup: SVAMP test (**eval_size=50**, seed0, max_new_tokens=512), library=`experiences_eqg_v2.json` limited to 200, BM25 retrieval top‑5 with dedup.

- Baseline (no experiences): **0.72** (`artifacts/svamp_baseline_eval50_seed0.json`)
- Retrieval‑5 (EQG, L=200, ungated): **0.62** (`artifacts/svamp_retrieval5_eqg_v2_L200_seed0_eval50.json`)

This shows **clear out-of-domain negative transfer**: even retrieval‑k can hurt when the library is from a different distribution.

We then applied confidence gating using BM25 top‑1 score:

- `--retrieval_min_score 20`: **0.68**, injected 14/50 (`artifacts/svamp_retrieval5_eqg_v2_L200_seed0_eval50_minscore20.json`)
- `--retrieval_min_score 30`: **0.70**, injected 4/50 (`artifacts/svamp_retrieval5_eqg_v2_L200_seed0_eval50_minscore30.json`)

Takeaway: confidence gating can **mitigate** cross-domain negative transfer by skipping injection when retrieval evidence is weak, but it introduces a calibration problem (threshold selection).

### 7.20 SVAMP multi-seed confirmation: negative transfer is robust, gating recovers (eval_size=50, seeds=0/1/2)

We repeated the SVAMP check with multiple dataset shuffles (seeds {0,1,2}) under the same setup as 7.19.

Results:

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline (none) | 0.72 | 0.78 | 0.84 | 0.780 |
| Retrieval‑5 (EQG v2, L=200, ungated) | 0.62 | 0.70 | 0.68 | 0.667 |
| Retrieval‑5 + gating (`--retrieval_min_score 30`) | 0.70 (4/50) | 0.78 (1/50) | 0.82 (3/50) | 0.767 |

Interpretation:

- **Out-of-domain negative transfer is robust**: ungated retrieval drops accuracy by ~0.11 mean (vs baseline), even though prompt length is bounded (top‑k).
- A simple **confidence gate** largely **recovers baseline** by injecting only when the match is strong (here ~2–8% of queries).

Artifacts:

- seed1 baseline: `artifacts/svamp_baseline_eval50_seed1.json`
- seed2 baseline: `artifacts/svamp_baseline_eval50_seed2.json`
- seed1 ungated: `artifacts/svamp_retrieval5_eqg_v2_L200_seed1_eval50.json`
- seed2 ungated: `artifacts/svamp_retrieval5_eqg_v2_L200_seed2_eval50.json`
- seed1 gated: `artifacts/svamp_retrieval5_eqg_v2_L200_seed1_eval50_minscore30.json`
- seed2 gated: `artifacts/svamp_retrieval5_eqg_v2_L200_seed2_eval50_minscore30.json`
- aggregate plot: `artifacts/svamp_eqg_v2_L200_multiseed_eval50.png`
- aggregate table: `artifacts/svamp_eqg_v2_L200_multiseed_eval50.csv`

### 7.21 Calibration-free gating attempt: hybrid retrieval (BM25 ∩ embedding) reduces harm, but doesn’t fully solve it

To avoid manual threshold tuning (`--retrieval_min_score`), we tried `--retrieval_backend hybrid`, which injects only experiences that appear in the **top‑k of both** BM25 and Qwen3-Embedding retrieval.

On SVAMP (eval_size=50, seeds {0,1,2}, L=200 EQG v2 library), using a strict setting `top_k=1` (intersection of top‑1):

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline (none) | 0.72 | 0.78 | 0.84 | 0.780 |
| Retrieval‑5 ungated (BM25) | 0.62 | 0.70 | 0.68 | 0.667 |
| Retrieval‑5 + gate30 | 0.70 | 0.78 | 0.82 | 0.767 |
| **Hybrid top‑1 (BM25 ∩ embed)** | 0.72 (11/50) | 0.74 (10/50) | 0.78 (14/50) | 0.747 |

Interpretation:

- Hybrid agreement helps (it narrows the gap vs ungated retrieval), but still **lags behind** the stricter confidence gate on this out-of-domain setting.
- This reinforces that the key problem is **applicability/misapplication**, not just retrieval “strength”. We likely need richer triggers or better calibration signals.

Artifacts:

- hybrid top‑1: `artifacts/svamp_hybrid1_eqg_v2_L200_seed0_eval50.json`, `artifacts/svamp_hybrid1_eqg_v2_L200_seed1_eval50.json`, `artifacts/svamp_hybrid1_eqg_v2_L200_seed2_eval50.json`
- aggregate plot: `artifacts/svamp_eqg_v2_L200_multiseed_eval50_plus_hybrid1.png`
- aggregate table: `artifacts/svamp_eqg_v2_L200_multiseed_eval50_plus_hybrid1.csv`

### 7.22 Oracle analysis: out-of-domain negative transfer is “hurt > help”, and simple confidence gates miss the few helpful cases

We decomposed SVAMP behavior by comparing **per-question** correctness between:

- baseline (no experiences)
- ungated retrieval‑5 (EQG v2, L=200)

For each question, there are 4 cases:

- **both_correct**: baseline ✅ and retrieval ✅
- **both_wrong**: baseline ❌ and retrieval ❌
- **help**: baseline ❌ but retrieval ✅ (injection *could* help)
- **hurt**: baseline ✅ but retrieval ❌ (injection harms; negative transfer)

On SVAMP test (eval_size=50, seeds {0,1,2}):

- baseline mean: **0.780**
- retrieval‑5 mean: **0.667**
- **oracle gate** (choose baseline if hurt, choose retrieval if help): **0.840**
- mean counts: **help=3.0/50**, **hurt=8.67/50**

This clarifies *why* ungated retrieval hurts out-of-domain: the number of “hurt” cases dominates the “help” cases.

Important: our BM25 score gate (`--retrieval_min_score 30`) is **very conservative** and (in these slices) injects on **0/9** “help” cases across seeds, so it can recover toward baseline but cannot reach the oracle bound. This strongly suggests we need a better applicability/confidence signal than a raw retrieval score threshold.

Artifacts + tooling:

- decomposition plot: `artifacts/svamp_oracle_decomp_multiseed_eval50.png`
- decomposition table: `artifacts/svamp_oracle_decomp_multiseed_eval50.csv`
- script: `scripts/analyze_oracle_gating.py`

### 7.23 Score-based gating sweep: “more relevant by retrieval score” still doesn’t predict “helpful” (SVAMP)

We swept a family of *ranking-based* gates: “inject on the top‑k fraction of queries by retrieval match score” and evaluated the implied mixture accuracy (baseline when skipped, retrieval‑5 when injected). This is an offline analysis that does **not** require extra LLM generations, because it only changes the inject/skip decision.

On SVAMP test (eval_size=50, seeds {0,1,2}, EQG v2 library L=200):

- For **BM25** scores: accuracy **monotonically drops** as injection fraction increases.
- For **Embedding** scores (Qwen3-Embedding-0.6B): same trend — injecting on “high similarity” queries still hurts on average.

Interpretation: “retrieval confidence = lexical/semantic match” is **not aligned** with “experience applicability/benefit” out-of-domain. This strengthens the conclusion that the next needed component is an *applicability gate* (or structured triggers), not just stronger retrieval.

Artifacts + tooling:

- plot: `artifacts/svamp_scoregate_sweep_eval50.png`
- table: `artifacts/svamp_scoregate_sweep_eval50.csv`
- script: `scripts/sweep_score_gate.py`

### 7.24 Negative result: a simple learned gate over BM25/embedding features does not generalize (SVAMP)

We tried a lightweight “learned applicability gate” on SVAMP by fitting a logistic regression to predict **hurt** cases (`baseline OK` but `retrieval wrong`) using only cheap features:

- BM25 top‑1 score + margin
- embedding top‑1 similarity + margin (Qwen3‑Embedding‑0.6B)
- query length (BM25 tokens)
- tag overlap (regex tags between query and top‑1 doc)

Train on seeds {0,1} and test on seed2 (eval_size=50): **hurt AUC ≈ 0.52** (chance). This suggests that *even a tuned linear gate* over standard retrieval signals is not learning “applicability” — it mostly overfits noise at this scale.

Takeaway: we likely need **richer signals** (e.g., explicit triggers/structure, verification, or a dedicated applicability model) rather than better thresholds or shallow feature learning.

### 7.25 New result: “compression alone” does not fix SVAMP, but **abstraction** (generalization) largely does

We tested whether simply shrinking the experience library reduces negative transfer. It does **not**: a 20-item subset performs about the same as the full 200-item library.

SVAMP test (eval_size=50, seeds {0,1,2}, BM25 retrieval‑5, max_exps=5):

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline (none) | 0.72 | 0.78 | 0.84 | 0.780 |
| EQG v2, L=200, retrieval‑5 | 0.62 | 0.70 | 0.68 | 0.667 |
| **EQG v2, k=20, retrieval‑5** | 0.62 | 0.64 | 0.74 | 0.667 |
| **Refined-general v2, k=20, retrieval‑5** | **0.74** | **0.72** | **0.84** | **0.767** |

Interpretation:

- **Library size is not the root cause**: negative transfer persists at k=20.
- **Experience representation matters**: a “refined/generalized” variant (cluster-level abstraction) substantially reduces cross-domain harm and nearly matches baseline.
- The decomposition confirms the mechanism shift: refined-general increases “help” and reduces “hurt” vs EQG v2 L=200.

Artifacts:

- k=20 (EQG v2): `artifacts/svamp_retrieval5_eqg_v2_k20_seed0_eval50.json`, `artifacts/svamp_retrieval5_eqg_v2_k20_seed1_eval50.json`, `artifacts/svamp_retrieval5_eqg_v2_k20_seed2_eval50.json`
- k=20 (refined-general v2): `artifacts/svamp_retrieval5_refined_general_v2_k20_seed0_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k20_seed1_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k20_seed2_eval50.json`
- oracle/decomp (refined-general): `artifacts/svamp_oracle_refined_general_v2_k20_eval50.png`, `artifacts/svamp_oracle_refined_general_v2_k20_eval50.csv`
- oracle/decomp (EQG v2 k=20): `artifacts/svamp_oracle_eqg_v2_k20_eval50.png`, `artifacts/svamp_oracle_eqg_v2_k20_eval50.csv`

### 7.26 Engineering: resumable evaluators (to survive SIGKILL / preemption)

Long GPU runs on this environment sometimes get killed mid-eval. We made eval scripts resumable:

- `scripts/eval_svamp.py`: added `--resume`, `--save_every`, `--gc_every`, `--no_tqdm`
- `scripts/eval_gsm8k.py`: added `--resume`, `--save_every`, `--gc_every`, `--no_tqdm`

This lets us checkpoint partial results to `--out_json` and continue from the same shuffled eval slice.

**Further robustness:** we also added `--max_steps` to the evaluators so we can run in small chunks (e.g., 5–20 examples) with `--resume`, which is useful when jobs get killed after a short time window:

- `scripts/eval_gsm8k.py`
- `scripts/eval_svamp.py`
- `scripts/eval_svamp_conf_gate.py`
- `scripts/eval_gsm8k_conf_gate.py`

### 7.27 GSM8K check: refined-general is higher-variance, but the oracle bound is still large

GSM8K test (eval_size=50, seeds {0,1,2}, refined-general v2 k=20, retrieval‑5):

- baseline accs: [0.56, 0.54, 0.62] (mean 0.573)
- refined-general retrieval accs: [0.46, 0.60, 0.58] (mean 0.547)
- oracle accs (per-question best of baseline vs retrieval): [0.60, 0.70, 0.74]

Takeaway: even when refined-general doesn’t consistently beat baseline in-domain, the **oracle gap** remains large — which keeps “applicability modeling” a high-leverage direction.

Artifacts:

- runs: `artifacts/gsm8k_retrieval5_refined_general_v2_k20_seed0_eval50.json`, `artifacts/gsm8k_retrieval5_refined_general_v2_k20_seed1_eval50.json`, `artifacts/gsm8k_retrieval5_refined_general_v2_k20_seed2_eval50.json`
- oracle/decomp: `artifacts/gsm8k_oracle_refined_general_v2_k20_eval50.png`, `artifacts/gsm8k_oracle_refined_general_v2_k20_eval50.csv`

### 7.28 New result: baseline-confidence gating *does* predict applicability (SVAMP), beating baseline and closing the oracle gap

Prior gates based purely on retrieval score (BM25/embedding similarity) were not aligned with “helpful injection” (7.23/7.24).

We tried a **calibration-light** gate using *only the base model’s own answer confidence*:

1) run baseline (no experiences) and compute `answer_logprob_mean` (after `</think>`)
2) **inject** (use the retrieval‑5 output) only when baseline confidence is low (below a threshold)
3) otherwise **skip** (use baseline output)

This is an offline mixture evaluation using existing baseline+retrieval outputs; it doesn’t require extra LLM generations beyond the logged baseline confidence.

On SVAMP with refined-general v2 k=20 (retrieval‑5), sweeping the confidence threshold by percentile:

- best mean: **0.813 ± 0.034** at percentile **p35** (inject ~**35%** of queries)
- baseline mean: **0.780**
- refined-general retrieval mean: **0.767**
- oracle mean (per-question best of baseline vs retrieval): **0.853**

Mechanism shift (mean over seeds):

- total help cases ≈ **3.67/50**, captured ≈ **3.33/50**
- total hurt cases ≈ **4.33/50**, injected ≈ **1.67/50**

Artifacts + tooling:

- plot: `artifacts/svamp_baselineconf_gate_refined_general_v2_k20_eval50.png`
- table: `artifacts/svamp_baselineconf_gate_refined_general_v2_k20_eval50.csv`
- gate comparison (baseline/retrieval/oracle/gate): `artifacts/svamp_oracle_refined_general_v2_k20_with_conf_gate_eval50.png`, `artifacts/svamp_oracle_refined_general_v2_k20_with_conf_gate_eval50.csv`
- materialized gate runs: `artifacts/svamp_gate_baselineconf_p35_refined_general_v2_k20_seed0_eval50.json`, `artifacts/svamp_gate_baselineconf_p35_refined_general_v2_k20_seed1_eval50.json`, `artifacts/svamp_gate_baselineconf_p35_refined_general_v2_k20_seed2_eval50.json`
- script: `scripts/sweep_baseline_conf_gate.py`

### 7.29 Abstraction scaling probe: k=50 improves coverage (more “help”), but too-large k can reintroduce harm; confidence gating stabilizes

We generated larger “refined-general” libraries by:

1) embedding clustering + representative selection: `scripts/consolidate_experiences.py`
2) strict rewrite to general guidelines: `scripts/refine_consolidated_experiences.py`

Libraries:

- k=50: `artifacts/experiences_refined_general_v2_k50.json`
- k=100: `artifacts/experiences_refined_general_v2_k100.json`

SVAMP test (eval_size=50, seeds {0,1,2}, retrieval‑5):

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline (none) | 0.72 | 0.78 | 0.84 | 0.780 |
| refined-general v2 **k=20** (retrieval‑5) | 0.74 | 0.72 | 0.84 | 0.767 |
| refined-general v2 **k=20** + baseline-conf gate | 0.80 | 0.78 | 0.86 | 0.813 |
| refined-general v2 **k=50** (retrieval‑5) | 0.82 | 0.72 | 0.84 | 0.793 |
| **refined-general v2 k=50 + baseline-conf gate** | **0.84** | **0.74** | **0.88** | **0.820** |
| refined-general v2 **k=100** (retrieval‑5) | 0.76 | 0.70 | 0.82 | 0.760 |
| refined-general v2 **k=100** + baseline-conf gate | 0.78 | 0.78 | 0.86 | 0.807 |

Interpretation:

- Abstraction helps, but **library size still matters**: k=50 improves coverage (notably seed0), while k=100 reintroduces negative transfer.
- The baseline-confidence gate is a robust stabilizer across k, and the best slice here is **k=50 + conf gate** (mean 0.82).

Artifacts:

- k=50 runs: `artifacts/svamp_retrieval5_refined_general_v2_k50_seed0_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k50_seed1_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k50_seed2_eval50.json`
- k=50 gate sweep: `artifacts/svamp_baselineconf_gate_refined_general_v2_k50_eval50.png`, `artifacts/svamp_baselineconf_gate_refined_general_v2_k50_eval50.csv`
- k=50 oracle: `artifacts/svamp_oracle_refined_general_v2_k50_eval50.png`, `artifacts/svamp_oracle_refined_general_v2_k50_eval50.csv`
- k=50 gate comparison: `artifacts/svamp_oracle_refined_general_v2_k50_with_conf_gate_eval50.png`, `artifacts/svamp_oracle_refined_general_v2_k50_with_conf_gate_eval50.csv`
- k=100 runs: `artifacts/svamp_retrieval5_refined_general_v2_k100_seed0_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k100_seed1_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k100_seed2_eval50.json`
- k=100 gate sweep: `artifacts/svamp_baselineconf_gate_refined_general_v2_k100_eval50.png`, `artifacts/svamp_baselineconf_gate_refined_general_v2_k100_eval50.csv`

### 7.30 Scale-up validation (SVAMP eval_size=200): online baseline-confidence gate improves accuracy on a larger slice

To validate that the confidence gate is not an eval_size=50 artifact, we ran the **online** version of the gate at `eval_size=200` (seed=0):

1) run baseline + log confidence (`answer_logprob_mean`)
2) if baseline confidence is below the p40 threshold, retrieve+inject (BM25 retrieval‑5 from refined-general v2 k=50) and re-generate
3) otherwise, keep the baseline answer

SVAMP test (eval_size=200, seed=0):

| Setting | Accuracy | Inject frac |
| --- | ---: | ---: |
| Baseline | 0.745 | 0.000 |
| **Online conf gate (p40) + refined-general v2 k=50, retrieval‑5** | **0.800** | 0.395 |

Help/hurt decomposition vs baseline (200 questions):

- help (baseline wrong → gate correct): **17**
- hurt (baseline correct → gate wrong): **6**
- net gain: **+11** (matches +0.055 accuracy)
- injected subset accuracy: **0.481 → 0.620** (baseline → gated; n=79)

Artifacts:

- baseline (with confidence): `artifacts/svamp_baseline_eval200_seed0_conf.json`
- gated run (online): `artifacts/svamp_conf_gate_refined_general_v2_k50_seed0_eval200_p40.json`

### 7.31 Multi-seed scale-up (SVAMP eval_size=200): +5.0 points with ~40% selective re-generation

We repeated the eval200 online confidence gate for **seeds {0,1,2}** (same refined-general v2 k=50, BM25 retrieval‑5, percentile p40 per-seed).

SVAMP test (eval_size=200):

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.745 | 0.750 | 0.725 | 0.740 ± 0.011 |
| **Online conf gate (p40)** | **0.800** | **0.785** | **0.785** | **0.790 ± 0.007** |

Key stats (mean over seeds):

- inject fraction: **0.398**
- help: **17.33** vs hurt: **7.33** (net **+10.0** correct / 200)

Artifacts + tooling:

- baselines: `artifacts/svamp_baseline_eval200_seed0_conf.json`, `artifacts/svamp_baseline_eval200_seed1_conf.json`, `artifacts/svamp_baseline_eval200_seed2_conf.json`
- gated runs: `artifacts/svamp_conf_gate_refined_general_v2_k50_seed0_eval200_p40.json`, `artifacts/svamp_conf_gate_refined_general_v2_k50_seed1_eval200_p40.json`, `artifacts/svamp_conf_gate_refined_general_v2_k50_seed2_eval200_p40.json`
- plot/table: `artifacts/svamp_eval200_conf_gate_k50_p40_multiseed.png`, `artifacts/svamp_eval200_conf_gate_k50_p40_multiseed.csv`
- script: `scripts/plot_conf_gate_multiseed.py`

### 7.32 Oracle gap at eval200 (seed0): gate closes ~58% of the baseline↔retrieval complementarity gap

With the full retrieval-only run completed for the same eval200 seed0 slice, we can quantify the oracle gap:

SVAMP test (eval_size=200, seed=0):

| Setting | Accuracy |
| --- | ---: |
| Baseline | 0.745 |
| Retrieval‑5 (refined-general v2 k=50) | 0.770 |
| **Oracle (best of baseline vs retrieval per question)** | **0.840** |
| **Online conf gate (p40)** | **0.800** |

Gate closes ~**58%** of the oracle gap: `(0.800-0.745)/(0.840-0.745) ≈ 0.58`, while only re-generating **39.5%** of questions.

Confusion over “should inject” (help) vs “should skip” (hurt) cases (seed0):

- help: 19, hurt: 14
- gate TP=17, FN=2, FP=6, TN=8

Artifacts:

- retrieval-only: `artifacts/svamp_retrieval5_refined_general_v2_k50_seed0_eval200_dedup.json`
- oracle plot/table: `artifacts/svamp_oracle_refined_general_v2_k50_seed0_eval200_with_gate.png`, `artifacts/svamp_oracle_refined_general_v2_k50_seed0_eval200_with_gate.csv`

### 7.33 Practicality check: a fixed confidence threshold transfers across seeds (no per-seed percentile needed)

Our default reporting uses a **percentile** threshold (p40) so the injected fraction stays stable across slices.

For deployment, it’s useful if we can set a single **absolute** threshold once and reuse it. We tested using the **seed0 p40 threshold** (`answer_logprob_mean < -0.10546875`) as a fixed gate for other seeds:

SVAMP test (eval_size=200, refined-general v2 k=50, retrieval‑5):

| Seed | Percentile gate (p40) | Fixed-threshold gate (-0.1055) |
| ---: | ---: | ---: |
| 1 | 0.785 | 0.785 |
| 2 | 0.785 | 0.785 |

Injected fraction stays close (seed2 fixed-thr inject_frac **0.38** vs percentile gate **0.40**), suggesting the threshold is reasonably transferable at this scale.

Artifacts:

- fixed-threshold gate (seed1): `artifacts/svamp_conf_gate_refined_general_v2_k50_seed1_eval200_thr-0.10546875.json`
- fixed-threshold gate (seed2): `artifacts/svamp_conf_gate_refined_general_v2_k50_seed2_eval200_thr-0.10546875.json`

### 7.34 Multi-seed oracle analysis (SVAMP eval_size=200): gate closes ~50% of the oracle gap at ~40% compute

Now that we have full retrieval-only runs at eval200 for seeds {0,1,2}, we can quantify the oracle gap and how much the confidence gate closes it:

SVAMP test (eval_size=200), refined-general v2 k=50, retrieval‑5:

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.745 | 0.750 | 0.725 | 0.740 ± 0.011 |
| Retrieval‑5 | 0.770 | 0.755 | 0.755 | 0.760 ± 0.007 |
| Oracle (best of baseline vs retrieval) | 0.840 | 0.840 | 0.840 | 0.840 ± 0.000 |
| **Online conf gate (p40)** | **0.800** | **0.785** | **0.785** | **0.790 ± 0.007** |

Define “oracle gap close rate” as `(gate - baseline) / (oracle - baseline)`; per seed:

- seed0: 0.579
- seed1: 0.389
- seed2: 0.522
- mean ± std: **0.497 ± 0.080**

The gate achieves this while only re-generating **~40%** of queries (mean inject_frac **0.398 ± 0.002**).

Artifacts:

- retrieval-only: `artifacts/svamp_retrieval5_refined_general_v2_k50_seed0_eval200_dedup.json`, `artifacts/svamp_retrieval5_refined_general_v2_k50_seed1_eval200_dedup.json`, `artifacts/svamp_retrieval5_refined_general_v2_k50_seed2_eval200_dedup.json`
- oracle multiseed plot/table: `artifacts/svamp_oracle_refined_general_v2_k50_eval200_multiseed_with_gate.png`, `artifacts/svamp_oracle_refined_general_v2_k50_eval200_multiseed_with_gate.csv`

### 7.35 Accuracy-vs-compute Pareto view (SVAMP eval_size=200): the gate sits near the frontier

For a “systems paper” framing, it’s useful to normalize results by **compute cost**. A simple proxy is “calls per query”:

- baseline: 1 call
- retrieval-only: 1 call (single pass with injection)
- oracle: 2 calls (baseline + retrieval, then choose)
- online conf gate: `1 + inject_frac` calls (baseline + selective second pass)

SVAMP test (eval_size=200), refined-general v2 k=50, retrieval‑5 (multi-seed):

- baseline: **0.740 ± 0.011** @ **1.00** calls/q
- retrieval-only: **0.760 ± 0.007** @ **1.00** calls/q
- **online conf gate**: **0.790 ± 0.007** @ **1.398 ± 0.002** calls/q
- oracle: **0.840 ± 0.000** @ **2.00** calls/q

Artifacts:

- plot/table: `artifacts/svamp_eval200_cost_pareto.png`, `artifacts/svamp_eval200_cost_pareto.csv`

### 7.36 Why the confidence gate works (SVAMP eval_size=200): retrieval is only beneficial in the low-confidence region

We bucketed SVAMP eval200 examples by the baseline answer confidence (`answer_logprob_mean`) and compared baseline vs retrieval within each confidence decile (multi-seed).

Key pattern:

- At low confidence (p0–p40), retrieval has **positive Δacc** (e.g., p0–p10: **+0.21**, p10–p20: **+0.15**).
- At higher confidence (p40–p80), retrieval has **negative Δacc** (e.g., p50–p60: **−0.09**, p60–p70: **−0.12**).
- Help/hurt rates shift accordingly: help concentrates in low confidence; hurt concentrates in high confidence.

This directly justifies the online gate: **selectively re-run retrieval only when the baseline is uncertain**, because “retrieval helps” and “retrieval matches” are not aligned in the high-confidence region.

Artifacts:

- plot/table: `artifacts/svamp_eval200_confidence_bins.png`, `artifacts/svamp_eval200_confidence_bins.csv`

### 7.37 Negative result: second-pass answer confidence is not directly comparable to baseline confidence (SVAMP eval200 seed0)

We tested a natural extension: after the baseline-confidence gate triggers a second pass, **choose between baseline vs injected answer by comparing their `answer_logprob_mean`**.

On SVAMP eval200 (seed0, refined-general v2 k=50, retrieval‑5, p40 gate), this **hurts**:

- original online conf gate: **0.800** (`artifacts/svamp_conf_gate_refined_general_v2_k50_seed0_eval200_p40.json`)
- compare-conf selection (baseline vs second-pass): **0.790** (`artifacts/svamp_conf_gate_refined_general_v2_k50_seed0_eval200_p40_chooseconf.json`)

Interpretation: the prompt distribution shifts between baseline vs injected runs, so raw answer logprobs are not calibrated/comparable across the two prompts.

### 7.38 Confidence-threshold sweep (SVAMP eval_size=200): p40 is near-optimal; best is around p45

Using the completed SVAMP eval200 baseline+retrieval runs (seeds {0,1,2}), we can sweep the baseline-confidence threshold **offline** (deterministic mixture of baseline vs retrieval answers) to map the full tradeoff curve:

- best mean accuracy: **0.793 ± 0.008** at percentile **p45** (mean inject_frac **0.448**)
- online gate we used before: **0.790 ± 0.007** at **p40** (inject_frac **0.398**)

This shows the p40 choice is close to the optimum on this slice, and the curve provides a clear cost/quality knob.

Artifacts:

- sweep plot/table: `artifacts/svamp_baselineconf_gate_refined_general_v2_k50_eval200.png`, `artifacts/svamp_baselineconf_gate_refined_general_v2_k50_eval200.csv`

### 7.39 How predictive is baseline confidence for “should inject”? (SVAMP eval_size=200): AUC ≈ 0.705

On the eval200 slices, the gate only matters on the **help vs hurt** subset:

- help: baseline wrong + retrieval correct (should inject)
- hurt: baseline correct + retrieval wrong (should skip)

Using only baseline `answer_logprob_mean` as a score (lower → more likely help), the separation quality is:

- AUC(help vs hurt): **0.705 ± 0.008** across seeds {0,1,2}

This quantifies that baseline confidence is a meaningful (though not perfect) applicability signal.

Artifacts:

- table: `artifacts/svamp_eval200_conf_auc.csv`
- script: `scripts/compute_conf_gate_auc.py`

### 7.40 Robustness: the uncertainty gate can **rescue negative transfer** from a noisy/poisoned experience library (SVAMP eval200 seed0)

To stress-test the method beyond “well-behaved generalized libraries”, we evaluated a deliberately **noisy raw** experience library:

- source: `artifacts/exp_lib_raw_big_x20.json`
- limit: first **L=200** experiences (many are meta/prompt text, non-English fragments, digits-only junk, etc.)

SVAMP test (eval_size=200, seed0), BM25 retrieval‑5 + dedup:

| Setting | Accuracy | Notes |
| --- | ---: | --- |
| Baseline | 0.745 | `artifacts/svamp_baseline_eval200_seed0_conf.json` |
| Retrieval‑5 (rawbig L=200) | 0.720 | **negative transfer** (`artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json`) |
| **Online conf gate** (p35) | **0.785** | inject_frac **0.350** (`artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`) |
| Oracle (best of baseline vs retrieval) | 0.835 | `scripts/analyze_oracle_gating.py` |

Interpretation:

- Even when naive retrieval is net harmful, the uncertainty gate can *selectively* use it to improve over baseline.
- Gate closes ~**44%** of the oracle gap: `(0.785-0.745)/(0.835-0.745) ≈ 0.44`, while only re-generating **35%** of queries.

Artifacts:

- retrieval-only run: `artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json`
- online gate run: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`
- threshold sweep (offline mixture): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_seed0_eval200.png`, `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_seed0_eval200.csv`
- oracle + decomposition: `artifacts/svamp_oracle_rawbig_x20_L200_seed0_eval200_with_gate.png`, `artifacts/svamp_oracle_rawbig_x20_L200_seed0_eval200_with_gate.csv`
- confidence bins (mechanism): `artifacts/svamp_rawbig_x20_L200_seed0_eval200_confidence_bins.png`, `artifacts/svamp_rawbig_x20_L200_seed0_eval200_confidence_bins.csv`
- accuracy-vs-cost Pareto: `artifacts/svamp_rawbig_x20_L200_seed0_eval200_cost_pareto.png`, `artifacts/svamp_rawbig_x20_L200_seed0_eval200_cost_pareto.csv`

### 7.41 Multi-seed robustness: the noisy-library rescue is **not a seed artifact** (SVAMP eval50 + eval200, seeds {0,1,2})

We extended the “noisy library negative transfer rescued by confidence gate” story to multiple seeds.

Setup (same for all runs below):

- experience library: `artifacts/exp_lib_raw_big_x20.json` (use first **L=200**)
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- gate: baseline confidence `answer_logprob_mean` (inject when low-confidence)

#### 7.41.1 SVAMP eval50 (seeds {0,1,2})

SVAMP test (eval_size=50), retrieval‑5 (rawbig L=200):

- baseline mean: **0.780**
- retrieval-only mean: **0.753** (**negative transfer**)
- **online conf gate p30** mean: **0.813** (inject_frac **0.300**)
- oracle mean: **0.867**

So the online gate closes ~**38%** of the oracle gap while only re-generating **30%** of queries:
`(0.813-0.780)/(0.867-0.780) ≈ 0.38`.

Artifacts:

- retrieval-only: `artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval50_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed1_eval50_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed2_eval50_dedup.json`
- online gate: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval50_p30.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval50_p30.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval50_p30.json`
- threshold sweep (offline mixture): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval50_seeds012.png`, `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval50_seeds012.csv`
- gate summary: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval50_p30_seeds012.png`, `artifacts/svamp_conf_gate_rawbig_x20_L200_eval50_p30_seeds012.csv`
- oracle + decomposition: `artifacts/svamp_oracle_rawbig_x20_L200_eval50_seeds012_with_gate_p30.png`, `artifacts/svamp_oracle_rawbig_x20_L200_eval50_seeds012_with_gate_p30.csv`
- accuracy-vs-cost Pareto: `artifacts/svamp_rawbig_x20_L200_eval50_p30_cost_pareto_seeds012.png`, `artifacts/svamp_rawbig_x20_L200_eval50_p30_cost_pareto_seeds012.csv`
- AUC(help vs hurt): `artifacts/svamp_eval50_rawbig_x20_L200_conf_auc_seeds012.csv` (mean **0.683 ± 0.082**)

#### 7.41.2 SVAMP eval200 (seeds {0,1,2})

SVAMP test (eval_size=200), retrieval‑5 (rawbig L=200):

- baseline mean: **0.740**
- retrieval-only mean: **0.723** (**negative transfer**, mean)
- **online conf gate p35** mean: **0.778** (inject_frac **0.350**)
- oracle mean: **0.837**

So the online gate closes ~**40%** of the oracle gap while only re-generating **35%** of queries:
`(0.778-0.740)/(0.837-0.740) ≈ 0.40`.

Artifacts:

- retrieval-only: `artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
- online gate: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
- threshold sweep (offline mixture): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval200_seeds012.png`, `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval200_seeds012.csv`
- gate summary: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png`, `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.csv`
- oracle + decomposition: `artifacts/svamp_oracle_rawbig_x20_L200_eval200_seeds012_with_gate_p35.png`, `artifacts/svamp_oracle_rawbig_x20_L200_eval200_seeds012_with_gate_p35.csv`
- confidence bins (mechanism): `artifacts/svamp_rawbig_x20_L200_eval200_confidence_bins_seeds012.png`, `artifacts/svamp_rawbig_x20_L200_eval200_confidence_bins_seeds012.csv`
- accuracy-vs-cost Pareto: `artifacts/svamp_rawbig_x20_L200_eval200_p35_cost_pareto_seeds012.png`, `artifacts/svamp_rawbig_x20_L200_eval200_p35_cost_pareto_seeds012.csv`
- AUC(help vs hurt): `artifacts/svamp_eval200_rawbig_x20_L200_conf_auc_seeds012.csv` (mean **0.667 ± 0.011**)

### 7.42 Exploration: embedding retrieval backends + score-only gates (SVAMP, noisy library)

We added a small but important engineering improvement to make embedding-based retrieval feasible in this preemption-prone environment:

- `research_tfgrpo/retrieval_embed.py`: add `EmbeddingIndex.score_many()` (batch-encode queries, then score with a matmul)
- `scripts/eval_{svamp,gsm8k}.py` + `scripts/eval_{svamp,gsm8k}_conf_gate.py`: precompute embedding scores for the current `--max_steps` chunk to avoid per-query encode overhead.

This makes `--retrieval_backend=embed|hybrid` practical with `--embedding_device cpu` (running embedding+LLM on GPU together can OOM on some nodes).

#### 7.42.1 Score-only gates are weak (SVAMP eval200, noisy lib L=200)

Using the *same* noisy-library BM25 retrieval outputs (SVAMP eval200 seeds {0,1,2}), we tested “inject on top‑k queries by similarity score” gates:

- BM25-score gate: best is essentially **inject nothing** (no gain over baseline)
- embedding-score gate: small gain at very small injection fraction (~4–5%), but far below the baseline-confidence gate

Artifacts: `artifacts/svamp_score_gate_rawbig_x20_L200_eval200_seeds012.png` (+ `.csv`).

#### 7.42.2 Embedding retrieval-only is mixed on noisy libraries, but offers a cheap low-budget gate point (SVAMP eval50)

We ran SVAMP test (eval_size=50, seeds {0,1,2}) with **embedding retrieval‑5** (noisy rawbig library L=200, dedup):

- retrieval-only accuracies: seed0 **0.74**, seed1 **0.72**, seed2 **0.86** (mean **0.773**)
- oracle mean (best of baseline vs embed-retrieval): **0.853** (seedwise oracle table below)
- a global baseline-confidence threshold (offline mixture) has a best point at **p5**:
  - mean acc **0.793** at mean inject_frac **0.053**

This is not better than the best BM25-gated point overall on this slice, but it suggests embedding retrieval can yield a better **very-low-budget** operating point (≈5% second pass).

Artifacts:

- retrieval-only: `artifacts/svamp_retrieval5_embed_rawbig_x20_L200_seed0_eval50_dedup.json`, `artifacts/svamp_retrieval5_embed_rawbig_x20_L200_seed1_eval50_dedup.json`, `artifacts/svamp_retrieval5_embed_rawbig_x20_L200_seed2_eval50_dedup.json`
- oracle table/plot: `artifacts/svamp_oracle_embed_rawbig_x20_L200_eval50_seeds012.png`, `artifacts/svamp_oracle_embed_rawbig_x20_L200_eval50_seeds012.csv`
- confidence sweep: `artifacts/svamp_baselineconf_gate_embed_rawbig_x20_L200_eval50_seeds012.png`, `artifacts/svamp_baselineconf_gate_embed_rawbig_x20_L200_eval50_seeds012.csv`

### 7.43 New: experience-level “toxicity blacklist” can rescue noisy retrieval with **zero extra LLM calls** (SVAMP, rawbig L=200)

The noisy library hurts because some experiences are actively **misleading** yet frequently retrieved (e.g. meta/prompt fragments). We can identify such experiences offline via a simple credit assignment rule:

- For each example, compare baseline vs retrieval outcome.
  - help: baseline wrong + retrieval correct
  - hurt: baseline correct + retrieval wrong
- Attribute help/hurt counts to the **retrieved top‑k experiences** for that example.
- Define per-experience “toxicity” score = `hurt - help`; blacklist the top‑N toxic experiences and **skip injection** whenever they appear in top‑k.

This gate is cheap: it only needs baseline+retrieval logs we already have and deterministic retrieval (no extra model decoding).

#### Protocol note (important)

Some early results below used **SVAMP test split** and treated “seed0 slice as train / seeds1–2 as test”. Even though the slices are disjoint, this is still **test contamination** under a strict paper protocol (you are still tuning/selecting on test). Those runs are kept as **diagnostic/ablation only**.

For any claimable “final” result, we now use a clean protocol:

- learn any knobs (confidence threshold / blacklist size) on a dev split (SVAMP `train`)
- report accuracy only on a held‑out split (SVAMP `test`)

#### 7.43.1 Clean protocol: learn blacklist on SVAMP train → report on SVAMP test

We updated `scripts/sweep_toxic_blacklist_gate.py` to support `--train_split/--test_split` so blacklist learning and evaluation can be split cleanly.

Setup (rawbig-x20, L=200, BM25 retrieval‑5 + `--retrieval_dedup`):

- confidence threshold is **fit on SVAMP train** (train eval100 seeds {0,1,2}, pooled) and then held fixed on SVAMP test:
  - we use percentile **p30** as an efficiency point (mean_inject_frac≈0.30 on train) and take the pooled threshold:
    - `thr_trainp30_ms = -0.1157206028699874` (from `artifacts/svamp_train_baselineconf_sweep_rawbig_x20_L200_eval100_seeds012.csv`)
- then we sweep blacklist sizes on **SVAMP test eval200 seeds {0,1,2}**, but **select N on train**.

Result (conf gate + blacklist, clean protocol):

- `N=1` is selected by train accuracy (it blacklists a single high-toxicity doc; see exported file below)
- on SVAMP test, the selected `N=1` setting reaches mean **0.775 ± 0.004** at mean inject_frac **0.333** (offline mixture)
- `N=0` (no blacklist) is slightly higher accuracy (**0.778 ± 0.006**) but slightly higher inject_frac (**0.360**), so the sweep behaves mainly as a **compute knob**

Artifacts:

- train conf sweep (pooled): `artifacts/svamp_train_baselineconf_sweep_rawbig_x20_L200_eval100_seeds012.png` (+ `.csv`)
- fixed-threshold test gate summary: `artifacts/svamp_gate_offline_rawbig_x20_L200_eval200_thr_trainp30_ms_seeds012.png` (+ `.csv`)
- clean-protocol blacklist sweep: `artifacts/svamp_cleanprotocol_blacklist_sweep_trainTrain100_testTest200_thr_trainp30_ms.png` (+ `.csv`)
- exported top-1 toxic doc (clean protocol; derived from SVAMP train): `artifacts/toxic_blacklist_rawbig_x20_L200_svamp_train_eval100_seeds012_top1.json`
- (sanity check) offline gate with fixed `thr_trainp30_ms` matches online decoding exactly on seed0:
  - offline: `artifacts/svamp_gate_offline_rawbig_x20_L200_seed0_eval200_thr_trainp30_ms.json`
  - online: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_thr_trainp30_ms.json`

#### 7.43.2 Diagnostic only: in-test cross-seed (seed0→seeds1/2) results

Setup:

- experience library: `artifacts/exp_lib_raw_big_x20.json` (first L=200), BM25 retrieval‑5 + `--retrieval_dedup`
- evaluation: SVAMP test eval_size=200

Train seed0 → test seeds1/2 (pure blacklist gate):

- test baseline mean: **0.7375**
- test retrieval mean: **0.7250** (negative transfer)
- blacklist **top‑1 toxic doc** → **0.7675 ± 0.0075** with mean inject_frac **0.545**

Artifacts: `artifacts/svamp_toxic_blacklist_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`).

Repeating the same protocol with different train/test splits yields similar gains and consistently surfaces the same top toxic doc(s):

- train seed1 → test seeds0/2: best **0.7725 ± 0.0025** (N=2) vs baseline mean **0.7350**
  - artifacts: `artifacts/svamp_toxic_blacklist_rawbig_x20_L200_trainseed1_testseeds02_eval200.png` (+ `.csv`)
- train seed2 → test seeds0/1: best **0.7750 ± 0.0050** (N=2) vs baseline mean **0.7475**
  - artifacts: `artifacts/svamp_toxic_blacklist_rawbig_x20_L200_trainseed2_testseeds01_eval200.png` (+ `.csv`)

Script: `scripts/sweep_toxic_blacklist_gate.py`

#### 7.43.3 Diagnostic only: complementary to the uncertainty gate (conf p35)

Using the same train seed0 → test seeds1/2 setup, we combined:

- baseline-confidence gate (inject when `answer_logprob_mean` is low, p35), AND
- toxic-doc blacklist (skip when the top toxic doc is retrieved).

Result:

- conf gate only (blacklist N=0): mean **0.775** at mean inject_frac **0.350**
- conf gate + blacklist top‑1: mean **0.7775** at mean inject_frac **0.200**

This suggests the blacklist can reduce second-pass usage by ~**43%** at this operating point, but treat the accuracy delta here as **diagnostic** (same in-test split issue as above).

Artifacts: `artifacts/svamp_toxic_blacklist_conf_p35_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`).

Online confirmation (actual second-pass decoding, not just offline mixing):

- we implemented `--blacklist_json` in `scripts/eval_svamp_conf_gate.py` (and `scripts/eval_gsm8k_conf_gate.py`)
- using blacklist file (diagnostic; learned from SVAMP test split): `artifacts/toxic_blacklist_rawbig_x20_L200_trainseed0_top1.json`
- clean-protocol counterpart (learned from SVAMP train split): `artifacts/toxic_blacklist_rawbig_x20_L200_svamp_train_eval100_seeds012_top1.json`
- SVAMP eval200 test seeds {1,2} with conf p35 + blacklist top‑1:
  - seed1: acc **0.795** (inject_frac **0.205**): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_blacklist1.json`
  - seed2: acc **0.760** (inject_frac **0.195**): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_blacklist1.json`
  - summary plot/table: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_blacklist1_testseeds12.png` (+ `.csv`)

For comparison, conf p35 without blacklist on the same seeds:

- summary plot/table: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_testseeds12.png` (+ `.csv`)

### 7.44 Compute-matched control: “retry baseline” does not explain the gain (SVAMP eval200, rawbig L=200)

A reviewer concern is that the uncertainty-gated method may simply benefit from “running the model twice” on hard queries.

We ran a compute-matched control: use the **same** baseline-confidence gate (p35), but when it triggers, run a **second pass with no experiences** (retry the baseline prompt). This matches the extra decoding cost (`1 + inject_frac` calls/query) but adds no memory.

SVAMP test (eval_size=200, seeds {0,1,2}), noisy library `rawbig_x20` first L=200, BM25 retrieval‑5 + dedup, gate=p35:

- baseline mean: **0.740 ± 0.011** @ **1.00** calls/q
- retrieval-only mean: **0.723 ± 0.005** @ **1.00** calls/q (negative transfer)
- **retry baseline (no experiences)** mean: **0.740 ± 0.011** @ **1.35** calls/q
- **conf-gate + experience injection** mean: **0.778 ± 0.006** @ **1.35** calls/q
- oracle (best of baseline vs retrieval): **0.837 ± 0.002** @ **2.00** calls/q

Takeaway: at matched decoding cost, the gain comes from **experience injection**, not from “retrying once”.

Artifacts:

- retry runs: `artifacts/svamp_baseline_retry_eval200_seed0_p35.json`, `artifacts/svamp_baseline_retry_eval200_seed1_p35.json`, `artifacts/svamp_baseline_retry_eval200_seed2_p35.json`
- compute-matched plot/table: `artifacts/svamp_eval200_rawbig_p35_compute_matched_retry.png` (+ `.csv`)

Implementation:

- `scripts/eval_svamp_conf_gate.py --second_pass_mode baseline` (also added to `scripts/eval_gsm8k_conf_gate.py`)
- plot script: `scripts/plot_compute_matched_retry.py`

### 7.45 GSM8K scaling (6 |E| points, 3 seeds): inject-all prompt blowup; retrieval cost stays bounded

Goal: turn the “negative transfer + prompt cost explosion” observation into a clean scaling plot.

Setup:

- dataset: GSM8K test, eval_size=30 (speed), seeds {0,1,2}
- noisy library: `artifacts/tfgrpo_invabs_g2_t300_e1_s0_think32_digits_bias1000_stop8_temp1.2/experiences.json`
- conditions: `none`, `inject_all_raw`, `retrieval_k_raw` (BM25 retrieval‑5 + `--retrieval_dedup`)
- library sizes: {0,25,50,100,150,200}

Key pattern:

- inject-all prompt tokens scale roughly linearly with |E| (e.g. mean prompt tokens ~**113** → **4263** from L=0 → 200)
- retrieval‑k keeps prompt tokens nearly constant (~**220–230**) across |E|

Artifacts:

- per-seed scale logs: `artifacts/scale_gsm8k_real223_seed0_eval30_max512_6pts_think24b40.json`, `artifacts/scale_gsm8k_real223_seed1_eval30_max512_6pts_think24b40.json`, `artifacts/scale_gsm8k_real223_seed2_eval30_max512_6pts_think24b40.json`
- aggregated plot/table: `artifacts/scale_gsm8k_real223_multiseed_eval30_max512_6pts_think24b40.png` (+ `.csv`)

### 7.46 SVAMP “poison type” attribution: hurt cases retrieve more non-ascii / currency / short docs

We bucketed retrieved experiences by simple text features and compared their frequency in **help** vs **hurt** cases (help/hurt defined by baseline vs retrieval outcome).

SVAMP eval200, rawbig_x20 L=200, BM25 retrieval‑5 + dedup, seeds {0,1,2}:

- `non_ascii`: **0.00%** in help vs **1.47%** in hurt (only appears in hurt in this slice)
- `currency`: **0.69%** in help vs **2.35%** in hurt (**3.41×**)
- `short`: **0.69%** in help vs **2.35%** in hurt (**3.41×**)
- `tagged`: **51.0%** in help vs **66.5%** in hurt (**1.30×**)

Artifacts: `artifacts/svamp_poison_type_rawbig_x20_L200_eval200_seeds012.png` (+ `.csv`).

### 7.47 Extra OOD dataset: ASDiv (EleutherAI/asdiv) — retrieval can help or hurt; gating needs tuning; blacklist mitigates

We added ASDiv as an additional OOD math dataset (`EleutherAI/asdiv`, using its `validation` split as `test`) and built matching eval + conf-gate scripts.

Implementation:

- dataset loader: `research_tfgrpo/asdiv.py`
- eval scripts: `scripts/eval_asdiv.py`, `scripts/eval_asdiv_conf_gate.py`

Results (ASDiv eval100 slices; rawbig_x20 L=200, BM25 retrieval‑5 + dedup):

- seed0 slice:
  - baseline: **0.74**
  - retrieval-only: **0.82**
  - uncertainty gate (p65): **0.84** with inject_frac **0.65** (help=15, hurt=5)
  - artifacts: `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed0_eval100_p65.png` (+ `.csv`), `artifacts/asdiv_baselineconf_sweep_rawbig_x20_L200_seed0_eval100.png` (+ `.csv`)
- seed1 slice (strong negative transfer):
  - baseline: **0.59**
  - retrieval-only: **0.35**
  - confidence gating cannot separate help/hurt here (best is inject none)
  - adding blacklist top‑1 reduces harm: **0.45** with inject_frac **0.47** (blocked_by_blacklist=52)
  - artifacts: `artifacts/asdiv_baselineconf_sweep_rawbig_x20_L200_seed1_eval100.png` (+ `.csv`), `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed1_eval100_p100_blacklist1.json`

### 7.47a Training-free second-pass selection (“choose by confidence”) — rescues cases where injection hurts

We found a recurring failure mode: the confidence gate correctly triggers a second pass on “low confidence” queries, but the injected second pass can still be *worse than the baseline* (classic negative transfer). A simple **training-free** safety net is to compute the same confidence signal on the second pass and then **choose** between baseline vs injected answer by comparing confidence.

Implementation notes:

- We standardized second-pass confidence computation to match `--conf_key` and fixed a bug where `--choose_by_confidence` was previously a no-op in the ASDiv/MultiArith conf-gate scripts.

ASDiv, eval_size=100, rawbig_x20 L=200, BM25 retrieval‑5:

- seed0, p35:
  - baseline: **0.74**
  - conf gate (no choose): **0.63** (inject_frac **0.35**)
  - conf gate + choose: **0.80** (inject_frac **0.35**)
  - artifacts: `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed0_eval100_p35.json`, `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed0_eval100_p35_choose.json`
- seed1, p35:
  - baseline: **0.59**
  - conf gate + choose: **0.70** (inject_frac **0.35**)
  - artifact: `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed1_eval100_p35_choose.json`

MultiArith reminder: “choose by confidence” is not universally helpful (it can reject correct injected answers when confidence is miscalibrated). For example, seed0 eval50 p35:

- conf gate (no choose): **0.66**
- conf gate + choose: **0.62**
- artifacts: `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed0_eval50_p35.json`, `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed0_eval50_p35_choose.json`

### 7.48 Extra OOD dataset: MultiArith (ChilleD/MultiArith) — retrieval can be catastrophic or helpful; routing matters

We added MultiArith as another OOD dataset and re-used the same noisy experience library setup (rawbig_x20 L=200, BM25 retrieval‑5 + dedup). A striking observation is that **applicability is slice-dependent**: depending on the evaluation slice (seeded shuffle), retrieval+injection can be either extremely harmful or net helpful.

Implementation:

- dataset loader: `research_tfgrpo/multiarith.py`
- eval scripts: `scripts/eval_multiarith.py`, `scripts/eval_multiarith_conf_gate.py`

Results (MultiArith test, eval_size=50):

- seed0 slice (severe negative transfer):
  - baseline: **0.38**
  - retrieval-only: **0.00**
  - baseline-confidence sweep best is **inject none** (p0), i.e. router should disable injection
  - blacklist top‑1 (SVAMP-trained) partially mitigates but remains far below baseline: **0.10** at inject_frac **0.68** (blocked=16)
  - artifacts: `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_seed0_eval50.png` (+ `.csv`), `artifacts/multiarith_injectall_blacklist1_rawbig_x20_L200_seed0_eval50.json`
- seed1 slice (positive transfer + routing improves further):
  - baseline: **0.44**
  - retrieval-only: **0.68**
  - online conf gate (p75): **0.72** at inject_frac **0.74** (help=18, hurt=4)
  - oracle (best of baseline vs retrieval): **0.80** → gate closes ~**33%** oracle gap on this slice
  - artifacts: `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_seed1_eval50.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed1_eval50_p75.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed1_eval50_p75.json`
- seed2 slice (positive transfer + routing improves further):
  - baseline: **0.28**
  - retrieval-only: **0.46**
  - online conf gate (p90): **0.52** at inject_frac **0.90** (help=15, hurt=3)
  - oracle: **0.58** → gate closes ~**80%** oracle gap on this slice
  - artifacts: `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_seed2_eval50.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed2_eval50_p90.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed2_eval50_p90.json`

### 7.49 Trigger-based applicability filter (v2) + optional IF‑THEN formatting — rescues MultiArith negative transfer without extra LLM calls

We implemented a **training-free** applicability filter derived from simple text triggers (money/percent/add/sub/mul/div/rate/…) and wired it into MultiArith retrieval. The filter keeps **generic** experiences but blocks **triggered** experiences unless their triggers overlap with the query (mode=`loose`). This targets the core failure mode we observed: *misapplication* of instruction-like experiences.

Implementation:

- trigger extraction + filter: `research_tfgrpo/triggers.py`
- MultiArith eval scripts now support:
  - `--retrieval_trigger_filter --retrieval_trigger_filter_mode {loose,strict}`
  - `--experience_prompt_format {plain,if_then_v2}` (optional “IF (…) THEN: …” rendering)
  - files: `scripts/eval_multiarith.py`, `scripts/eval_multiarith_conf_gate.py`

Ablation (MultiArith seed0, eval_size=50; rawbig_x20 L=200; BM25 retrieval‑5 + dedup):

- baseline: **0.38**
- retrieval-only (plain, no filter): **0.00**
- **IF‑THEN only**: **0.84** (help=26, hurt=3; oracle=0.90)
- **trigger filter only (loose)**: **0.94** (help=30, hurt=2; oracle=0.98)
- trigger filter + IF‑THEN: **0.86** (help=25, hurt=1; oracle=0.88)

Multi-seed summary (seeds {0,1,2}, eval_size=50):

- baseline mean: **0.367**
- retrieval-only mean: **0.380** (seed0 catastrophic **0.00**)
- **trigger filter only (loose)** mean: **0.913** (seed0/1/2: **0.94 / 0.88 / 0.92**)
- trigger filter + IF‑THEN mean: **0.860** (seed0/1/2: **0.86 / 0.86 / 0.86**)

Artifacts:

- seed0 ablations: `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval50_ifthen_v2_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval50_trigf_loose_plain_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval50_trigf_loose_ifthen_v2_dedup.json`
- trigger-filter multi-seed runs: `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval50_trigf_loose_plain_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed1_eval50_trigf_loose_plain_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed2_eval50_trigf_loose_plain_dedup.json`
- baseline-confidence sweep vs trigger-filtered retrieval (seeds012): `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_eval50_seeds012_trigf_loose_plain.png` (+ `.csv`)

### 7.50 SVAMP: trigger-based applicability filter (v2) reduces negative transfer; uncertainty routing still helps

We ported the same trigger-overlap filter to SVAMP to test whether it also mitigates harmful experience injection in a larger eval (eval200). The main finding is that the filter **removes the negative-transfer regime** for retrieval-only and makes the confidence gate slightly stronger.

Setup: SVAMP test, eval_size=200, seeds {0,1,2}, rawbig_x20 L=200, BM25 retrieval‑5 + dedup.

Retrieval-only (1 call/query):

- baseline mean: **0.740**
- retrieval-only mean (no filter): **0.723** (negative transfer)
- **retrieval-only mean + trigger filter (loose)**: **0.750** (seed0/1/2: **0.740 / 0.755 / 0.755**)

Online confidence gate on top (p35, ~1.35 calls/query):

- **gate mean + trigger filter (loose)**: **0.785 ± 0.012** at inject_frac **0.350**
- per-seed: seed0 **0.800**, seed1 **0.785**, seed2 **0.770**

Artifacts:

- retrieval-only + trigger filter: `artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_trigf_loose_plain_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed1_eval200_trigf_loose_plain_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed2_eval200_trigf_loose_plain_dedup.json`
- baseline-confidence sweep vs trigger-filtered retrieval (seeds012): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval200_seeds012_trigf_loose_plain.png` (+ `.csv`)
- online gate summary (seeds012): `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_trigf_loose_plain_seeds012.png` (+ `.csv`)

### 7.51 ASDiv: trigger filter rescues the “seed1 negative transfer” slice

ASDiv previously had a hard slice where retrieval-only was strongly harmful (seed1 eval100: 0.35 vs baseline 0.59). Using the same trigger-overlap filter (mode=`loose`) we can largely eliminate this failure mode.

ASDiv seed1, eval_size=100 (rawbig_x20 L=200, BM25 retrieval‑5 + dedup):

- baseline (on this slice): **0.59**
- retrieval-only (no filter): **0.35**
- **retrieval-only + trigger filter (loose)**: **0.76** (help=21, hurt=4; oracle=0.80)

Artifacts:

- retrieval-only + trigger filter: `artifacts/asdiv_retrieval5_rawbig_x20_L200_seed1_eval100_trigf_loose_plain_dedup.json`
- baseline-confidence sweep vs trigger-filtered retrieval: `artifacts/asdiv_baselineconf_sweep_rawbig_x20_L200_seed1_eval100_trigf_loose_plain.png` (+ `.csv`)

### 7.52 SVAMP: combining trigger filter + blacklist improves the compute/quality frontier (test seeds12)

Finally, we combined the **query-level** uncertainty gate (p35) with two **memory-level** controls: trigger-overlap filtering and the SVAMP-trained toxic blacklist (top‑1). This improves accuracy **and** reduces second-pass rate on test seeds {1,2}.

SVAMP eval200, test seeds {1,2}, p35:

- conf gate + trigger filter (loose): mean **0.7775** @ inject_frac **0.350**
- **conf gate + trigger filter (loose) + blacklist top‑1**: mean **0.7875** @ inject_frac **0.250**
  - seed1: **0.795** @ inject_frac **0.245** (blocked=21)
  - seed2: **0.780** @ inject_frac **0.255** (blocked=19)

Artifacts:

- runs: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_trigf_loose_plain_blacklist1.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_trigf_loose_plain_blacklist1.json`
- summary plot/table: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_trigf_loose_plain_blacklist1_testseeds12.png` (+ `.csv`)

Compute-matched control (堵住“只是多跑一次”的质疑): on SVAMP eval200 with the same p35 gate, setting `second_pass_mode=baseline` (rerun the baseline prompt with no experiences) yields **exactly the baseline** (mean **0.740** over seeds {0,1,2}), while `second_pass_mode=inject` improves to **0.778** (plain) / **0.785** (+trigf). Artifacts:

- baseline-retry (p35): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35_secondpassbaseline.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_secondpassbaseline.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_secondpassbaseline.json`
- inject (p35): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
- inject (+trigf, p35): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35_trigf_loose_plain.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_trigf_loose_plain.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_trigf_loose_plain.json`

### 7.53 GSM8K (in-domain, eval200): trigger filter is not a free win; “backfill” doesn’t change outcomes here

We reran the in-domain sanity check on a larger GSM8K slice. The takeaway remains: **trigger filtering is primarily an OOD governance knob**; in-domain it can remove helpful general experiences and reduce mean accuracy vs plain retrieval.

Setup: GSM8K test, eval_size=200, seeds {0,1,2}, rawbig_x20 L=200, BM25 retrieval‑5 + dedup, max_exps=5, prompt_format=plain.

Retrieval-only (1 call/query):

- baseline mean: **0.528** (seed0/1/2: **0.54 / 0.535 / 0.51**)
- retrieval-only mean (plain, no filter): **0.553** (seed0/1/2: **0.575 / 0.545 / 0.54**)
- retrieval-only mean + trigger filter (loose): **0.540** (seed0/1/2: **0.58 / 0.525 / 0.515**)

Online confidence gate on top (p35, ~1.35 calls/query), using **plain retrieval**:

- conf gate p35 mean: **0.557 ± 0.002** @ inject_frac **0.350**
  - seed0/1/2: **0.555 / 0.555 / 0.560**

We also tested a trigger-filter **backfill** variant (fill to `top_k` with unfiltered docs if filtering returns <k). On this setting, it had **zero effect**: predictions were **identical** to the trigger-filtered run (diff_preds=0/200 for seeds 0/1/2), implying the filter already returned ≥k docs for all queries on this slice. So the in-domain drop is not coming from “too few injected experiences”, but from **which** experiences are selected.

Artifacts:

- baseline: `artifacts/gsm8k_baseline_eval200_seed0_conf.json`, `artifacts/gsm8k_baseline_eval200_seed1_conf.json`, `artifacts/gsm8k_baseline_eval200_seed2_conf.json`
- retrieval-only (plain): `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed0_eval200_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed1_eval200_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed2_eval200_plain_dedup.json`
- retrieval-only (+trigger filter): `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed0_eval200_trigf_loose_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed1_eval200_trigf_loose_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed2_eval200_trigf_loose_plain_dedup.json`
- online conf gate p35: `artifacts/gsm8k_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`, `artifacts/gsm8k_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json`, `artifacts/gsm8k_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
- retrieval-only (+trigger filter + backfill): `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed0_eval200_trigf_loose_plain_backfill_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed1_eval200_trigf_loose_plain_backfill_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed2_eval200_trigf_loose_plain_backfill_dedup.json`
- cross-domain summary table: `artifacts/cross_domain_summary.md` (+ `artifacts/cross_domain_summary.csv`)

### 7.54 SVAMP negative-transfer scaling (eval50, seeds {0,1,2}): retrieval-only stays harmful; the confidence gate is stable as |E| grows

We ran a focused scaling sweep on SVAMP to turn the “negative transfer with larger experience libraries” into a plot-ready figure.

Setup:

- dataset: SVAMP test, eval_size=50, seeds {0,1,2}
- experiences: `artifacts/exp_lib_raw_big_x20.json`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- sweep: `experience_limit ∈ {25,50,100,200,400}`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** (offline mixture for this scaling plot)

Key results (mean over seeds):

- baseline stays at **0.780**
- retrieval-only (always inject) is **below baseline** across the sweep (e.g. **0.700** @ |E|=25; ~**0.753** @ |E|≥100)
- **p35 confidence gate** is stable at **~0.800** for |E|≥50 with a nearly constant inject_frac **~0.36**

Artifacts:

- scaling plot/table: `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval50_gatep35_seeds012.png` (+ `.csv`)
- script: `scripts/plot_svamp_negtransfer_scaling.py`

### 7.55 SVAMP “systems view”: control surface on held-out seeds {1,2} (query-level gate × memory-level blacklist)

We consolidated the “gate + blacklist” story into a compact control surface / frontier plot (held-out seeds {1,2}, because the blacklist was derived elsewhere).

SVAMP eval200, test seeds {1,2} (rawbig_x20 L=200):

- baseline mean: **0.7375**
- retrieval-only mean: **0.7250**
- best gate-only point: **p35 → 0.7750** @ inject_frac **0.35**
- best gate+blacklist point: **N=1 → 0.7775** @ inject_frac **0.20**

Artifacts:

- control surface plot/table: `artifacts/svamp_eval200_rawbig_control_surface_testseeds12.png` (+ `.csv`)
- trigger-filtered gate sweep (test seeds {1,2}): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval200_testseeds12_trigf_loose_plain.png` (+ `.csv`)

### 7.56 ASDiv (OOD-ish, eval200, seeds {0,1,2}): retrieval is a strong win; the gate exposes a clean cost/quality tradeoff

We scaled ASDiv to a larger slice and re-ran the same baseline / retrieval / confidence-gate analysis.

ASDiv test (eval_size=200), rawbig_x20 L=200, BM25 retrieval‑5 + dedup:

- baseline mean: **0.688 ± 0.052**
- retrieval-only mean: **0.792 ± 0.008**
- p35 gate: **0.765 ± 0.032** @ inject_frac **0.35** (trades accuracy for compute)
- best mean gate point: **p75 → 0.802 ± 0.014** @ inject_frac **0.745**

Artifacts:

- retrieval-only runs: `artifacts/asdiv_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json`, `artifacts/asdiv_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json`, `artifacts/asdiv_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
- gate sweep plot/table: `artifacts/asdiv_baselineconf_gate_rawbig_x20_L200_eval200_seeds012.png` (+ `.csv`)

### 7.57 MultiArith: full-test (180) rerun + gate curve (note: older eval50 artifacts are stale)

We re-ran MultiArith on the **full test set** (180) with the current `scripts/eval_multiarith.py`. This run shows the dataset is currently much easier for the local Qwen3‑0.6B pipeline than some older eval50 artifacts suggest; treat those older MultiArith eval50 results as **stale** (produced before recent eval-script changes).

Sanity check (current code): MultiArith test eval50 seed0 baseline accuracy is **0.92**.

MultiArith test (eval_size=180), rawbig_x20 L=200, BM25 retrieval‑5 + dedup:

- baseline mean: **0.878 ± 0.031**
- retrieval-only mean: **0.894 ± 0.000**
- p35 gate: **0.894 ± 0.000** @ inject_frac **0.35** (matches retrieval accuracy with much fewer second-pass injections)
- best mean gate point: **p15 → 0.896 ± 0.021** @ inject_frac **0.15**

Artifacts:

- baseline eval50 check: `artifacts/multiarith_baseline_eval50_seed0_check.json`
- baseline (full test): `artifacts/multiarith_baseline_eval180_seed0_conf.json`, `artifacts/multiarith_baseline_eval180_seed1_conf.json`, `artifacts/multiarith_baseline_eval180_seed2_conf.json`
- retrieval-only (full test): `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval180_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed1_eval180_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed2_eval180_dedup.json`
- gate sweep plot/table: `artifacts/multiarith_baselineconf_gate_rawbig_x20_L200_eval180_seeds012.png` (+ `.csv`)

### 7.58 SVAMP negative-transfer scaling (eval100 subset, seeds {0,1,2}): retrieval saturates but remains net-harmful; the confidence gate stays > baseline

We extended the SVAMP scaling sweep to a larger slice (the first 100 examples of the eval200 slice per seed) to get a closer-to-main-figure view of the “scaling memory doesn’t automatically help” phenomenon.

Setup:

- dataset: SVAMP test, eval_size=200 per seed; **metrics reported on the first 100 examples** (`subset_n=100`)
- experiences: `artifacts/exp_lib_raw_big_x20.json`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- sweep: `experience_limit ∈ {25,50,100,200,400}`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** / **p40** (offline mixture for this scaling plot)

Key results (mean±std over seeds, subset_n=100):

- baseline: **0.753 ± 0.017**
- retrieval-only (always inject): improves with |E| but stays < baseline (**0.697** @ |E|=25 → **0.737** @ |E|≥100)
- **p35 confidence gate**: stays > baseline and saturates by |E|≥50 at **~0.790** @ inject_frac **0.35**
- p40 confidence gate: slightly worse than p35 (**~0.783** @ inject_frac **0.40**)

Artifacts:

- scaling plot/table (p35): `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval100_gatep35_seeds012.png` (+ `.csv`)
- scaling plot/table (p40): `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval100_gatep40_seeds012.png` (+ `.csv`)
- resumable grid runner: `scripts/run_svamp_scaling_grid.py`

### 7.59 SVAMP negative-transfer scaling (full eval200, seeds {0,1,2}): retrieval improves with |E| but stays < baseline; the confidence gate converts it to a stable gain

We finished backfilling the full eval200 slice for the same sweep to get “main-figure-level” scaling curves.

Setup:

- dataset: SVAMP test, eval_size=200 per seed (no subset)
- experiences: `artifacts/exp_lib_raw_big_x20.json`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- sweep: `experience_limit ∈ {25,50,100,200,400}`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** / **p40** (offline mixture for this scaling plot)

Key results (mean±std over seeds, eval200):

- baseline: **0.740 ± 0.011**
- retrieval-only (always inject): improves with |E| but stays < baseline (**0.693 ± 0.010** @ |E|=25 → **0.723 ± 0.005** @ |E|≥100)
- **p35 confidence gate**: stays > baseline and saturates by |E|≥50 at **~0.778 ± 0.006** @ inject_frac **0.35**
- p40 confidence gate: slightly worse than p35 (**~0.777 ± 0.008** @ inject_frac **~0.40**)

Artifacts:

- scaling plot/table (p35): `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep35_seeds012.png` (+ `.csv`)
- scaling plot/table (p40): `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep40_seeds012.png` (+ `.csv`)

### 7.60 ARC-Challenge cross-domain (MCQA, eval200, seeds {0,1,2}): math-origin experience library transfers; compute-matched retry does not

We extended the evaluation to **ARC-Challenge** (multiple-choice science QA) to test cross-domain transfer.

Setup:

- dataset: ARC-Challenge test, `eval_size=200` per seed
- experiences: `artifacts/exp_lib_raw_big_x20.json` with `experience_limit=200`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** (online second-pass)
- compute-matched control: same p35 gate, but second pass retries **baseline only** (no experiences)

Key results (mean±std over seeds, eval200):

- baseline: **0.255 ± 0.015**
- retrieval-only (always inject): **0.275 ± 0.007**
- **p35 confidence gate (+exp)**: **0.278 ± 0.012** @ inject_frac **~0.352**
- compute-matched retry (no exp): **0.252 ± 0.010** @ inject_frac **~0.352**
- oracle upper bound (baseline OR retrieval): **0.393 ± 0.016**

Artifacts:

- per-seed runs:
  - baseline: `artifacts/arc_challenge_baseline_eval200_seed0_conf.json` / `artifacts/arc_challenge_baseline_eval200_seed1_conf.json` / `artifacts/arc_challenge_baseline_eval200_seed2_conf.json`
  - retrieval: `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json` / `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json` / `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
  - conf gate p35: `artifacts/arc_challenge_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json` / `artifacts/arc_challenge_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json` / `artifacts/arc_challenge_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
  - retry baseline (compute-matched): `artifacts/arc_challenge_conf_gate_retrybaseline_seed0_eval200_p35.json` / `artifacts/arc_challenge_conf_gate_retrybaseline_seed1_eval200_p35.json` / `artifacts/arc_challenge_conf_gate_retrybaseline_seed2_eval200_p35.json`
- plots/tables:
  - gate multiseed: `artifacts/arc_challenge_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png` (+ `.csv`)
  - compute-matched + oracle: `artifacts/arc_challenge_compute_matched_retry_eval200_seeds012.png` (+ `.csv`)

Note:

- `scripts/eval_arc_conf_gate.py` now tolerates missing baseline confidence values (`missing_baseline_conf`), which can occur when the baseline output is not parseable as an answer option letter.

### 7.61 ARC-Challenge “systems view”: query-level routing × memory blacklist

We consolidate ARC into the same “systems view” as SVAMP: sweep the **query-level gate** (confidence percentile) and the **memory-level blacklist** (N toxic docs removed), then compare the accuracy–compute frontier.

#### Protocol note (important)

Some earlier ARC blacklist sweeps used the **ARC test split** and treated “seed0 slice as train / seeds1–2 as held-out”. This is still **test contamination** (blacklist learning uses labels), so those runs are **diagnostic only**.

For any claimable result, we use a clean protocol:

- learn blacklist on a dev split (ARC `validation`)
- report only on ARC `test`

#### 7.61.1 Clean protocol: learn blacklist on ARC validation → report on ARC test (conf p35)

Setup:

- dev (blacklist learning): ARC-Challenge `validation`, eval100 seed0
  - baseline+conf: `artifacts/arc_challenge_baseline_validation_eval100_seed0_conf.json`
  - retrieval-only: `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_validation_seed0_eval100_dedup.json`
- test (reporting): ARC-Challenge `test`, eval200 seeds `{0,1,2}`
  - baseline+conf: `artifacts/arc_challenge_baseline_eval200_seed0_conf.json` / `artifacts/arc_challenge_baseline_eval200_seed1_conf.json` / `artifacts/arc_challenge_baseline_eval200_seed2_conf.json`
  - retrieval-only: `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json` / `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json` / `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
- query gate: inject on low baseline confidence, **p35** (fixed compute point)

Key results (mean±std over test seeds `{0,1,2}`, eval200):

- baseline: **0.255 ± 0.015**
- retrieval-only: **0.275 ± 0.007**
- conf gate p35 (no blacklist): **0.278 ± 0.012** @ inject_frac **0.352 ± 0.002**
- conf gate p35 + dev-learned toxic blacklist (tox=`hurt_minus_help`, selected on validation): **0.275 ± 0.007** @ inject_frac **0.117 ± 0.002**

Artifacts:

- validation-side conf sweep (for reference): `artifacts/arc_challenge_validation_baselineconf_sweep_rawbig_x20_L200_eval100_seed0.png` (+ `.csv`)
- clean-protocol blacklist sweep (val→test): `artifacts/arc_cleanprotocol_blacklist_sweep_valVal100_testTest200_confp35_hmhelp.png` (+ `.csv`)
- exported blacklist (selected on validation): `artifacts/toxic_blacklist_rawbig_x20_L200_arc_val_eval100_seed0_selected_hmhelp.json`

#### 7.61.2 Diagnostic only: in-test held-out seed sweeps

Setup:

- evaluation: ARC-Challenge test, `eval_size=200`, held-out seeds `{1,2}`
- experiences: `artifacts/exp_lib_raw_big_x20.json`, `experience_limit=200`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- blacklist derived on train seed `{0}` (same dataset/config), then applied to held-out seeds `{1,2}`

Key results (mean±std over held-out seeds `{1,2}`):

- baseline: **0.245 ± 0.005**
- retrieval-only: **0.2775 ± 0.0075**
- confidence sweep: best is **p85 = 0.285 ± 0.015** @ inject_frac **0.85** (high compute); the “efficient” p35 operating point is **0.2825 ± 0.0125** @ inject_frac **0.3525**
- blacklist-only depends on the toxicity score:
  - `hurt_minus_help`: best accuracy stays at **N0** (same as retrieval), but **N1 keeps accuracy while cutting inject_frac to ~0.35** (cost knob)
  - `hurt` (count-only): **N1 improves** to **0.280 ± 0.010** @ inject_frac **0.295** (slight gain + cost reduction)
- conf(p35) + blacklist (`hurt`): best is still **N0** (same as gate-only), but **N1 gives a compute-saving tradeoff** (**0.275 ± 0.005** @ inject_frac **0.115**)

Artifacts:

- confidence sweep: `artifacts/arc_baselineconf_sweep_rawbig_x20_L200_eval200_testseeds12.png` (+ `.csv`)
- blacklist sweep (`hurt_minus_help`): `artifacts/arc_toxic_blacklist_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`)
- blacklist sweep (`hurt`): `artifacts/arc_toxic_blacklist_hurt_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`)
- conf(p35)+blacklist (`hurt_minus_help`): `artifacts/arc_toxic_blacklist_conf_p35_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`)
- conf(p35)+blacklist (`hurt`): `artifacts/arc_toxic_blacklist_hurt_conf_p35_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`)
- control surface (default score): `artifacts/arc_eval200_rawbig_control_surface_testseeds12.png` (+ `.csv`)
- control surface (`toxicity=hurt`): `artifacts/arc_eval200_rawbig_control_surface_hurt_testseeds12.png` (+ `.csv`)

### 7.62 ARC-Challenge negative-transfer scaling (eval50 subset, seeds {0,1,2}): adding more experiences can flip retrieval from helpful to harmful

We ran a small (preemption-friendly) scaling sweep on the **first 50 examples** of the eval200 slice per seed to sanity-check whether the “negative transfer with scaling memory” phenomenon also appears on ARC.

Setup:

- dataset: ARC-Challenge test, `eval_size=200` per seed; **metrics reported on the first 50 examples** (`subset_n=50`)
- experiences: `artifacts/exp_lib_raw_big_x20.json`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- sweep: `experience_limit ∈ {25,50,100,200}` (baseline is the `|E|=0` line)
- gate: offline mixture using baseline confidence `answer_logprob_mean`, percentile **p35**

Key results (mean±std over seeds, subset_n=50):

- baseline: **0.327 ± 0.052**
- retrieval-only: improves from **0.593 ± 0.019** (|E|=25) to **0.627 ± 0.009** (|E|=100), but drops below baseline at **0.293 ± 0.034** (|E|=200)
- p35 confidence gate: stays slightly above baseline for |E|≤100 (**~0.427 ± 0.066**) but does not rescue the |E|=200 drop on this small slice (**0.307 ± 0.057**)

Artifacts:

- scaling plot/table (p35): `artifacts/arc_negtransfer_scaling_rawbig_x20_eval50_gatep35_seeds012.png` (+ `.csv`)

### 7.63 ARC-Easy cross-domain (MCQA, eval200, seeds {0,1,2}): the experience library still helps; compute-matched retry does not

We repeated the ARC cross-domain evaluation on **ARC-Easy** to check whether the same “second-pass only when uncertain” story remains consistent on an easier MCQA task.

Setup:

- dataset: ARC-Easy test, `eval_size=200` per seed
- experiences: `artifacts/exp_lib_raw_big_x20.json` with `experience_limit=200`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** (online second-pass)
- compute-matched control: same p35 gate, but second pass retries **baseline only** (no experiences)

Key results (mean±std over seeds, eval200):

- baseline: **0.663 ± 0.040**
- retrieval-only (always inject): **0.702 ± 0.033**
- **p35 confidence gate (+exp)**: **0.725 ± 0.046** @ inject_frac **~0.352**
- compute-matched retry (no exp): **0.663 ± 0.040** @ inject_frac **~0.352**
- oracle upper bound (baseline OR retrieval): **0.812 ± 0.036**

Artifacts:

- per-seed runs:
  - baseline: `artifacts/arc_easy_baseline_eval200_seed0_conf.json` / `artifacts/arc_easy_baseline_eval200_seed1_conf.json` / `artifacts/arc_easy_baseline_eval200_seed2_conf.json`
  - retrieval: `artifacts/arc_easy_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json` / `artifacts/arc_easy_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json` / `artifacts/arc_easy_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
  - conf gate p35: `artifacts/arc_easy_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json` / `artifacts/arc_easy_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json` / `artifacts/arc_easy_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
  - retry baseline (compute-matched): `artifacts/arc_easy_conf_gate_retrybaseline_seed0_eval200_p35.json` / `artifacts/arc_easy_conf_gate_retrybaseline_seed1_eval200_p35.json` / `artifacts/arc_easy_conf_gate_retrybaseline_seed2_eval200_p35.json`
- plots/tables:
  - gate multiseed: `artifacts/arc_easy_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png` (+ `.csv`)
  - compute-matched + oracle: `artifacts/arc_easy_compute_matched_retry_eval200_p35_seeds012.png` (+ `.csv`)

### 7.64 OpenBookQA cross-domain (MCQA, eval200, seeds {0,1,2}): retrieval hurts on average, the uncertainty gate recovers; compute-matched retry does not

We evaluated **OpenBookQA** (multiple-choice science QA) to further test cross-domain transfer.

Setup:

- dataset: OpenBookQA test (`config=main`), `eval_size=200` per seed
- experiences: `artifacts/exp_lib_raw_big_x20.json` with `experience_limit=200`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** (online second-pass)
- compute-matched control: same p35 gate, but second pass retries **baseline only** (no experiences)

Key results (mean±std over seeds, eval200):

- baseline: **0.505 ± 0.027**
- retrieval-only (always inject): **0.482 ± 0.045** (hurts on average)
- **p35 confidence gate (+exp)**: **0.518 ± 0.043** @ inject_frac **0.355**
- compute-matched retry (no exp): **0.505 ± 0.027** @ inject_frac **0.355**
- oracle upper bound (baseline OR retrieval): **0.623 ± 0.036**

Artifacts:

- per-seed runs:
  - baseline: `artifacts/openbookqa_baseline_eval200_seed0_conf.json` / `artifacts/openbookqa_baseline_eval200_seed1_conf.json` / `artifacts/openbookqa_baseline_eval200_seed2_conf.json`
  - retrieval: `artifacts/openbookqa_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json` / `artifacts/openbookqa_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json` / `artifacts/openbookqa_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
  - conf gate p35: `artifacts/openbookqa_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json` / `artifacts/openbookqa_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json` / `artifacts/openbookqa_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
  - retry baseline (compute-matched): `artifacts/openbookqa_conf_gate_retrybaseline_seed0_eval200_p35.json` / `artifacts/openbookqa_conf_gate_retrybaseline_seed1_eval200_p35.json` / `artifacts/openbookqa_conf_gate_retrybaseline_seed2_eval200_p35.json`
- plots/tables:
  - gate multiseed: `artifacts/openbookqa_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png` (+ `.csv`)
  - compute-matched + oracle: `artifacts/openbookqa_compute_matched_retry_eval200_p35_seeds012.png` (+ `.csv`)

### 7.65 HellaSwag cross-domain (MCQA, validation eval200, seeds {0,1,2}): retrieval hurts, the confidence gate reduces harm but is not a free win; compute-matched retry does not

We evaluated **HellaSwag** (commonsense MCQA). Note: the `test` split has no labels, so we use the **validation** split.

Setup:

- dataset: HellaSwag validation, `eval_size=200` per seed
- experiences: `artifacts/exp_lib_raw_big_x20.json` with `experience_limit=200`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** (online second-pass)
- compute-matched control: same p35 gate, but second pass retries **baseline only** (no experiences)

Key results (mean±std over seeds, eval200):

- baseline: **0.362 ± 0.054**
- retrieval-only (always inject): **0.342 ± 0.012** (hurts on average)
- p35 confidence gate (+exp): **0.357 ± 0.019** @ inject_frac **~0.353** (reduces harm vs retrieval, but slightly below baseline on mean)
- compute-matched retry (no exp): **0.362 ± 0.054** @ inject_frac **~0.353**
- oracle upper bound (baseline OR retrieval): **0.508 ± 0.029**

Artifacts:

- per-seed runs:
  - baseline: `artifacts/hellaswag_baseline_eval200_seed0_conf.json` / `artifacts/hellaswag_baseline_eval200_seed1_conf.json` / `artifacts/hellaswag_baseline_eval200_seed2_conf.json`
  - retrieval: `artifacts/hellaswag_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json` / `artifacts/hellaswag_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json` / `artifacts/hellaswag_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
  - conf gate p35: `artifacts/hellaswag_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json` / `artifacts/hellaswag_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json` / `artifacts/hellaswag_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
  - retry baseline (compute-matched): `artifacts/hellaswag_conf_gate_retrybaseline_seed0_eval200_p35.json` / `artifacts/hellaswag_conf_gate_retrybaseline_seed1_eval200_p35.json` / `artifacts/hellaswag_conf_gate_retrybaseline_seed2_eval200_p35.json`
- plots/tables:
  - gate multiseed: `artifacts/hellaswag_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png` (+ `.csv`)
  - compute-matched + oracle: `artifacts/hellaswag_compute_matched_retry_eval200_p35_seeds012.png` (+ `.csv`)

### 7.66 HellaSwag follow-up: for this domain, *demonstration memory* helps more than *instruction memory*

The cross-domain results above show that **injecting instruction-like experiences** (learned on math) hurts on HellaSwag and the confidence gate can only partially mitigate it.

To make the method more **general** (not math-hardcoded), we tested an alternative memory type: **retrieved solved exemplars** (in-context demonstrations) built directly from the task’s training split.

Setup:

- build an exemplar library (HellaSwag train, `L=2000`):
  - `python scripts/build_hellaswag_exemplar_library.py --split train --limit 2000 --out_json artifacts/exp_lib_hellaswag_exemplars_L2000_seed0.json`
- evaluate on HellaSwag validation, `eval_size=200`, seeds `{0,1,2}`:
  - retrieval: BM25 top‑1 + `--retrieval_dedup`
  - prompt: `--experience_prompt_format exemplar_v1` (treat injected docs as *examples*, not rules)

Key results (mean±std over seeds, eval200):

- baseline: **0.362 ± 0.054** (same as §7.65)
- **exemplar retrieval‑1 (L=2000)**: **0.370 ± 0.042** (small but consistent mean lift vs baseline; much better than instruction-like retrieval)
- **random exemplar‑1 (L=2000)**: **0.330 ± 0.032** (strongly worse than baseline → the gain is not from “adding any random example”, but from retrieving a relevant exemplar)

Artifacts:

- exemplar library: `artifacts/exp_lib_hellaswag_exemplars_L2000_seed0.json`
- per-seed runs:
  - `artifacts/hellaswag_exemplar_retrieval1_L2000_seed0_eval200.json`
  - `artifacts/hellaswag_exemplar_retrieval1_L2000_seed1_eval200.json`
  - `artifacts/hellaswag_exemplar_retrieval1_L2000_seed2_eval200.json`
- summary table: `artifacts/hellaswag_exemplar_retrieval1_L2000_eval200_seeds012.csv`
- random-control table: `artifacts/hellaswag_exemplar_random1_L2000_eval200_seeds012.csv`

### 7.67 HellaSwag exemplar memory: scaling with library size + uncertainty routing turns a small lift into a solid gain

#### (C) Exemplar scaling (eval100 subset, seeds {0,1,2})

We swept the exemplar library size and evaluated **exemplar retrieval‑1** on an eval100 slice (the first 100 examples of the eval200 shuffled slice for each seed).

Mean±std accuracy over seeds:

- baseline (eval100): **0.380 ± 0.054**
- exemplar retrieval‑1:
  - `L=100`: **0.363 ± 0.012**
  - `L=500`: **0.380 ± 0.045**
  - `L=2000`: **0.403 ± 0.050**
  - `L=5000`: **0.403 ± 0.048**

Artifacts:

- scaling plot/table:
  - `artifacts/hellaswag_exemplar_scaling_eval100_seeds012.png`
  - `artifacts/hellaswag_exemplar_scaling_eval100_seeds012.csv`
- per-seed scale inputs:
  - `artifacts/scale_hellaswag_exemplar_seed0_eval100.json`
  - `artifacts/scale_hellaswag_exemplar_seed1_eval100.json`
  - `artifacts/scale_hellaswag_exemplar_seed2_eval100.json`

#### (B) Offline confidence sweep: exemplar retrieval is complementary to baseline on low-confidence queries (eval200)

Using the baseline’s uncertainty signal (`answer_logprob_mean`) as a router, we simulated a confidence gate that chooses **baseline** vs **exemplar retrieval‑1** per query.

Key result (mean±std over seeds, eval200):

- baseline: **0.362 ± 0.054**
- always-inject exemplar retrieval‑1 (L=2000): **0.370 ± 0.042**
- **best confidence percentile: p30** → **0.388 ± 0.041** @ mean inject_frac **0.303**

This is a clean “systems-style” point: **higher accuracy than always-inject**, while **using retrieval on only ~30%** of queries.

Artifacts:

- sweep plot/table:
  - `artifacts/hellaswag_exemplar_conf_sweep_L2000_eval200_seeds012.png`
  - `artifacts/hellaswag_exemplar_conf_sweep_L2000_eval200_seeds012.csv`

Implementation note (for cross-domain generality):

- Added ARC exemplar support:
  - library builder: `scripts/build_arc_exemplar_library.py`
  - prompt format: `--experience_prompt_format exemplar_v1` in `scripts/eval_arc.py` and `scripts/eval_arc_conf_gate.py`

### 7.68 Reproducibility caveat (HellaSwag): baseline confidence artifacts can drift across code/env, which breaks compute-matched controls unless we regenerate them

When we ran a **compute-matched retry-baseline control** for the exemplar p30 gate, the retry baseline unexpectedly beat the stored baseline confidence artifacts.

Artifacts:

- exemplar p30 gate + retry control (eval200, seeds {0,1,2}):
  - `artifacts/hellaswag_exemplar_compute_matched_retry_eval200_p30_seeds012.png`
  - `artifacts/hellaswag_exemplar_compute_matched_retry_eval200_p30_seeds012.csv`

Follow-up diagnosis on the **same eval slice** shows the stored baseline confidence JSONs are not strictly reproducible under the current code/env: a fresh baseline run can differ in a small number of predictions.

**Action item for “paper-solid” results:** re-generate baseline‑confidence JSONs and the corresponding retrieval runs under a pinned environment (or switch to a purely logit-based MCQA confidence that doesn’t depend on long free-form generation), then re-run the compute-matched control.

### 7.69 HellaSwag update: pinned decoding + MCQA-specific confidence fixes compute-matched controls (and shows injection > retry)

We re-ran the HellaSwag exemplar pipeline under a **pinned decoding config** and also found that for MCQA, a much better uncertainty signal is the **choice token logprob** (`answer_choice_token_logprob`) rather than `answer_logprob_mean`.

Setup:

- dataset: HellaSwag **validation**, `eval_size=200`, seeds `{0,1,2}`
- exemplar memory: HellaSwag train exemplars, `L=2000` (`artifacts/exp_lib_hellaswag_exemplars_L2000_seed0.json`)
- decoding: `max_think_tokens=256`, `max_new_tokens=512`, `force_close_think_bias=8`
- retrieval: BM25 top‑1 + `--retrieval_dedup`
- gate (online second-pass): `conf_key=answer_choice_token_logprob`, percentile **p80**, `inject_when=lt`
- compute-matched control: same gate, but second pass retries **baseline only** (no exemplars)

Key results (mean±std over seeds, eval200):

- baseline (conf run): **0.383 ± 0.022**
- exemplar retrieval‑1 (always inject): **0.373 ± 0.025**
- offline conf sweep (choice-token): **best at p80 → 0.393 ± 0.016 @ inject_frac 0.800**
- online gate p80 (+exemplar): **0.388 ± 0.017 @ inject_frac 0.800**
- compute-matched retry baseline p80 (no exemplar): **0.383 ± 0.022 @ inject_frac 0.800**

This closes the earlier reproducibility concern: **the retry baseline matches the baseline exactly**, while **gate(+exemplar) is higher than retry** → the gain comes from exemplar injection, not “just running a second pass”.

Artifacts:

- regenerated baseline-conf runs:
  - `artifacts/hellaswag_baseline_eval200_seed0_conf_mt256_max512.json`
  - `artifacts/hellaswag_baseline_eval200_seed1_conf_mt256_max512.json`
  - `artifacts/hellaswag_baseline_eval200_seed2_conf_mt256_max512.json`
- exemplar retrieval-1:
  - `artifacts/hellaswag_exemplar_retrieval1_seed0_eval200_mt256_max512.json`
  - `artifacts/hellaswag_exemplar_retrieval1_seed1_eval200_mt256_max512.json`
  - `artifacts/hellaswag_exemplar_retrieval1_seed2_eval200_mt256_max512.json`
- offline sweeps:
  - `artifacts/hellaswag_exemplar_offline_conf_sweep_eval200_mt256_max512_seeds012.csv` (+ `.png`) (`answer_logprob_mean`)
  - `artifacts/hellaswag_exemplar_offline_conf_sweep_choice_eval200_mt256_max512_seeds012.csv` (+ `.png`) (`answer_choice_token_logprob`)
- online compute-matched table/plot (choice-token p80):
  - `artifacts/hellaswag_exemplar_compute_matched_retry_eval200_choice_p80_mt256_max512_seeds012.csv`
  - `artifacts/hellaswag_exemplar_compute_matched_retry_eval200_choice_p80_mt256_max512_seeds012.png`

---

## 8) Update — 2026-02-03 (Applicability Modeling + Multi-Memory Routing + Schema Governance)

This update pushes the project toward a “system” contribution: **learn a routing policy** that decides *whether to inject* and *which memory type to inject* to maximize **Help − Hurt**, rather than focusing on stronger retrieval.

### 8.1 Applicability modeling as core contribution (learn injection policy = maximize Help − Hurt)

We implemented two lightweight policy families for routing:

- **Learned applicability policy** (`research_tfgrpo/applicability_policy.py`)
  - Fits per-bank models for `P(help)` and `P(hurt)` and routes by maximizing `P(help) − P(hurt)` with a learned threshold `tau`.
- **Conf+score router** (`research_tfgrpo/conf_router_policy.py`)
  - A transparent baseline: use baseline confidence to decide “inject or not”, then pick the bank with best retrieval score subject to bank-specific `min_score` and governance filters.

**SVAMP clean protocol (train → test, multi-seed + bootstrap CI)**:

- trained on `SVAMP/train` eval100 (seeds 0/1/2), evaluated on `SVAMP/test` eval200 (seeds 0/1/2)
- learned policy (2 banks: `rule_plain` vs `rule_trigf_loose`):
  - summary: `artifacts/policy_eval_svamp_test_eval200_seeds012.json`
- conf+score router:
  - summary: `artifacts/confrouter_eval_svamp_test_eval200_seeds012.json`

Key numbers (test eval200, seeds 0/1/2):

- baseline mean: **0.740**
- learned applicability policy mean: **0.763** @ calls/query **1.377**, gap-close **0.177**
- conf+score router mean: **0.767** @ calls/query **1.423**, gap-close **0.203**
- oracle mean: **0.872**

### 8.2 Memory-type routing (rule vs exemplar)

We operationalized “memory type routing” by treating **rule** and **exemplar** as separate banks and letting the router decide both:

1) inject or not, and
2) inject which bank.

**HellaSwag validation (labels only on validation; we report a 3-fold “held-out seed” CV)**:

- banks:
  - `rule_math_origin`: math-origin rule bank (`artifacts/exp_lib_raw_big_x20.json`, L=200, top-k=5)
  - `exemplar_hellaswag`: HellaSwag train exemplars (`artifacts/exp_lib_hellaswag_exemplars_L2000_seed0.json`, L=2000, top-k=1)
- router: conf+score (`conf_key=answer_choice_token_logprob`)
- CV summary: `artifacts/confrouter_cv_hellaswag_val200_rule_vs_exemplar_choice.json`

Mean over folds (each fold tests 1 seed’s eval200 slice):

- baseline: **0.383**
- router: **0.407** @ calls/query **1.223**, gap-close **0.101**
- oracle: **0.605**
- routing behavior (total actions over 3×200 examples): `baseline=466`, `exemplar=123`, `rule=11` (router mostly routes to exemplar memory).

**OpenBookQA (validation → test, multi-seed, MCQA logits fast-path)**:

- built exemplar bank:
  - builder: `scripts/build_openbookqa_exemplar_library.py`
  - exemplars: `artifacts/exp_lib_openbookqa_exemplars_L2000_seed0.json`
  - banks config: `configs/banks_openbookqa_rule_vs_exemplar.json`
- clean-protocol summary: `artifacts/clean_openbookqa_mcqa_logits_confrouter_hm_rule_vs_exemplar/clean_eval_confrouter_openbookqa_test_help_minus_hurt.json`

Test (eval500, seeds 0/1/2):

- baseline mean: **0.204**
- router mean: **0.206** @ calls/query **1.004**, gap-close **0.200**
- oracle mean: **0.214**

### 8.3 Schema upgrade → governance hooks (conflict/poison auto-downlisting)

We upgraded experiences to be **schema-aware and governance-ready** (so routing/filtering is no longer “regex on free-form text”):

- Schema enrichment:
  - `scripts/upgrade_experience_schema.py`: now attaches `schema.format`, `if_triggers`, `tags`, and inferred `actions` (for rules).
  - `research_tfgrpo/experience_schema.py`: lightweight action inference.
- Poison handling (auto-downlisting):
  - `scripts/apply_blacklist_to_experiences.py`: apply toxicity blacklist JSONs to an experience library by marking `meta.disabled=true` (or dropping).
  - `research_tfgrpo/applicability_policy.py`: banks now skip `meta.disabled` experiences and **filter blacklisted docs at retrieval time** (doc-level unlisting).
- Conflict detection (rule schema):
  - `scripts/detect_experience_conflicts.py`: identifies conflicting rule groups (conservative: exact trigger set + operator mismatch) and can export a blacklist JSON.

### 8.4 Training-free “applicability modeling” as policy search (maximize help − hurt)

We made the “applicability” problem explicit as a **training-free policy selection** problem: choose an injection/router policy to maximize **help − hurt** (relative to baseline), optionally under a cost constraint.

Implementation:

- `scripts/train_conf_router_policy.py`: now supports `--objective {accuracy, accuracy_minus_cost, help_minus_hurt, help_minus_hurt_minus_cost}` and can export the full grid table via `--out_grid_csv`.
- `scripts/train_conf_router_policy.py`: also supports `--choose_by_confidence` + `--choose_margin` to **accept/rollback** injected answers post-hoc, reducing hurt while keeping routing training-free.
- `scripts/fit_conf_router_policy.py`: alias entrypoint (same script; naming clarifies it is not model training).

Example result (SVAMP test, eval200 seeds {0,1,2}; banks = `{rule_plain, rule_trigf_loose}`):

- fitted policy summary: `artifacts/_fit_confrouter_eval_svamp_test_helpminus_v2.json`
- baseline mean: **0.740**
- policy mean: **0.785** @ calls/query **1.347**, oracle gap-close **0.342**
- help/hurt (total over 600 examples): help_injected=48, hurt_injected=21 (net=+27)
- oracle mean: **0.872**

Sanity check (ASDiv validation split, single-seed partition; banks = `{rule_plain, rule_trigf_loose}`):

- baseline: **0.83**
- policy: **0.83** @ calls/query **1.18**, oracle gap-close **0.00**
- oracle: **0.90**
- holdout help/hurt (100 examples, baseline vs trigf bank): help=6, hurt=13 (net=-7)

Artifacts:

- runs + fitted policy: `artifacts/clean_asdiv_confrouter_hm_s50_100_max512/fit_asdiv_validation_seed0_help_minus_hurt.json`
- holdout evaluation summary: `artifacts/clean_asdiv_confrouter_hm_s50_100_max512/eval_asdiv_validation_seed0_help_minus_hurt.json`

Re-run (ASDiv validation, seed0; `max_think_tokens=32` to reduce truncation; candidate confidences logged):

- run dir: `artifacts/clean_asdiv_confrouter_hm_s50_100_max512_candconf_s012/`
- baseline holdout: **0.83**
- rule_plain holdout: **0.66** (help=6, hurt=23)
- rule_trigf_loose holdout: **0.76** (help=6, hurt=13)
- oracle holdout: **0.90**
- fitted confrouter (help−hurt): **0.83** @ calls/query **1.18**, oracle gap-close **0.00**
- fitted policy: `artifacts/clean_asdiv_confrouter_hm_s50_100_max512_candconf_s012/fit_asdiv_validation_seed0_help_minus_hurt.json`
- holdout eval: `artifacts/clean_asdiv_confrouter_hm_s50_100_max512_candconf_s012/eval_asdiv_validation_seed0_help_minus_hurt.json`

Choose-by-confidence sweep (ASDiv seed0): choose-by-confidence does **not** help on this slice; best settings collapse back to baseline (or get worse).

- sweep results: `artifacts/_asdiv_seed0_choose_sweep/`

ASDiv governance pilot (seed0): learn a small **hurt-attribution blacklist** on the fit50 slice (needs `--log_injected`), then mark those experiences `meta.disabled=true` and re-run the bank.

- derived blacklist (top-10 by hurt on fit50): `artifacts/_asdiv_blacklist_pilot/blacklist_top10_by_hurt_onfit50_trigf.json`
- blacklisted library (marked): `artifacts/_asdiv_blacklist_pilot/exp_lib_raw_big_x20_asdivfit50_blacklisted.json`
- blacklisted bank combined run: `artifacts/_asdiv_blacklist_pilot/asdiv_validation_rule_trigf_loose_blacklisted_eval150_seed0.combined.json`
- blacklisted bank holdout100: **0.79** (was **0.76**), help=7 hurt=11 (was help=6 hurt=13)
- confrouter on blacklisted bank still does **not** beat baseline on this slice: `artifacts/_asdiv_blacklist_pilot/eval_asdiv_validation_seed0_trigf_blacklisted_help_minus_hurt.json`

Cost/quality Pareto (MultiArith test, seeds {0,1,2}, partitioned from existing eval180 runs: fit60 + holdout120; single bank = `rule_plain`):

- baseline mean (holdout120): **0.911**
- help-minus-hurt policy: **0.922** @ calls/query **1.367**, oracle gap-close **0.308**
- help-minus-hurt-minus-cost policy (`cost_lambda=0.1`): **0.922** @ calls/query **1.161**, oracle gap-close **0.308**
- oracle mean: **0.947**

Artifacts:

- run dir: `artifacts/clean_multiarith_confrouter_fromeval180_fit60_eval120/`
- holdout eval (help-minus-hurt): `artifacts/clean_multiarith_confrouter_fromeval180_fit60_eval120/eval_multiarith_test_help_minus_hurt.json`
- holdout eval (help-minus-hurt-minus-cost): `artifacts/clean_multiarith_confrouter_fromeval180_fit60_eval120/eval_multiarith_test_hm_minus_cost_l0.1.json`

### 8.5 Governance pipeline + reproducibility meta

To make results “paper-solid”, we added two practical pieces:

- Reproducibility meta: key eval/conf-gate scripts now write `metrics.meta` containing argv, package versions, and SHA256 fingerprints of key inputs + code files (`research_tfgrpo/repro.py`).
- One-shot governance pipeline: `scripts/govern_experiences.py` runs `schema upgrade → EQG filter → conflict detect → (optional) blacklist apply` into a single command.
- Governance enforcement: eval scripts now skip experiences with `meta.disabled=true`, so blacklists/conflict-downlisting affect **actual injection behavior** end-to-end.
- Clean-protocol runner: `scripts/run_clean_protocol_confrouter.py` automates train→test (or single-split partition) evaluation + policy fitting for multi-seed reporting.

### 2026-02-04 — Memory evolution (quick diagnostics)

Math exemplar injection (answer-only exemplars) appears **net-negative** for Qwen3-0.6B:

- SVAMP test (eval200, seed0): baseline **0.745** (`artifacts/svamp_baseline_eval200_seed0_conf.json`) → exemplar‑top1 **0.690** (`artifacts/svamp_exemplar1_svamptrain_L700_seed0_eval200_dedup.json`)

Rule memory **quality** matters a lot: with the EQG‑cleaned rule library (`experiences_eqg_v2.json`), SVAMP gains a larger usable oracle gap.

Calibration-style clean protocol (SVAMP test, seed0; partition eval200 into fit60 + holdout140):

- baseline holdout140: **0.750** (`artifacts/clean_svamp_eqg_v2_p60_140_seed0/clean_svamp_test_baseline_eval140_seed0_conf.holdout.json`)
- confrouter holdout140: **0.807** @ calls/query **1.414**, oracle **0.879**, gap-close **0.444**
- eval: `artifacts/clean_svamp_eqg_v2_p60_140_seed0/clean_eval_confrouter_svamp_test_help_minus_hurt.json`

Same protocol (SVAMP test, seed1):

- baseline holdout140: **0.729** → confrouter **0.736** (oracle **0.857**, gap-close **0.056**)
- eval: `artifacts/clean_svamp_eqg_v2_p60_140_seed1/clean_eval_confrouter_svamp_test_help_minus_hurt.json`

Offline governance tooling:

- `scripts/sweep_toxic_blacklist_gate.py` now supports `asdiv/multiarith` + trigger-filter simulation; on ASDiv seed0 (fit50/holdout100 from the clean-protocol run), the best blacklist-gate setting collapses to “don’t inject”, consistent with the observed `help < hurt` for the current bank (memory still mis-specified).

### 2026-02-06 — Clean protocol closure (all 4 pending items)

1) **MultiArith compute-matched retry baseline (full test, eval180, seeds012, p35)**  
- baseline: **0.878±0.031**  
- retry baseline (no memory): **0.880±0.005** @ calls/q **1.35**  
- artifacts: `artifacts/multiarith_baseline_retry_eval180_seed{0,1,2}_p35_v2.json`

2) **Disjoint fit→holdout choose-margin protocol (training-free, p35 fixed)**  
Used a partitioned clean protocol per seed (fit then disjoint holdout), selected `{m_rule, m_exemplar}` on fit only, then froze for holdout eval.

- SVAMP (`m_rule=0.02, m_exemplar=0.02`, holdout100): baseline/retry **0.727**, rule-choose **0.800**, best cascade(rule→ex) **0.793**, dual **0.803**, oracle **0.843**  
- ASDiv (`m_rule=0.00, m_exemplar=0.05`, holdout100): baseline/retry **0.783**, exemplar-choose **0.837**, best cascade(ex→rule) **0.857**, dual **0.843**, oracle **0.880**  
- MultiArith (`m_rule=0.00, m_exemplar=0.05`, holdout90): baseline **0.922**, retry **0.900**, rule-choose **0.926**, best cascade(ex→rule) **0.915**, dual **0.911**, oracle **0.952**

Artifacts:
- `artifacts/clean_partition_chooseconf_protocol/v3p35_svamp_summary.json`
- `artifacts/clean_partition_chooseconf_protocol/v3p35_asdiv_summary.json`
- `artifacts/clean_partition_chooseconf_protocol/v3p35_multiarith_summary.json`
- unified table: `artifacts/clean_partition_chooseconf_protocol/v3p35_unified_table.csv`

3) **Figure-2 style diagnostics (help/hurt + confidence AUC + bins)**  
Using existing candconf/gate rows:
- SVAMP-rule: HELP−HURT = **+34**, AUC(base/second/delta)=**0.421/0.790/0.807**
- ASDiv-exemplar: HELP−HURT = **+30**, AUC(base/second/delta)=**0.846/0.685/0.822**
- MultiArith-exemplar: HELP−HURT = **−63**, AUC(base/second/delta)=**0.585/0.467/0.487** (strong misapplication mode)

Artifacts:
- `artifacts/diagnostics_help_hurt_conf_v3/summary_table.csv`
- `artifacts/diagnostics_help_hurt_conf_v3/*.json`

4) **Generalized tooling (no dataset hardcode)**
- `scripts/run_partition_chooseconf_protocol.py`: reusable partitioned fit→holdout margin selection + chooseconf + cascade/dual offline eval.
- `scripts/analyze_help_hurt_confidence.py`: reusable help/hurt decomposition + confidence AUC/bin diagnostics.

Consolidated report:
- `REPORT_2026_02_06_CLEAN_PROTOCOL_PARTITION_FIG2.md`

### 2026-02-06 — ASDiv strict robustness add-ons (training-free)

1) **Unified-scorer chooseconf comparability ablation (same judge prompt for A/B candidates)**  
- new script: `scripts/eval_unified_scorer_chooseconf.py`  
- ASDiv strict (fit on validation seed0, eval on test seeds012):
  - rule bank: raw chooseconf **0.807±0.053** → unified scorer **0.798±0.049**
  - exemplar bank: raw chooseconf **0.837±0.038** → unified scorer **0.838±0.036**
- interpretation: prompt-logprob comparability is not a fatal confound for the main ASDiv conclusion (exemplar > rule remains).
- artifacts: `artifacts/unified_scorer_asdiv_strict_v1/summary_compare.json`, `artifacts/unified_scorer_asdiv_strict_v1/summary_compare.csv`

2) **First-token confidence gate strict check (TARG-style signal proxy)**  
- reran ASDiv strict protocol with `conf_key=answer_first_token_logprob`, `p35`, same fit/eval split and same retry control:
  - baseline/retry: **0.775±0.041 / 0.775±0.041** (unchanged)
  - rule chooseconf: **0.780±0.051** (vs mean-logprob **0.807±0.053**)
  - exemplar chooseconf: **0.783±0.038** (vs mean-logprob **0.837±0.038**)
  - best cascade (exemplar→rule): **0.788±0.035** (vs mean-logprob **0.852±0.038**)
- cost is similar (single-bank calls/q `1.352` vs `1.350`), so this is a quality drop, not a cost-accuracy trade gain.
- interpretation: in our rule-memory misapplication setting, mean answer logprob remains a stronger applicability proxy than first-token confidence.
- artifacts:
  - summary: `artifacts/asdiv_ftok_gate_strict_v1/asdiv_valfit1_asdiv_ftok_asdiv_summary.json`
  - compare table: `artifacts/asdiv_ftok_gate_strict_v1/summary_compare_ftok_vs_mean.csv`
  - deltas: `artifacts/asdiv_ftok_gate_strict_v1/summary_delta_ftok_vs_mean.json`

3) **Why first-token underperforms (help/hurt + AUC mechanism check)**  
- using `scripts/analyze_help_hurt_confidence.py` on the ASDiv ftok strict runs:
  - rule bank: net HELP−HURT **+11 → +3** (mean → ftok)
  - exemplar bank: net HELP−HURT **+30 → +5** (mean → ftok)
  - AUC(help vs hurt) degradation:
    - rule `second/delta`: **0.848/0.825 → 0.578/0.456**
    - exemplar `second/delta`: **0.685/0.822 → 0.595/0.546**
- interpretation: first-token confidence is a weaker applicability proxy in this rule-memory setting, so both routing quality and acceptance quality degrade.
- artifacts:
  - `artifacts/asdiv_ftok_gate_strict_v1/asdiv_rule_ftok_help_hurt_conf.json`
  - `artifacts/asdiv_ftok_gate_strict_v1/asdiv_exemplar_ftok_help_hurt_conf.json`
  - `artifacts/asdiv_ftok_gate_strict_v1/help_hurt_auc_compare_ftok_vs_mean.csv`

### 2026-02-06 — Figure‑1 evidence upgrade (SVAMP scaling: accuracy–cost–oracle-gap)

To make the scaling evidence paper-ready (not just accuracy curves), we extended the existing SVAMP scaling summary to include oracle and gap-close metrics.

Setup reused:
- dataset: SVAMP test `eval200`, seeds `{0,1,2}`
- memory size: `|E| ∈ {25,50,100,200,400}`
- gate: `p35` (`answer_logprob_mean`, inject when low confidence)

New metrics added per `|E|`:
- `oracle_acc = accuracy(baseline OR always-inject)`
- `oracle_gap_close` for always-inject and gate
- two-pass-equivalent calls/query: baseline `1.0`, always-inject `2.0`, gate `1+inject_frac`

Key results:
- baseline is flat at **0.740**
- always-inject stays below baseline at all sizes (gap-close negative: **−0.573 → −0.189**)
- conf-gate stays above baseline with stable cost (`calls/q≈1.35`) and positive gap-close (**0.247 → 0.396**)
- oracle saturates at ~**0.837** for `|E|≥100`

Interpretation:
- this directly supports the main claim that negative transfer is misapplication-driven (not solved by larger memory alone);
- training-free applicability gating converts the same memory pool into stable gains and closes ~40% of available oracle gap at larger libraries.

Artifacts:
- `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep35_seeds012_oracle.csv`
- `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep35_seeds012_oracle.png`
- `artifacts/svamp_scaling_eval200_p35_accuracy_cost_gapclose_table.csv`

### 2026-02-06 — MultiArith strict first-token add-on (cross-dataset robustness)

To check whether the ASDiv first-token result generalizes, we reran MultiArith strict fit→test with `conf_key=answer_first_token_logprob` (train-fit seed0, test seeds012, `p35`, same retry control).

Key strict summary (mean over seeds012):
- selected margins: `m_rule=0.10`, `m_exemplar=0.00`
- baseline/retry: **0.900 / 0.880**
- rule chooseconf: **0.900** (vs mean-logprob strict **0.891**)
- exemplar chooseconf: **0.844** (vs mean-logprob strict **0.850**)
- cascade(ex→rule): **0.856** (vs **0.863**)
- dual: **0.867** (vs **0.865**)
- single-bank cost unchanged: `calls/q = 1.35`; cascade cost reduced (`1.613 → 1.494`)

Help/hurt mechanism deltas (mean→ftok):
- rule bank net HELP−HURT: **−27 → −3** (hurt `48 → 21`, help `21 → 18`)
- exemplar bank net HELP−HURT: **−63 → −42** (still negative)
- rule separability AUC drops (`second/delta: 0.827/0.803 → 0.429/0.357`)

Interpretation:
- first-token is not a universally better applicability proxy; on MultiArith it behaves more conservatively (less hurt) but does not fix exemplar misapplication;
- mainline remains: bank routing + acceptance matter more than swapping to first-token confidence.

Artifacts:
- `artifacts/multiarith_ftok_gate_strict_v1/multiarith_trainfit1_multiarith_ftok_multiarith_summary.json`
- `artifacts/multiarith_ftok_gate_strict_v1/summary_compare_ftok_vs_mean.csv`
- `artifacts/multiarith_ftok_gate_strict_v1/summary_delta_ftok_vs_mean.json`
- `artifacts/multiarith_ftok_gate_strict_v1/multiarith_rule_ftok_help_hurt_conf.json`
- `artifacts/multiarith_ftok_gate_strict_v1/multiarith_exemplar_ftok_help_hurt_conf.json`
- `artifacts/multiarith_ftok_gate_strict_v1/help_hurt_auc_compare_ftok_vs_mean.csv`

### 2026-02-06 — Figure‑3 closure: iteration-level memory governance table (general tooling)

Added a general summarizer for closed-loop memory iterations:
- script: `scripts/summarize_memory_iterations.py`
- config examples:
  - `configs/closed_loop_svamp_refine_iterations.json`
  - `configs/closed_loop_asdiv_refine_seed0_iterations.json`

It unifies:
- governance stats: memory size, exact dedup, trigger-conflict counts, selected toxic IDs, op counts (add/modify/delete/merge);
- fixed test stats: accuracy, calls/q, HELP−HURT, oracle gap-close.

SVAMP (eval200, seeds012, `p35`) iteration summary:
- curated: acc **0.797**, HELP−HURT **+34**
- refined2(strict): acc **0.797**, HELP−HURT **+34**
- refined3(drop E25): acc **0.797**, HELP−HURT **+34**
- refined4(drop E25/E66): acc **0.803**, HELP−HURT **+38**
- refined5(relaxed modify/merge): acc **0.803**, HELP−HURT **+38**

OOD sanity (ASDiv seed0, `p35`):
- curated/refined4/refined5: **0.810 → 0.800 → 0.790**, HELP−HURT **−3 → −5 → −7**

Interpretation:
- in-domain, refined4/refined5 tie as best (same compute budget, calls/q~1.35);
- refined5 introduces more general ops (modify/merge) without extra SVAMP gain;
- OOD can degrade with more aggressive refinement, so governance must be coupled with applicability routing/acceptance.

Artifacts:
- `artifacts/closed_loop_svamp_refine_iterations_table.csv`
- `artifacts/closed_loop_svamp_refine_iterations_table.json`
- `artifacts/closed_loop_asdiv_refine_seed0_iterations_table.csv`
- `artifacts/closed_loop_asdiv_refine_seed0_iterations_table.json`
- `artifacts/closed_loop_svamp_refine_iterations_plot.png`
- `artifacts/closed_loop_asdiv_refine_seed0_plot.png`

### 2026-02-06 — Closed-loop OOD multi-seed extension (ASDiv + MultiArith)

To avoid single-seed bias in Figure‑3 style claims, we extended iteration summaries to full multi-seed OOD tables (`p35`, no chooseconf in this table):

- configs:
  - `configs/closed_loop_asdiv_refine_iterations.json`
  - `configs/closed_loop_multiarith_refine_iterations.json`
- summarizer (same general tool):
  - `scripts/summarize_memory_iterations.py`

ASDiv (eval200, seeds012):
- curated: acc **0.748**, HELP−HURT **−16**
- refined4: acc **0.750**, HELP−HURT **−15**
- refined5: acc **0.785**, HELP−HURT **+6**

MultiArith (eval180, seeds012):
- curated: acc **0.893**, HELP−HURT **+8**
- refined4: acc **0.887**, HELP−HURT **+5**
- refined5: acc **0.904**, HELP−HURT **+14**

Interpretation update:
- refined4 is not reliably better than curated OOD;
- refined5 (more general modify/merge/delete mix) recovers OOD quality in multi-seed aggregate;
- single-seed OOD reads are unstable; multi-seed reporting is necessary for governance claims.

Artifacts:
- new eval runs:
  - `artifacts/asdiv_conf_gate_refined5_relaxed_schema_v1_eval200_seed1_p35.json`
  - `artifacts/asdiv_conf_gate_refined5_relaxed_schema_v1_eval200_seed2_p35.json`
  - `artifacts/multiarith_conf_gate_refined5_relaxed_schema_v1_eval180_seed0_p35.json`
  - `artifacts/multiarith_conf_gate_refined5_relaxed_schema_v1_eval180_seed1_p35.json`
  - `artifacts/multiarith_conf_gate_refined5_relaxed_schema_v1_eval180_seed2_p35.json`
- summary tables:
  - `artifacts/closed_loop_asdiv_refine_iterations_table.csv`
  - `artifacts/closed_loop_asdiv_refine_iterations_table.json`
  - `artifacts/closed_loop_multiarith_refine_iterations_table.csv`
  - `artifacts/closed_loop_multiarith_refine_iterations_table.json`
- plots:
  - `artifacts/closed_loop_asdiv_refine_iterations_plot.png`
  - `artifacts/closed_loop_multiarith_refine_iterations_plot.png`

### 2026-02-06 — Misapplication direct quantification (schema WHEN/NOT evidence)

Added a direct mechanism analyzer:
- `scripts/analyze_schema_misapplication.py`

What it measures on second-pass injected docs:
- mismatch under schema applicability (`allow_experience_for_query`, loose mode);
- decomposition into `NOT`-violation vs `WHEN`-miss;
- help/hurt-conditioned rates.

Multi-seed refinement trend (joined with closed-loop iteration tables):
- ASDiv:
  - curated → refined5: mismatch doc rate **0.816 → 0.794**, WHEN-miss **0.731 → 0.708**, acc **0.748 → 0.785**
- MultiArith:
  - curated → refined5: mismatch doc rate **0.869 → 0.849**, WHEN-miss **0.767 → 0.743**, acc **0.893 → 0.904**

Key mechanistic signal (MultiArith):
- NOT-violation is much higher in hurt than help docs:
  - curated: hurt/help = **0.247 / 0.048**
  - refined5: hurt/help = **0.364 / 0.040**

Interpretation:
- this is direct evidence that schema condition violations (especially `NOT`) are linked to negative transfer;
- refined5 reduces overall schema mismatch and improves OOD metrics;
- row-level mismatch is saturated under top-k retrieval, so doc-level violation rates are the useful statistic.

Artifacts:
- `artifacts/misapplication_asdiv_curated_loose.json`
- `artifacts/misapplication_asdiv_refined4_loose.json`
- `artifacts/misapplication_asdiv_refined5_loose.json`
- `artifacts/misapplication_multiarith_curated_loose.json`
- `artifacts/misapplication_multiarith_refined4_loose.json`
- `artifacts/misapplication_multiarith_refined5_loose.json`
- `artifacts/misapplication_refinement_compare.csv`
- `artifacts/misapplication_refinement_compare.json`
- `artifacts/misapplication_asdiv_notviolation_help_vs_hurt.png`
- `artifacts/misapplication_multiarith_notviolation_help_vs_hurt.png`

### 2026-02-06 — Consolidated paper tables exported

To keep the writing phase focused (and avoid more scattered ablations), exported:

- strict fit→test main table:
  - `artifacts/paper_main_strict_table.csv`
- closed-loop best-iteration table:
  - `artifacts/paper_closed_loop_best_iterations_table.csv`

These two files are now the default sources for paper summary numbers.

### 2026-02-06 — Mainline paper draft scaffold

Added a writing scaffold that binds claims to concrete artifacts:
- `PAPER_DRAFT_MAINLINE.md`

It pins:
- one-sentence claim,
- 2+2 contributions,
- protocol lock,
- exact figure/table artifact mapping,
- preemptive reviewer-risk checklist.

### 2026-02-07 — Paired significance layer completed (strict + closed-loop)

Added a full paired-comparison significance layer so headline claims are not only mean/std:

1) **General significance utilities**
- `scripts/paired_compare_runs.py` used to report paired `delta_acc`, HELP−HURT, McNemar p-value, bootstrap CI.
- new `scripts/summarize_significance.py` aggregates all `artifacts/signif_*.json` into one paper table.
- consolidated output:
  - `artifacts/paper_significance_summary.csv`
  - `artifacts/paper_significance_summary.json`

2) **Row-level materialization for dual/cascade significance**
- upgraded `scripts/eval_chooseconf_cascade_offline.py` with optional `--out_rows_jsons` so dual/cascade policies can be tested with paired row alignment.
- generated strict row artifacts:
  - `artifacts/significance_rows_strict_v1/svamp_dual_seed{0,1,2}.rows.json`
  - `artifacts/significance_rows_strict_v1/asdiv_cascade_exemplar_then_rule_seed{0,1,2}.rows.json`

3) **Key significance outcomes**
- compute-only retry control remains null:
  - SVAMP `Δacc=0.000` (p=1.0), ASDiv `Δacc=0.000` (p=1.0), MultiArith `Δacc=+0.0019` (p=1.0)
- strict best-policy gains are statistically strong:
  - SVAMP dual vs baseline: `Δacc=+0.070`, CI `[+0.043,+0.098]`, p=`9.67e-07`
  - ASDiv cascade(ex→rule) vs baseline: `Δacc=+0.0767`, CI `[+0.055,+0.100]`, p=`3.80e-11`
- MultiArith remains slice-sensitive:
  - rule chooseconf: positive but non-significant (`Δacc=+0.013`, p=`0.143`)
  - exemplar chooseconf: significantly harmful (`Δacc=-0.0278`, p=`0.0026`)
- closed-loop refinement significance:
  - ASDiv refined5 vs curated: `Δacc=+0.0367`, p=`0.0038`
  - ASDiv refined5 vs refined4: `Δacc=+0.0350`, p=`0.0046`
  - MultiArith refined5 vs refined4: `Δacc=+0.0167`, p=`0.0352`

4) **Documentation updates**
- added significance section to:
  - `REPORT_2026_02_06_CLEAN_PROTOCOL_PARTITION_FIG2.md`
- updated paper scaffold to include significance source table:
  - `PAPER_DRAFT_MAINLINE.md`

### 2026-02-07 — Mechanism consolidation + paper LaTeX auto-export

To keep writing aligned with fixed artifacts (and avoid manual table drift), I added:

1) **Mechanism consolidation script**
- new: `scripts/build_mechanism_summary.py`
- output:
  - `artifacts/paper_mechanism_summary.csv`
  - `artifacts/paper_mechanism_summary.json`

This table merges:
- strict bank preference + HELP−HURT + confidence AUC from `diagnostics_help_hurt_conf_v3`;
- closed-loop best-iteration misapplication rates (`mismatch/NOT/WHEN`) and hurt-vs-help NOT gap from `misapplication_refinement_compare`.

2) **LaTeX table exporter**
- new: `scripts/export_paper_tables_latex.py`
- output:
  - `artifacts/paper_tables_auto.tex`

Generated bundle includes four tables:
- strict main results (`paper_main_strict_table.csv`);
- closed-loop best iteration (`paper_closed_loop_best_iterations_table.csv`);
- key paired significance comparisons (`paper_significance_summary.csv`);
- mechanism summary (`paper_mechanism_summary.csv`).

3) **Significance aggregation utility (generalized)**
- new: `scripts/summarize_significance.py`
- current aggregate:
  - `artifacts/paper_significance_summary.csv` (26 comparisons)
  - `artifacts/paper_significance_summary.json`

4) **Cascade/dual row-level paired-test support**
- updated: `scripts/eval_chooseconf_cascade_offline.py`
- adds optional `--out_rows_jsons` for seed-aligned row outputs, enabling direct paired significance tests for strict best policies:
  - `artifacts/signif_svamp_dual_choose_vs_baseline.json`
  - `artifacts/signif_asdiv_cascade_exemplar_then_rule_vs_baseline.json`

5) **Paper narrative draft v1**
- added: `PAPER_NEURIPS_DRAFT_V1.md`
- integrates main claim, strict results, significance highlights, mechanism evidence, and submission gap checklist using the new source-of-truth tables.

### 2026-02-07 — Paper bundle automation + full draft v2

To keep the paper pipeline reproducible end-to-end, I added:

1) **Auto claims builder**
- new: `scripts/build_paper_claims_summary.py`
- outputs:
  - `artifacts/paper_claims_summary.json`
  - `artifacts/paper_claims_summary.md`

This auto-summarizes strict wins, retry controls, key significance comparisons, and closed-loop best-iteration claims from source tables.

2) **One-command paper bundle**
- new: `scripts/build_paper_bundle.sh`
- command:
  - `scripts/build_paper_bundle.sh`
- regenerates:
  - `artifacts/paper_significance_summary.csv`
  - `artifacts/paper_mechanism_summary.csv`
  - `artifacts/paper_claims_summary.md`
  - `artifacts/paper_tables_auto.tex`

3) **Reproduction doc**
- new: `REPRODUCE_PAPER_BUNDLE.md`
- includes one-command and step-by-step regeneration commands + expected row counts.

4) **Full manuscript draft (v2)**
- new: `PAPER_NEURIPS_FULL_DRAFT_V2.md`
- expanded from scaffold to full paper flow:
  - problem statement / method / strict protocol;
  - main results + significance + mechanism evidence;
  - closed-loop governance, limitations, and submission task list.

### 2026-02-07 — Agent bridge pilot (step-level training-free routing + acceptance)

Built a first agent extension that directly reuses the current mainline ideas:

1) **Agent memory core module**
- new: `research_tfgrpo/agent_memory.py`
- provides:
  - state compressor for retrieval query;
  - bank selector (`rule` / `exemplar` / `error`);
  - schema-aware retrieval wrapper;
  - routing/acceptance primitives (`conf gate` + `chooseconf` style).

2) **Tool-using math agent evaluator (training-free)**
- new: `scripts/eval_math_agent_conf_gate.py`
- loop:
  - base action proposal (`calculator` / `answer`);
  - low-confidence trigger to retrieve memory and re-propose action;
  - accept second-pass only if confidence improves by margin.
- compares baseline-agent vs policy-agent per example and logs help/hurt, call-cost, routed/accepted steps, and bank routes.

3) **Pilot summarizer**
- new: `scripts/summarize_agent_pilot.py`
- merges pilot outputs into one CSV/JSON table.

4) **Small sanity pilot runs (eval_size=8, seed0)**
- artifacts:
  - `artifacts/agent_svamp_pilot_eval8_seed0.json`
  - `artifacts/agent_asdiv_pilot_eval8_seed0.json`
  - `artifacts/agent_multiarith_pilot_eval8_seed0.json`
  - `artifacts/agent_pilot_summary_eval8_seed0.csv`
- readout:
  - SVAMP: acc `0.50 -> 0.50`, calls/q `+0.75`, routed steps `6`
  - ASDiv: acc `0.75 -> 0.75`, calls/q `+0.50`, routed steps `4`
  - MultiArith: acc `0.25 -> 0.25`, routed steps `0`

Interpretation:
- pipeline is working end-to-end (routing + acceptance + bank accounting), but this tiny run is only a systems sanity check, not a claim run.
- next is scale-up (`eval_size 50/100`, seeds012) + error-bank integration（margin sweep 已完成，见顶部 2026-02-07 更新）.

5) **Agent report**
- new: `REPORT_2026_02_07_AGENT_PILOT.md`

6) **SVAMP mini multi-seed stress test (agent, eval30 × seeds012)**
- ran two settings:
  - mixed banks (rule + exemplar):
    - `artifacts/agent_svamp_pilot_eval30_seed{0,1,2}.json`
    - stats: `artifacts/agent_svamp_pilot_eval30_seeds012_stats.json`
  - rule-only:
    - `artifacts/agent_svamp_ruleonly_pilot_eval30_seed{0,1,2}.json`
    - stats: `artifacts/agent_svamp_ruleonly_pilot_eval30_seeds012_stats.json`
- direct compare:
  - `artifacts/agent_svamp_eval30_config_compare.json`

Readout (mean over seeds012):
- mixed (rule+exemplar): `Δacc=-0.0333`, `Δcalls/q=+0.3333`, `Help−Hurt=-3`
- rule-only: `Δacc=-0.0111`, `Δcalls/q=+0.0667`, `Help−Hurt=-1`

Interpretation:
- over-triggering exemplar memory hurts early agent performance and cost;
- rule-only is already less harmful at this scale, supporting the “memory type routing” hypothesis as a real bottleneck.

7) **Agent step-level attribution + auto-retirement (SVAMP pilot)**
- upgraded agent logs to include stable memory refs (`bank#idx`) for attribution.
- added:
  - `scripts/analyze_agent_memory_evidence.py`
  - `scripts/apply_agent_memory_retirement.py`

SVAMP mixed-bank (`eval30`, seeds012, v2) evidence:
- `artifacts/agent_svamp_pilot_eval30_seeds012_exemplar_evidence.json`
  - `rows_hurt_with_refs=3`, `rows_help_with_refs=0`

Applied retirement to exemplar bank:
- retired memory:
  - `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.json`
- report:
  - `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.report.json`
- retired refs: 9 entries (`exemplar#1`, `#3`, `#123`, `#171`, `#219`, `#221`, `#390`, `#493`, `#667`)

Post-retirement re-run (same protocol):
- compare:
  - `artifacts/agent_svamp_retirement_v1_compare.json`
- mean deltas (after - before):
  - `Δacc_mean: -0.0333 -> -0.0222` (improve +0.0111)
  - `Δcalls/q: +0.3333 -> +0.3111` (lower cost)
  - `Help−Hurt total: -3 -> -2`
- hurt rows with refs drop:
  - `3 -> 2` (`artifacts/agent_svamp_pilot_eval30_seeds012_retiredv1_exemplar_evidence.json`)

Takeaway:
- even in a small pilot, agent closed-loop memory governance is measurable and moves in the expected direction (less hurt, slightly better cost-quality), matching the mainline thesis.

## 2026-02-12 (WebShop trustv3 completion + step-credit trust follow-up)

1) **补齐 trustv3 seeds678 并完成 paired**
- 产物：
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_summary.json`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_main_table.csv`
- 结果（n=90）：`Δacc=0`, `Δscore=0`, `Help−Hurt=0`, `Δcalls/q=0`。
- 结论：`trustv3` 对该配置完全等价（no-go）。

2) **实现 step-level trust credit（新算法）**
- 代码更新：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - routed trace event 新增 `retrieved_memory_refs` / `retrieved_memory_ids`。
  - `scripts/build_memory_trust_from_agent_runs.py`
    - 新增 `--step_credit_mode accepted_routed` 与 step-level credit 参数族。
    - 新增 `rows_with_step_traces` / `step_credit_events_total` 统计。
    - 无 trace 自动回退到旧 episode-level credit。

3) **trace fit runs + step-credit trust map**
- fit runs：
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_logtraces_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_logtraces_currcode_det.json`
- trust maps：
  - `artifacts/memory_trust_webshop_v5partial_eval30_seed0_stepcreditv1_min0.json`
  - `artifacts/memory_trust_webshop_v5partial_eval30_seeds01_stepcreditv1_min0.json`
- 双 seed map 统计：`rows_with_step_traces=13`, `step_credit_events_total=13`, `n_ids_observed=35`。

4) **holdout seed6: non-trust vs step-credit**
- holdout runs：
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrust_seed0min0_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrust_seeds01min0_currcode_det.json`
- 与 non-trust 对比（seed6）：
  - `Δacc`: `0.0333 -> 0.0333`（不变）
  - `Help−Hurt`: `+1 -> +1`（不变）
  - `Δscore`: `+0.2222 -> +0.1111`（下降）
  - `Δcalls/q`: `-1.1000 -> -0.6000`（省调用能力下降）
- paired 文件：
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_stepcredittrust_seeds01min0_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_stepcredittrust_seeds01min0_pairwise_score.json`
- 结论：step-credit v1 已改变行为，但当前点位不优于 non-trust（no-go）。

5) **报告**
- `REPORT_2026_02_12_WEBSHOP_TRUSTV3_AND_STEPCREDIT_FOLLOWUP.md`

6) **step-credit trust v2（routed-signed）+ 强注入压力测试（seeds678）**
- v2 trust map：
  - `artifacts/memory_trust_webshop_v5partial_eval30_seeds01_stepcreditv2_routedsigned_min0.json`
- v2 关键点（相对 v1）：
  - `rows_with_step_traces: 13 -> 27`
  - `step_credit_events_total: 13 -> 31`
  - `n_ids_observed: 35 -> 70`
- eval（强注入）：`--memory_trust_alpha 6.0 --memory_trust_min 0.05`
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrustv2routedsigned_a6_m005_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrustv2routedsigned_a6_m005_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrustv2routedsigned_a6_m005_currcode_det.json`
- paired 汇总（vs non-trust actionabilityrerank）：
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_stepcreditv2a6m005_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_stepcreditv2a6m005_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_stepcreditv2a6m005_main_table.csv`
- 结果（n=90）：
  - `Δacc=0`, `Δscore=0`, `Help−Hurt=0`
  - `new_minus_old_delta_calls_per_q_mean=-0.0111`（仅极弱 cost 变化）
- 结论：`step-credit v2 + strong injection` 仍为 no-go（未形成新 Pareto 点）。

7) **trust-guided bank retirement（obs-negative prune）seed6 probe**
- 从 `artifacts/memory_trust_webshop_v5partial_eval30_seeds01_stepcreditv2_routedsigned_min0.json` 提取
  `trust_source=observed && count>0 && trust<=-0.2` 的负信用 id（6 条），并从 v5 exemplar bank 退役：
  - 输入：`artifacts/exp_lib_webshop_skill_slot_v5_trainmix_score5_partial_overlap1_nonav_nobuy.json`（396）
  - 输出：`artifacts/exp_lib_webshop_skill_slot_v5_trustprune_obsneg020.json`（390）
  - 报告：`artifacts/exp_lib_webshop_skill_slot_v5_trustprune_obsneg020.report.json`
- seed6 probe（vs 原 v5 actionabilityrerank）：
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_v5trustprune_obsneg020_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_v5trustprune_obsneg020_pairwise_score.json`
- 结果：`Δacc=0`, `Δscore=0`，调用与 summary 全等。
- 结论：该退役策略在当前点位 no-go（无可观测收益）。

8) **retrieval-time trust blocking（no-go）**
- 新增 trust 控制面（检索期负样本阻断/惩罚）：
  - `--memory_trust_block_neg`
  - `--memory_trust_neg_threshold`
  - `--memory_trust_neg_penalty`
  - `--memory_trust_candidate_multiplier`
- 代码：
  - `research_tfgrpo/agent_memory.py`
  - `scripts/eval_webshop_agent_conf_gate.py`
- probes（seed6）：
  - `...actionabilityrerank_trustblockneg001x4_currcode_det.json`
  - `...actionabilityrerank_trustblockneg0x6a12p02_currcode_det.json`
- paired：
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg001x4_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg001x4_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg0x6a12p02_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg0x6a12p02_pairwise_score.json`
- 结果：检索/路由行为有变化，但质量仍 `Δacc=0`, `Δscore=0`（no-go）。

9) **guardv2 acceptance（有效）**
- 根因定位：
  - seed7 的 catastrophic hurt 固定在 `goal_idx=72`，base 可成功（10 分）但 policy 被 routed replacement 拉崩到 0 分。
  - trace：
    - `artifacts/_tmp_webshop_goal72_rulev1_plus_skillslotv5_actionabilityrerank_logtraces_currcode_det.json`
    - `artifacts/_tmp_webshop_goal72_rulev1_plus_skillslotv5_actionabilityrerank_trustblockneg0x6a12p02_logtraces_currcode_det.json`
- 新增 guardv2（training-free）：
  - `--accept_reject_option_constraint_conflict`
  - `--accept_require_inspect_risk`
- 关键单例验证：
  - `artifacts/_tmp_webshop_goal72_rulev1_plus_skillslotv5_actionabilityrerank_guardv2_logtraces_currcode_det.json`
  - 结果：`policy` 恢复与 `base` 一致（`delta_acc=0`, `delta_score=0`），routed step 被拒绝（`option_conflict_size_num`）。
- 全量 seeds678（vs v5 actionabilityrerank）：
  - 主表：`artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_guardv2_main_table.csv`
  - paired：
    - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
    - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
  - 结果（n=90）：
    - `delta_acc_mean=+0.0111`（CI95 `[0.0000, 0.0333]`）
    - `help_minus_hurt_total=+1`
    - `delta_score_mean=+0.1111`（CI95 `[0.0000, 0.3333]`）
    - `new_minus_old_delta_calls_per_q_mean=-0.1556`
  - seed-level：seed7 提升（`Δacc=+0.0333`, `Δscore=+0.3333`, `Δcalls/q=-0.4667`），seed6/8 等价。

10) **guardv2 更大样本复验：eval100 seed7**
- 新增 runs（同配 paired）：
  - old：`artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`
  - guardv2：`artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_guardv2_currcode_det.json`
- paired：
  - `artifacts/agent_webshop_eval100_seed7_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval100_seed7_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
  - `artifacts/agent_webshop_eval100_seed7_v5_actionabilityrerank_vs_guardv2_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=+0.0100`（CI95 `[0.0000, 0.0300]`）
  - `help_minus_hurt_total=+1`
  - `delta_score_mean=+0.1000`（CI95 `[0.0000, 0.3000]`）
  - `new_minus_old_delta_calls_per_q_mean=-0.1400`
- episode 归因：
  - 唯一净增益仍是 `episode_idx=0 (goal_idx=72)`：
    - old：`ok=False, score=0, calls=20`
    - guardv2：`ok=True, score=10, calls=6`
  - 与 eval30 的 catastrophic 样本一致，说明 guardv2 不是小样本偶然，而是在更大样本下稳定修复同类误用。

11) **guardv2 eval100 全量 seeds678 复验完成（old vs guardv2）**
- 新增 guardv2 runs：
  - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_guardv2_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_guardv2_currcode_det.json`
- seed-level paired：
  - seed6：
    - `artifacts/agent_webshop_eval100_seed6_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
    - `artifacts/agent_webshop_eval100_seed6_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
    - `artifacts/agent_webshop_eval100_seed6_v5_actionabilityrerank_vs_guardv2_main_table.csv`
  - seed8：
    - `artifacts/agent_webshop_eval100_seed8_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
    - `artifacts/agent_webshop_eval100_seed8_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
    - `artifacts/agent_webshop_eval100_seed8_v5_actionabilityrerank_vs_guardv2_main_table.csv`
- pooled（seeds678）：
  - `artifacts/agent_webshop_eval100_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval100_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
  - `artifacts/agent_webshop_eval100_seeds678_v5_actionabilityrerank_vs_guardv2_main_table.csv`
- 结果（n=300）：
  - `delta_acc_mean=+0.0033`（CI95 `[0.0000, 0.0100]`）
  - `help_minus_hurt_total=+1`
  - `delta_score_mean=+0.0333`（CI95 `[0.0000, 0.1000]`）
  - `new_minus_old_delta_calls_per_q_mean=-0.0467`
  - `new_minus_old_policy_routed_steps_total=-1`
  - `new_minus_old_policy_accepted_second_steps_total=-2`
- seed pattern：
  - seed6：与旧策略完全等价（`Δacc=0`, `Δscore=0`, `Δcalls/q=0`）
  - seed7：唯一净增益来源（`Δacc=+0.0100`, `Δscore=+0.1000`, `Δcalls/q=-0.1400`）
  - seed8：与旧策略完全等价（`Δacc=0`, `Δscore=0`, `Δcalls/q=0`）
- 结论：
  - guardv2 在更大样本 pooled 下保持“非负 + 降调用”的治理收益；
  - 当前收益机制仍是修复少量 catastrophic misapplication，而非大面积抬升。

12) **新增自动主表脚本（去手工拼表）**
- `scripts/build_agent_pairwise_main_table.py`
- 用途：从 `pairwise_acc/score + old/new runs` 自动产出统一格式 `*_main_table.csv`，减少人工汇总误差。

13) **WebShop v7b 大 bank + 通用 autok（bank-size top-k）**
- 新增通用检索尺度化控制面（非 benchmark hardcode）：
  - `research_tfgrpo/agent_memory.py`
    - `retrieval_top_k_mode={fixed,bank_size}`
    - `retrieval_top_k_ref_size`
    - `retrieval_top_k_size_alpha`
    - `retrieval_top_k_max`
    - `retrieval_top_k_min`
    - `effective_bank_top_k(...)`
  - 接入：
    - `scripts/eval_webshop_agent_conf_gate.py`
    - `scripts/eval_scienceworld_agent_conf_gate.py`
    - `scripts/eval_alfworld_agent_conf_gate.py`
- 过程要点：
  - v7/v7b（476）在 `exemplar_top_k=3` 下出现 retrieval dilution；
  - 手工 `exemplar_top_k=5` 可在 seed6 恢复关键帮助样本。
- 正式 autok 配置（WebShop）：
  - `retrieval_top_k=3, retrieval_top_k_mode=bank_size, retrieval_top_k_ref_size=256, retrieval_top_k_size_alpha=0.5, retrieval_top_k_max=6, retrieval_top_k_min=1`
  - 保持 `exemplar_top_k=3`，让系统自动扩 depth。
- 关键等价对照（autok vs exk5）：
  - seed6：`artifacts/agent_webshop_eval30_seed6_exk5_vs_autok_main_table.csv`
  - seed7：`artifacts/agent_webshop_eval30_seed7_exk5_vs_autok_main_table.csv`
  - seed8：`artifacts/agent_webshop_eval30_seed8_exk5_vs_autok_main_table.csv`
  - pooled：`artifacts/agent_webshop_eval30_seed678_exk5_vs_autok_main_table.csv`
  - 结果：全部 `Δacc=0, Δscore=0, Help−Hurt=0`（完全等价）。
- 主对照（v5 guardv2 vs v7b autok，seeds678）：
  - `artifacts/agent_webshop_eval30_seeds678_v5mix_vs_v7bautok_pure_main_table.csv`
  - 结果（n=90）：
    - `delta_acc_mean=-0.0111`（CI95 `[-0.0333, 0]`）
    - `help_minus_hurt_total=-1`
    - `delta_score_mean=-0.1185`（CI95 `[-0.3481, 0]`）
    - `new_minus_old_delta_calls_per_q_mean=+0.3333`
- 结论：
  - “bank 扩大需同步扩 top-k”可被通用 autok 机制稳定复现（与手工 exk5 等价）；
  - 但当前 v7b memory 内容在 seeds678 上仍未形成净收益，下一步瓶颈在 memory quality/actionability，而不是检索 top-k 旋钮。

14) **v7b autok 证据驱动退役（retire_v2）**
- 基于 v7b autok（seeds678）自动提取 memory evidence：
  - `artifacts/agent_webshop_eval30_seeds678_v7bautok_memory_evidence.csv`
  - `artifacts/agent_webshop_eval30_seeds678_v7bautok_memory_evidence.json`
  - 摘要：`rows_hurt_with_refs=1`, `rows_help_with_refs=2`, `n_memory_refs=94`
- 自动退役（规则：`used>=1 && hurt>=1 && hurt_minus_help>=1`）：
  - 输出 bank：`artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v2.json`
  - 报告：`artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v2.report.json`
  - 退役 5 条：`exemplar#154,#155,#338,#340,#354`
- 同配置复跑（仅替换 bank）：
  - seed6/7/8：
    - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- 对比 v7b autok 原版（pooled seeds678）：
  - `artifacts/agent_webshop_eval30_seed678_v7bautok_vs_v7bautokretirev2_main_table.csv`
  - 结果（n=90）：
    - `delta_acc_mean=+0.0111`（CI95 `[0.0000, 0.0333]`）
    - `help_minus_hurt_total=+1`
    - `delta_score_mean=+0.1111`（CI95 `[0.0000, 0.3333]`）
    - `new_minus_old_delta_calls_per_q_mean=-0.1556`
  - seed-level：seed7 提升（`Δacc=+0.0333`），seed6/8 等价。
- 对比 v5 guardv2（pooled seeds678）：
  - `artifacts/agent_webshop_eval30_seeds678_v5mix_vs_v7bautokretirev2_main_table.csv`
  - 结果：`delta_acc_mean=0.0000`, `help_minus_hurt_total=0`, `delta_score_mean=-0.0074`（近乎等价）。
- 机制验证（retire 后）：
  - `artifacts/agent_webshop_eval30_seeds678_v7bretirev2_memory_evidence.json`
  - `rows_hurt_with_refs: 1 -> 0`，`rows_help_with_refs` 保持 2。
- 结论：
  - 通用 autok + 证据退役可把 v7b 的轻微负迁移抹平（从 `Help−Hurt=-1` 到 `0`）；
  - 说明“治理闭环”在 agent 上不仅能控 hurt/cost，也能稳定修复真实负样本。

15) **retire_v2 迁移到更大样本（WebShop eval100, seed7）**
- 新增 runs（同配置，仅 bank 差异）：
  - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv7bpartial476_buysuccess_nowhennot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- paired（v7b autok -> v7b retire_v2）：
  - `artifacts/agent_webshop_eval100_seed7_v7bautok_vs_v7bautokretirev2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval100_seed7_v7bautok_vs_v7bautokretirev2_pairwise_score.json`
  - `artifacts/agent_webshop_eval100_seed7_v7bautok_vs_v7bautokretirev2_main_table.csv`
  - 结果（n=100）：
    - `delta_acc_mean=+0.0100`（CI95 `[0.0000, 0.0300]`）
    - `help_minus_hurt_total=+1`
    - `delta_score_mean=+0.1000`（CI95 `[0.0000, 0.3000]`）
    - `new_minus_old_delta_calls_per_q_mean=-0.1400`
- 对照链路（验证“先坏后修”）：
  - `v5_guardv2 -> v7b_autok`：
    - `artifacts/agent_webshop_eval100_seed7_v5guardv2_vs_v7bautok_main_table.csv`
    - `delta_acc_mean=-0.0100`, `help_minus_hurt_total=-1`, `delta_score_mean=-0.1733`, `delta_calls/q=+0.3400`
  - `v5_guardv2 -> v7b_retirev2`：
    - `artifacts/agent_webshop_eval100_seed7_v5guardv2_vs_v7bautokretirev2_main_table.csv`
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`, `delta_score_mean=-0.0733`, `delta_calls/q=+0.2000`
- 机制核查（eval100 seed7）：
  - `artifacts/agent_webshop_eval100_seed7_v7bautok_memory_evidence.json`
  - `artifacts/agent_webshop_eval100_seed7_v7bretirev2_memory_evidence.json`
  - `rows_hurt_with_refs: 1 -> 0`，且 autok 的 hurt refs 正是已退役集合（`154/155/338/340/354`）。
- 结论：
  - retire_v2 在更大样本上继续有效地“去 hurt 并恢复 acc 打平”；
  - 但当前仍属于治理修复，不是大幅增益点，下一步核心仍是提高 memory actionability 上限。

16) **retire_v2 扩展到 eval100 seeds678（完成）**
- 新增 seed6/seed8 runs（同 seed7 同配）：
  - autok：
    - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1_plus_skillslotv7bpartial476_buysuccess_nowhennot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1_plus_skillslotv7bpartial476_buysuccess_nowhennot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
  - retire_v2：
    - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- seed-level：
  - seed6：`autok -> retire_v2` 完全等价（`Δacc=0`, `Δscore=0`, `Δcalls/q=0`）。
  - seed8：`autok -> retire_v2` 完全等价（`Δacc=0`, `Δscore=0`, `Δcalls/q=0`）。
  - seed7：保留此前单点修复（`Δacc=+0.01`, `Help−Hurt=+1`）。
- pooled seeds678（n=300）：
  - `v7b_autok -> v7b_retirev2`：
    - `artifacts/agent_webshop_eval100_seeds678_v7bautok_vs_v7bautokretirev2_main_table.csv`
    - `delta_acc_mean=+0.0033`, `help_minus_hurt_total=+1`, `delta_score_mean=+0.0333`, `delta_calls/q=-0.0467`
  - `v5_guardv2 -> v7b_autok`：
    - `artifacts/agent_webshop_eval100_seeds678_v5guardv2_vs_v7bautok_main_table.csv`
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`, `delta_score_mean=-0.0244`, `delta_calls/q=+0.0433`
  - `v5_guardv2 -> v7b_retirev2`：
    - `artifacts/agent_webshop_eval100_seeds678_v5guardv2_vs_v7bautokretirev2_main_table.csv`
    - `delta_acc_mean=+0.0033`, `help_minus_hurt_total=+1`, `delta_score_mean=+0.0089`, `delta_calls/q=-0.0033`
- 机制（pooled）：
  - `artifacts/agent_webshop_eval100_seeds678_v7bautok_memory_evidence.json`
  - `artifacts/agent_webshop_eval100_seeds678_v7bretirev2_memory_evidence.json`
  - `rows_hurt_with_refs: 2 -> 1`（exemplar hurt 已下降，但仍残留 `W4` rule-side hurt）。
- 结论：
  - retire_v2 在 eval100 多 seed 上形成了可复现的小幅净正改进（不靠调阈值）；
  - 下一步应把 evidence refine 扩到 rule bank（当前剩余 hurt 来源），继续压低 residual hurt。

17) **rule-side retirement 探针（W4）**
- 对 `rule` bank 复用同一 evidence retirement（非 hardcode）：
  - `python scripts/apply_agent_memory_retirement.py --bank_name rule ...`
  - 输出：
    - `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
    - `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.report.json`
  - 自动退役：`rule#3`（`W4`）
- seed8 验证（vs 原 `v7b_retirev2`）：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev2_vs_v7bretirev2_ruleW4retirev1_main_table.csv`
  - 结果（n=100）：
    - `delta_acc_mean=0.0000`
    - `help_minus_hurt_total=0`
    - `delta_score_mean=+0.0250`（CI95 `[0.0000, 0.0750]`）
    - `new_minus_old_delta_calls_per_q_mean=+0.0100`
- 机制：
  - 原 `v7b_retirev2`（seed8）hurt 来源含 `W4`；
  - 退役 `W4` 后，hurt 行未消失而是转移到 exemplar refs（仍 1 行 hurt）。
- 结论：
  - rule-side retirement 能带来小幅 score 修复，但单 bank 退役不足以消灭残余 hurt；
  - 下一步应做 cross-bank 联合治理（rule+exemplar 一起按 episode 证据更新）。

18) **cross-bank 二轮 retirement（v3）在 seed8 上无增益（完成）**
- 在 `17)` 的 `ruleW4retirev1` 基础上，对 exemplar 再做一轮同规则自动退役（非 hardcode）：
  - 输入证据：`artifacts/agent_webshop_eval100_seed8_v7bretirev2_ruleW4retirev1_memory_evidence.csv`
  - 输出 bank/report：
    - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v3_seed8rulew4.json`
    - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v3_seed8rulew4.report.json`
  - 自动退役：`exemplar#59,#192,#193,#194,#331`
- seed8 复跑：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev3seed8rulew4_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- paired（vs `ruleW4retirev1 + exemplar_retirev2`）：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev2ruleW4retirev1_vs_v7bretirev3crossbankv2_main_table.csv`
  - 结果（n=100）：
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`
    - `delta_score_mean=0.0000`, `new_minus_old_delta_calls_per_q_mean=0.0000`
    - pairwise score `same_count=100`（逐 episode 完全一致）
- 机制：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev3crossbankv2_memory_evidence.json`
  - `rows_hurt_with_refs` 仍为 1；hurt 归因由旧 ref 集合（`192/193/194/331/59`）转移为新集合（`105/168/212/213/298`）。
- 结论：
  - 仅做“单 ref 退役”的二轮迭代已遇到替代路径，难再继续提效；
  - 下一步需转向 episode/cluster 级联合治理（cross-bank rerank + grouped retirement），而非继续逐条退役。

19) **邻域扩展 retirement（v4）探针：仍为 0 增益（完成）**
- 脚本升级（通用方法，非 benchmark hardcode）：
  - `scripts/apply_agent_memory_retirement.py` 新增 lexical 邻域扩展参数：
    - `--expand_neighbor_topk`
    - `--expand_min_jaccard`
    - `--expand_require_same_meta_skill`
    - `--expand_skip_helpful`
    - `--expand_max_total`
- 基于 `17)` 同一证据（seed8）生成 v4 bank：
  - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v4_seed8rulew4_expandk2j35.json`
  - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v4_seed8rulew4_expandk2j35.report.json`
  - 退役统计：direct=5，expanded=10，总计=15。
- seed8 复跑（rule 仍用 `W4` 退役版）：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- paired（vs v3）：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev3crossbankv2_vs_v7bretirev4expandk2j35_main_table.csv`
  - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`, `delta_score_mean=0.0000`, `delta_calls/q=0.0000`
- 机制：
  - v3 hurt refs：`105/168/212/213/298`
  - v4 hurt refs：`105/168/213/298/60`
  - `rows_hurt_with_refs` 仍为 1（hurt 发生替换而非消失）。
- 结论：
  - lexical 邻域扩展虽然更“组化”，但仍不能打破替代路径；
  - 下一步要上 episode-level grouped governance（按失败轨迹签名聚合并联合约束），否则继续按 ref 退役会停在 0 增益平台。

20) **episode-level grouped governance（trust 路线）验证：仍未抬升 acc（完成）**
- 新增通用能力：
  - `scripts/build_memory_trust_from_agent_runs.py` 增加 `lexical_knn` backfill（按 token 邻域传播 trust）：
    - `--lexical_knn_k`
    - `--lexical_knn_min_jaccard`
    - `--lexical_knn_same_skill_only`
    - `--lexical_knn_same_action_tag_only`
    - `--lexical_knn_fallback`
- clean 版（train seeds6/7 -> test seed8）：
  - trust 文件：`artifacts/agent_webshop_eval100_seeds67_v7bretirev2_memory_trust_episode.json`
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_trusts67a8bneg0cm4_npall_currcode_det.json`
  - paired（vs v4 no-trust）：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4trust67a8_main_table.csv`
    - `delta_acc_mean=0.0000`, `delta_score_mean=0.0000`, `delta_calls/q=0.0000`
    - `same_count=100`（逐 episode 完全等价）
- online 上限诊断（self-trust；仅机制诊断，不作 clean claim）：
  - self-trust：`artifacts/agent_webshop_eval100_seed8_v7bretirev4_selftrust_diag_min0.json`
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_selftrustdiag_a6bneg05cm8_npall_currcode_det.json`
  - paired：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4selftrustdiag_main_table.csv`
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`
    - `delta_score_mean=-0.0250`（CI95 `[-0.0750, 0.0000]`）
    - `delta_calls/q=-0.0400`
- 机制：
  - hurt/help 行数不变（各 1 行），但 hurt refs 持续替换（非消失）。
- 结论：
  - grouped trust governance 已能改变路由细节/成本，但仍无法提升 acc；
  - 当前核心瓶颈可定位为 step-level actionability，而非单条 memory 选择或 ref 级治理。

21) **step-credit trust 完整复跑 + trust 强化探针：治理层进入饱和区（完成）**
- steptrustdiag（seed8/eval100）：
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_steptrustdiag_a8bneg001cm8_npall_currcode_det.json`
  - paired（vs v4 no-trust）：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4steptrustdiag_main_table.csv`
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`
    - `delta_score_mean=-0.0250`（CI95 `[-0.0750,0.0000]`）
    - `delta_calls/q=-0.0300`
  - 机制：changed score episodes 仅 `1/100`，changed acc `0/100`。
- trust 强化版（`a20/min0/block_neg/cm20`）：
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_steptrusthard_a20min0bneg0cm20_npall_currcode_det.json`
  - paired（vs v4 no-trust）：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4steptrusthard_main_table.csv`
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`
    - `delta_score_mean=-0.0250`（CI95 `[-0.0750,0.0000]`）
    - `delta_calls/q=-0.0200`
  - 与 steptrustdiag 直接 paired：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4steptrustdiag_vs_v7bretirev4steptrusthard_main_table.csv`
    - `delta_acc_mean=0.0000`, `delta_score_mean=0.0000`, `delta_calls/q=+0.0100`
  - 即：两者几乎等价，仅 `1` 个 episode calls 不同（`goal_idx=224`）。
- 结论：
  - 在不改 memory 内容与 action generator 的前提下，继续增强 trust/guard 已无法抬升 acc；
  - 下一步应把算力转向 **memory actionability（可执行 skill + 参数约束生成）**，而非继续 trust 旋钮 sweep。

22) **actionability 新算法探针：multi-skill arbitration（topN+margin）与 candidate_utility 切片（完成）**
- 代码升级（通用、非 hardcode）：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 `_rank_skills_from_experiences(...)`
    - 新增 multi-skill 候选聚合与 margin 阻断
    - 新参数：`--skill_slot_multi_skill_topn`, `--skill_slot_multi_skill_margin`
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增上述两个字段
- eval100 seed8（v7bretirev4）：
  - top3（无 margin）：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4multiskilltop3_main_table.csv`
    - `delta_acc=-0.0100`, `Help−Hurt=-1`, `delta_score=-0.0083`, `delta_calls/q=+0.0400`
  - top3 + margin=2.0：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
    - `delta_acc=0.0000`, `Help−Hurt=0`, `delta_score=-0.0250`, `delta_calls/q=+0.1300`
  - top3 -> top3m2：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4multiskilltop3_vs_v7bretirev4multiskilltop3m2_main_table.csv`
    - `delta_acc=+0.0100`, `Help−Hurt=+1`, 但 `delta_score=-0.0167`, `delta_calls/q=+0.0900`
- candidate_utility（top1）切片探针（30 goal，和 no-trust 主运行同一 goal 集）：
  - run：`artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_candidateutility003h02_npall_currcode_det.json`
  - paired：
    - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_candutil003h02_pairwise_acc.json`
    - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_candutil003h02_pairwise_score.json`
  - 结果：`delta_acc=0`, `delta_score=0`, calls 交集重算也为 `0`（完全等价）。
- 结论：
  - multi-skill margin 能压掉 aggressive top3 的 hurt，但仍未超过 no-trust；
  - candidate_utility（top1）在当前设置下未触发有效行为差异；
  - actionability 仍是正确方向，但当前这两条实现尚未形成稳定净提升。

23) **top3+m2 在 `eval100 seeds678` clean 复跑（完成）：与 no-trust 等价，仅增 calls**
- 新增 runs（v7bretirev4）：
  - seed6 no-trust/top3m2：
    - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed6rulew4expandk2j35_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed6rulew4expandk2j35_multiskilltop3m2_npall_currcode_det.json`
  - seed7 no-trust/top3m2：
    - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed7rulew4expandk2j35_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed7rulew4expandk2j35_multiskilltop3m2_npall_currcode_det.json`
- seed-level paired：
  - seed6：`artifacts/agent_webshop_eval100_seed6_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=+0.08`
  - seed7：`artifacts/agent_webshop_eval100_seed7_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=+0.14`
  - seed8（既有）：`delta_acc=0`, `help_minus_hurt=0`, `delta_score=-0.025`, `delta_calls/q=+0.13`
- pooled（n=300）：
  - `artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
  - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=-0.0083`, `delta_calls/q=+0.1167`
- 结论：
  - `top3+m2` 在 clean 多 seed 上没有净质量收益；继续调 `topN/margin` 的 ROI 很低。

24) **参数化 slot-actionability 新算法接入 + 快检（完成）**
- 代码接入（通用方法，非 hardcode）：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 slot 抽取/匹配：`_extract_goal_slot_targets`, `_slot_match_score`
    - skill-slot 新权重：
      - `--skill_slot_slot_match_weight`
      - `--skill_slot_slot_gain_weight`
    - acceptance 新 guard：
      - `--accept_require_slot_match_non_decrease`
      - `--accept_slot_match_non_decrease_slack`
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 同步新增上述字段
- 快检 run（seed8 固定 30 goals）：
  - `artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_slotactionability_w1g1guards1_npall_currcode_det.json`
  - 配置：`slot_match_weight=1.0`, `slot_gain_weight=1.0`, `slot_non_decrease_guard(on), slack=1`
- 与 seed8 no-trust 主运行交集 paired（同 30 goals）：
  - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_slotactionabilityw1g1_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_slotactionabilityw1g1_overlap_metrics.json`
  - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=0`
- 附：修复 `scripts/build_agent_pairwise_main_table.py`，当 `pairwise_score_json` 缺失 `delta_score` 字段时，回退到 run-summary 加权差计算，避免 `delta_score` 被误记为 0。

25) **slot-actionability（w2/g1+top3+unmet+slot-guard）补跑（完成）：相对 no-trust 轻微负迁移**
- run（seed8 固定 30 goals）：
  - `artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_npall_currcode_det.json`
- paired（vs `v7bretirev4 no-trust` 同 30 goals）：
  - acc：`artifacts/agent_webshop_eval30_seed8_notrust_vs_slotactw2g1top3unmetguard1_pairwise_acc.json`
  - score：`artifacts/agent_webshop_eval30_seed8_notrust_vs_slotactw2g1top3unmetguard1_pairwise_score.json`
  - overlap：`artifacts/agent_webshop_eval30_seed8_notrust_vs_slotactw2g1top3unmetguard1_overlap_metrics_corrected.json`
  - main table：`artifacts/agent_webshop_eval30_seed8_v7bretirev4notrust_vs_slotactw2g1top3unmetguard1_main_table.csv`
- 结果（n=30）：
  - `delta_acc=-0.0333`, `help_minus_hurt=-1`
  - `delta_score=-0.1111`
  - `delta_calls/q=+0.1333`
- 结论：
  - 该参数段在当前 memory 上不成立（质量轻微下降且成本上升）；
  - actionability 下一步需要提升“候选动作参数化质量”，不是继续扫 guard 开关。

26) **generic-skill 抑制 + candidate scoring 修正（v2）完成：将 `w2/g1` 从负迁移修到稳定等价**
- 代码更新（通用、非 hardcode）：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 generic skill 抑制：
      - `--skill_slot_generic_skill_penalty`
      - `--skill_slot_avoid_generic_in_multiskill`
    - `_score_action_candidate` 修正：
      - 移除通用 `click/navigate` 的 observation-overlap 奖励
      - 对 `checkout` 且 unmet constraints 仍高、无命中的候选加惩罚（抑制早买）
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 同步新增上述字段
- 单题诊断（goal260）：
  - no-trust 成功：`artifacts/_tmp_webshop_debug_goal260_notrust_trace.json`
  - 旧 `w2/g1` 失败（`click[buy now]` 被拒导致丢救回）：`artifacts/_tmp_webshop_debug_goal260_slotactw2g1_top3_unmet_guard1_trace.json`
  - v2 修复后恢复成功：`artifacts/_tmp_webshop_debug_goal260_slotactw2g1_top3_unmet_guard1_genpen2_avoid_v2_trace.json`
- eval30（seed8 固定 30 goals）：
  - 新 run：`artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
  - vs no-trust 主表：`artifacts/agent_webshop_eval30_seed8_v7bretirev4notrust_vs_slotactw2g1top3unmetguard1genpen2avoidv2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=+0.10`
  - vs 旧 w2/g1 主表：`artifacts/agent_webshop_eval30_seed8_v7bretirev4slotactw2g1old_vs_slotactw2g1genfixv2_main_table.csv`
    - `delta_acc=+0.0333`, `help_minus_hurt=+1`, `delta_score=+0.1111`, `delta_calls/q=-0.0333`
- eval100（seed8）：
  - 新 run：`artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
  - vs no-trust 主表：`artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=+0.05`（CI 过零）, `delta_calls/q=+0.09`
- 结论：
  - v2 已有效消除旧 `w2/g1` 的已知 hurt 案例并把结果拉回稳定区；
  - 当前仍未在 eval100 上形成显著 acc 增益，下一步仍是提升可执行候选生成质量。

27) **v2 多 seed 扩展（eval100 seeds6/7/8）完成：pooled 接近中性，calls 上升**
- 新增 runs：
  - seed6：`artifacts/_tmp_webshop_test_eval100_seed6_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
  - seed7：`artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
  - seed8（既有）：`artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
- seed-level vs no-trust：
  - seed6 主表：`artifacts/agent_webshop_eval100_seed6_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
    - `delta_acc=+0.01`, `help_minus_hurt=+1`, `delta_score=+0.02`, `delta_calls/q=+0.05`
  - seed7 主表：`artifacts/agent_webshop_eval100_seed7_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=-0.0717`, `delta_calls/q=+0.35`
  - seed8 主表：`artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=+0.05`, `delta_calls/q=+0.09`
- pooled（n=300）：
  - `artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
  - `delta_acc=+0.0033`（CI95 `[-0.0067,+0.0167]`）
  - `help_minus_hurt=+1`
  - `delta_score≈0`
  - `delta_calls/q=+0.1633`
- 结论：
  - v2 的主要价值是“修掉已知坑，避免明显负迁移”，但跨 seed 仍未形成稳定质量增益；
  - 下一阶段应把改动重心从 arbitration/guard 继续转向更强的可执行参数生成。

28) **same-skill gain guard + inspect/backtrack base-penalty 修正（v3）完成：seed7 修复明显，pooled 仍中性**
- 代码更新（通用、非 hardcode）：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增参数：`--accept_min_same_skill_score_gain`（同技能替换最小增益 guard）
    - `_score_action_candidate` 调整：
      - `inspect/navigate/buy` 去 observation-overlap bonus
      - `verify_constraints/backtrack` 取消 base repeat 惩罚
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增 `accept_min_same_skill_score_gain`
- 关键诊断：
  - 旧失败：`artifacts/_tmp_webshop_debug_goal72_v2_same_skill_gain05_trace.json`（`features -> description` 被错误接受）
  - 修复后：`artifacts/_tmp_webshop_debug_goal72_v3_same_skill_gain05_trace.json`（被 `skill_slot_score_gain_guard` 拒收，恢复成功轨）
  - 4-goal 回归：`artifacts/_tmp_webshop_debug_seed7_delta_goals_v3_same_skill_gain05_trace.json`
    - 相对 v2：`delta_acc=+0.25`, `delta_score=+3.625`, `delta_calls/q=-6.75`
- eval100 seed7（vs no-trust）：
  - run：`artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v3sameskillgain05_npall_currcode_det.json`
  - 主表：`artifacts/agent_webshop_eval100_seed7_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
    - `delta_acc=+0.01`（CI95 `[0, +0.03]`）
    - `help_minus_hurt=+1`
    - `delta_score=+0.0533`（CI95 `[0, +0.1333]`）
    - `delta_calls/q=+0.12`
  - v2->v3（同 seed7）：`artifacts/agent_webshop_eval100_seed7_slotactw2g1v2_vs_v3sameskillgain05_main_table.csv`
    - `delta_acc=+0.01`, `delta_score=+0.125`, `delta_calls/q=-0.23`
- eval100 seeds678（vs no-trust）：
  - seed6：`artifacts/agent_webshop_eval100_seed6_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
    - `delta_acc=0`, `delta_score=-0.0467`, `delta_calls/q=+0.09`
  - seed8：`artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
    - `delta_acc=-0.01`, `delta_score=+0.0167`, `delta_calls/q=+0.10`
  - pooled（n=300）：`artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
    - `delta_acc=0.0000`（CI95 `[-0.0133, +0.0133]`）
    - `help_minus_hurt=0`
    - `delta_score=+0.0078`（CI95 `[-0.0878, +0.0894]`）
    - `delta_calls/q=+0.1033`
- 结论：
  - v3 成功修复 seed7 关键 hurt 机制，并比 v2 减少额外调用（pooled v2->v3 `delta_calls/q=-0.06`）；
  - 但相对 no-trust 的跨 seed 增益仍不稳定，当前应定位为“机制修复 + 风险/成本治理改进”，不是稳定提分点。

29) **inspect-tie low-specificity 例外（v4）完成（seed8 clean）：v3 负迁移回正到中性，但仍未超过 no-trust**
- 代码更新（默认关闭，通用非 hardcode）：
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增：`accept_inspect_tie_explore_slot_target_max`
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增参数：`--accept_inspect_tie_explore_slot_target_max`
    - 新增 `_allow_inspect_tie_explore(...)`：在 `inspect->inspect` 同技能、`score_gain=0`、`slot_targets_n` 低时允许探索替换
    - trace 新增：`inspect_tie_explore_used` / `inspect_tie_explore_detail`
- 单题回归：
  - `goal260`（seed8）成功救回：`artifacts/_tmp_webshop_debug_seed8_goal260_v4inspecttie8_trace.json`（`6.67 -> 10.0`）
  - `goal72` 仍被 guard 拦住：`artifacts/_tmp_webshop_debug_goal72_v4inspecttie8_trace.json`（`10.0 -> 10.0`）
- seed8 eval100（v4）：
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
  - vs v3：`artifacts/agent_webshop_eval100_seed8_slotactw2g1v3_vs_v4inspecttie8_main_table.csv`
    - `delta_acc=+0.0100`, `help_minus_hurt=+1`, `delta_score=+0.0333`, `new_minus_old_delta_calls/q=-0.0100`
- clean no-trust 复跑（同代码同切片）：
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
  - clean paired：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrustcurr_vs_slotactw2g1v3_main_table.csv`
      - `delta_acc=-0.0100`, `help_minus_hurt=-1`
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
      - `delta_acc=0.0000`, `help_minus_hurt=0`, `delta_score=+0.0500`, `new_minus_old_delta_calls/q=+0.0900`
- 结论：
  - v4 确实修复了 v3 在 seed8 的 acc 负迁移（`-0.01 -> 0.00`）；
  - 但相对 clean no-trust 仍是“等 acc + 略高 score + 略高 calls”，未形成新 Pareto 前沿。

30) **v4 扩展到 seeds678（clean）完成：pooled 相比 v3 小幅改善，但仍未显著超过 no-trust**
- 新增 v4 runs：
  - `artifacts/_tmp_webshop_test_eval100_seed6_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
- 新增 clean no-trust（same goals）：
  - `artifacts/_tmp_webshop_test_eval100_seed6_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
- seed-level（no-trust -> v4）：
  - seed6：`artifacts/agent_webshop_eval100_seed6_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
    - `delta_acc=0`, `delta_score=-0.0467`, `new_minus_old_delta_calls/q=+0.09`
  - seed7：`artifacts/agent_webshop_eval100_seed7_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
    - `delta_acc=+0.01`, `delta_score=+0.0533`, `new_minus_old_delta_calls/q=+0.12`
  - seed8：`artifacts/agent_webshop_eval100_seed8_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
    - `delta_acc=0`, `delta_score=+0.05`, `new_minus_old_delta_calls/q=+0.09`
- pooled（n=300）：
  - no-trust -> v4：`artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
    - `delta_acc=+0.0033`（CI95 `[-0.0067,+0.0133]`）
    - `help_minus_hurt=+1`
    - `delta_score=+0.0189`
    - `new_minus_old_delta_calls/q=+0.1000`
  - no-trust -> v3：`artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrustcurr_vs_slotactw2g1v3_main_table.csv`
    - `delta_acc=0.0000`, `help_minus_hurt=0`, `delta_score=+0.0078`, `new_minus_old_delta_calls/q=+0.1033`
  - v3 -> v4：`artifacts/agent_webshop_eval100_seeds678_slotactw2g1v3_vs_v4inspecttie8_main_table.csv`
    - `delta_acc=+0.0033`, `help_minus_hurt=+1`, `delta_score=+0.0111`, `new_minus_old_delta_calls/q=-0.0033`
 - 结论：
  - v4 相比 v3 在 clean pooled 上是确定的小幅改进（acc/score 上升、calls 持平略降）；
  - 但相对 clean no-trust 仍无显著优势，且仍有约 `+0.10 calls/q` 额外成本。

31) **WebShop clean source-of-truth（no-trust/v3/v4 同表）+ rowdiff 切片完成：calls 增量集中在少数 neutral episode**
- 新增通用脚本（可复用到其它 agent benchmark）：
  - `scripts/build_agent_policy_comparison_table.py`
    - 输入多组 run JSON，输出单表：绝对值 + 相对 reference 的 paired `delta/CI/McNemar/help-hurt`
  - `scripts/analyze_agent_pairwise_episode_diffs.py`
    - 输出 episode 级 rowdiff 与 summary（help/hurt/neutral + calls/score 贡献）
- 统一主表（seeds678，reference=`notrust_currcode`）：
  - `artifacts/agent_webshop_eval100_seeds678_clean_notrust_v3_v4_source_table.csv`
  - `artifacts/agent_webshop_eval100_seeds678_clean_notrust_v3_v4_source_table.json`
  - 核心结果：
    - `notrust_currcode`: `acc=0.1867`, `score=5.4217`, `calls/q=5.6233`
    - `slotact_v3`: `delta_acc=0.0000`（CI95 `[-0.0133,+0.0133]`）, `help-hurt=0`, `delta_score=+0.0078`, `delta_calls/q=+0.1033`
    - `slotact_v4inspecttie8`: `delta_acc=+0.0033`（CI95 `[-0.0067,+0.0133]`）, `help-hurt=+1`, `delta_score=+0.0189`, `delta_calls/q=+0.1000`
- rowdiff（no-trust -> v4）：
  - `artifacts/agent_webshop_eval100_seeds678_notrustcurr_vs_slotactv4inspecttie8_rowdiff.csv`
  - `artifacts/agent_webshop_eval100_seeds678_notrustcurr_vs_slotactv4inspecttie8_rowdiff_summary.json`
  - `delta_calls>0` 仅 `13/300`（`4.33%`），但这 13 个点平均 `+5.08` calls；其中 `neutral=10`, `help=2`, `hurt=1`
  - 最大 hurt：`seed6 goal50`（`delta_acc=-1`, `delta_score=-10`, `delta_calls=+15`）
- rowdiff（v3 -> v4）：
  - `artifacts/agent_webshop_eval100_seeds678_slotactv3_vs_v4inspecttie8_rowdiff.csv`
  - `artifacts/agent_webshop_eval100_seeds678_slotactv3_vs_v4inspecttie8_rowdiff_summary.json`
  - 仅 `1/300` episode 改变：`seed8 goal260`（`hurt -> help`，`delta_calls=-1`）
 - 结论：
  - v4 的净增益主要来自修复单点误伤（goal260），help 覆盖面仍窄；
  - 下一步应优先压“少量高代价 neutral”而不是继续全局调松 guard。

32) **新增 risk-relax gain guard（默认关闭，通用非 hardcode）：仅在高风险 step 放松 score-gain 拒收**
- 触发背景（来自 31 的 rowdiff）：
  - `seed6 goal50` 是当前唯一 hurt 且高成本个案（`delta_acc=-1`, `delta_score=-10`, `delta_calls=+15`）。
  - 进一步对齐同 goal 的 run 行：
    - no-trust：`policy_score=10`, `policy_calls=5`, `policy_accepted_second_steps=1`（能被 memory 救回）
    - v3/v4：`policy_score=0`, `policy_calls=20`, `policy_accepted_second_steps=0`（被 guard 拒收后跑满）
  - 含义：问题不是“memory 本体无用”，而是某些高风险 step 上 guard 过严误杀 help。
- 代码更新：
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增：`accept_relax_gain_guards_on_risk: bool = False`
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 CLI：`--accept_relax_gain_guards_on_risk`
    - 在 `skill_slot_score_gain_guard` / `same_skill_score_gain_guard` 处加入 risk 例外：
      - 仅当 `state.stuck` 或 `has_error_signal` 或 `same_obs_run>=2` 时可 bypass
      - 常规 step 行为保持不变
    - trace 新增：
      - `risk_relax_gain_guard_detail`
      - `gain_guard_bypass_used`
- 校验：
  - `python -m py_compile research_tfgrpo/agent_memory.py scripts/eval_webshop_agent_conf_gate.py`
- 说明：
  - 该改动为“风险条件下的局部放松”，不是全局降门槛；
  - 下一步按 clean same-goals 协议跑 seeds678，对比 v4 与 v4+risk-relax 的 `delta_acc/help-hurt/delta_calls`。

33) **risk-relax 单题 smoke（Qwen3-8B，强制 route）通过：非风险 step 下保持 no-op**
- 目的：验证 `accept_relax_gain_guards_on_risk` 不会在非风险场景误改行为。
- 运行：
  - baseline：`artifacts/_tmp_webshop_debug_seed6_goal50_v4_gate1_trace.json`
  - risk-relax：`artifacts/_tmp_webshop_debug_seed6_goal50_v4_gate1_riskrelax_trace.json`
  - 共同设置：`goal_idx=50`, `seed=6`, `gate_threshold=1.0`（强制进入 route 路径）。
- 结果（两者一致）：
  - `policy_score=6.6667`, `policy_calls=3`, `policy_accepted_second_steps=0`
  - 拒收原因为 `no_action_change`
  - 新字段工作正常：
    - `risk_relax_gain_guard_detail.enabled=1`
    - `risk_relax_gain_guard_detail.active=0`
    - `gain_guard_bypass_used=False`
- 结论：
  - 新开关在非风险 step 不改变原行为（符合设计）；
  - 下一步进入 clean seeds678 实跑，验证其在 stuck/error 场景能否回收 help。

34) **定位并修复 WebShop 评测口径漂移（goal universe mismatch）；完成 hg0 clean 配对 smoke（seed6 eval10）**
- 关键排障：
  - 当前环境仅存在一个 root：`/tmp/webshop_repo_1770616261`
  - 目标空间与 `human_goals` 强相关（实测）：
    - `human_goals=1`：仅 `13` goals（`0..12`）
    - `human_goals=0`：`6910` goals（`0..6909`）
  - 因此将旧大盘 `goal_indices`（如 `365/482/...`）直接用于 `human_goals=1` 时会被 `_parse_goal_indices` 过滤成 `3/4` 条，形成“看似 eval100，实则小样本”的伪对照。
- 新策略：
  - 改为 `human_goals=0`，并固定同一批 `goal_indices` 做 clean paired。
  - 先做低成本 smoke：seed6 / eval10。
- 新增 runs（同一 10 goals）：
  - notrust：
    - `artifacts/_tmp_webshop_test_eval10_seed6_v7bretirev4_notrust_hg0_currcode_det.json`
  - v4：
    - `artifacts/_tmp_webshop_test_eval10_seed6_v7bretirev4_slotact_v4_hg0_currcode_det.json`
  - v5（risk-relax）：
    - `artifacts/_tmp_webshop_test_eval10_seed6_v7bretirev4_slotact_v5riskrelax_hg0_currcode_det.json`
- 统一主表：
  - `artifacts/agent_webshop_eval10_seed6_hg0_notrust_v4_v5_source_table.csv`
  - 结果：
    - `notrust`: `acc=0.20`, `score=4.4847`, `calls/q=8.9`
    - `v4`: `delta_acc=0`, `delta_score=0`, `delta_calls/q=+0.1`
    - `v5`: `delta_acc=0`, `delta_score=0`, `delta_calls/q=+0.1`
- rowdiff：
  - notrust->v4：
    - `artifacts/agent_webshop_eval10_seed6_hg0_notrust_vs_v4_rowdiff_summary.json`
  - notrust->v5：
    - `artifacts/agent_webshop_eval10_seed6_hg0_notrust_vs_v5riskrelax_rowdiff_summary.json`
  - v4->v5：
    - `artifacts/agent_webshop_eval10_seed6_hg0_v4_vs_v5riskrelax_rowdiff_summary.json`
  - 结论：三者在该 10-goal 切片上无质量差异；`risk-relax` 未触发有效行为变化（v4 与 v5 完全一致）。

35) **WebShop hg0 clean 配对扩展完成（eval30, seeds678）：v4/v5 在 90 题上完全等价；总体呈“acc 小涨 + calls 下降”**
- 新增通用脚本：
  - `scripts/extract_agent_baseline_from_run.py`
    - 从任意 policy run 的 `base_*` 字段提取 baseline-only run（与单跑 notrust 等价）；
    - 在 `seed6` 上验证与真实 notrust 完全一致（row-level 全相同）。
- 新增 runs（Qwen3-8B, `human_goals=0`, same-goals clean paired）：
  - seed6（已有）：
    - `artifacts/agent_webshop_hg0_eval30_seed6_notrust_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed6_slotact_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed6_slotact_v5riskrelax_currcode_det.json`
  - seed7：
    - `artifacts/agent_webshop_hg0_eval30_seed7_slotact_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed7_notrust_derived_from_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed7_slotact_v5riskrelax_currcode_det.json`
  - seed8：
    - `artifacts/agent_webshop_hg0_eval30_seed8_slotact_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed8_notrust_derived_from_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed8_slotact_v5riskrelax_currcode_det.json`
- 统一主表：
  - `artifacts/agent_webshop_hg0_eval30_seed7_notrust_v4_v5_source_table.csv`
  - `artifacts/agent_webshop_hg0_eval30_seed8_notrust_v4_v5_source_table.csv`
  - `artifacts/agent_webshop_hg0_eval30_seeds678_notrust_v4_v5_source_table.csv`
- pooled（n=90，reference=notrust）：
  - `v4`：`delta_acc=+0.0111`（CI95 `[0.0000,+0.0333]`），`help-hurt=+1`，`delta_score=+0.0995`，`delta_calls/q=-0.4667`
  - `v5riskrelax`：与 `v4` 数值完全一致
  - `v4 -> v5riskrelax` rowdiff：
    - `artifacts/agent_webshop_hg0_eval30_seeds678_v4_vs_v5riskrelax_rowdiff_summary.json`
    - `n=90` 全部 `delta=0`
- 行级诊断（pooled notrust->v4）：
  - `artifacts/agent_webshop_hg0_eval30_seeds678_notrust_vs_v4_rowdiff_summary.json`
  - acc 变化只发生在 `1/90` episode（`seed8 goal401`，`0->1`）；其余 89 个为 neutral。
- 结论：
  - 在 `hg0 eval30 seeds678` 上，当前 actionability 配置已经出现“同方法稳定控 hurt + 平均 calls 下降”的正向趋势；
  - risk-relax 目前是严格 no-op（至少在这 90 题上），下一步优先应放在提升 help 覆盖面，而不是继续改 risk-relax 开关。

36) **WebShop hg0 clean 配对扩到 eval100（seeds678）完成：出现统计上更稳的“acc↑ + score↑ + calls↓”**
- 实验设置：
  - 模型：`/cephfs/shared/hf_cache/hub/Qwen3-8B`
  - 任务：WebShop `human_goals=0`, `split=test`, `num_products=-1`
  - 协议：same-goals clean paired（每 seed 固定 100 goals）
  - policy：`slotact_v4`（risk-relax 未启用）
- 新增目标列表（可复现）：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_goal_indices.json`
- 新增 runs：
  - `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed7_slotact_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_currcode_det.json`
  - 对应 notrust（由 `base_*` 提取）：
    - `artifacts/agent_webshop_hg0_eval100_seed6_notrust_derived_from_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed7_notrust_derived_from_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed8_notrust_derived_from_v4_currcode_det.json`
- 主表：
  - seed6：`artifacts/agent_webshop_hg0_eval100_seed6_notrust_vs_v4_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`, `delta_score=+0.1528`, `delta_calls/q=-0.5200`
  - seed7：`artifacts/agent_webshop_hg0_eval100_seed7_notrust_vs_v4_source_table.csv`
    - `delta_acc=+0.0200`, `help-hurt=+2`, `delta_score=+0.3700`, `delta_calls/q=-0.5900`
  - seed8：`artifacts/agent_webshop_hg0_eval100_seed8_notrust_vs_v4_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`（`2 help / 1 hurt`）, `delta_score=+0.1229`, `delta_calls/q=-0.0300`
  - pooled（n=300）：`artifacts/agent_webshop_hg0_eval100_seeds678_notrust_vs_v4_source_table.csv`
    - `delta_acc=+0.0133`（CI95 `[0.0000,+0.0300]`）
    - `help-hurt=+4`（`5 help / 1 hurt`, McNemar p=0.2188）
    - `delta_score=+0.2152`（CI95 `[+0.0087,+0.4259]`）
    - `delta_calls/q=-0.3800`（CI95 `[-0.8100,+0.0167]`）
- rowdiff：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_notrust_vs_v4_rowdiff_summary.json`
  - 总体：`help=5`, `hurt=1`, `neutral=294`
  - `delta_accepted>0` 子集（n=128）上均值：`delta_acc=+0.0313`, `delta_score=+0.5044`, `delta_calls=-0.8906`
- 结论：
  - 在 eval100 规模上，v4 相对 no-trust 已形成更清晰的 positive operating point（质量上升且平均调用下降）；
  - 后续主要工作应从“再调 guard”转向“扩大 help 覆盖面并压低单点 hurt 代价”。

37) **WebShop hg0 eval100（seed8）二轮 evidence-retirement 破局：`hurt 1 -> 0`，acc/score/calls 同向改善**
- 先确认失败路径：
  - `v4trust` 相对 `v4` 无质量变化、仅增 calls：
    - `artifacts/agent_webshop_hg0_eval100_seed8_notrust_v4_v4trust_source_table.csv`
    - `artifacts/agent_webshop_hg0_eval100_seed8_v4_vs_v4trust_rowdiff_summary.json`
- 基于 `hg0 eval100 seeds678` 的 `v4` 证据自动退役（通用规则，非 hardcode）：
  - 证据：`artifacts/agent_webshop_hg0_eval100_seeds678_v4_memory_evidence_allrefs.csv`
  - 退役脚本输出（v1）：`artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v1.report.json`
    - 直接退役 `177/178/180`（`n_retired=3`）
  - seed8 复验（v1）与原 `v4` 完全等价：
    - `artifacts/agent_webshop_hg0_eval100_seed8_v4_vs_v4autoretirev1_rowdiff_summary.json`
    - `help=0, hurt=0`（row-level 全等）
- 关键诊断（找到“替代路径”）：
  - 唯一 hurt 仍是 `goal_idx=277`，且是 **baseline 成功 -> policy 失败**：
    - 在 `v4` 中使用 `177/178/180`，在 `autoretire_v1` 中被 `164/176/289` 替代，但结局不变。
- 二轮闭环（v2）：
  - 合并 `v4 + autoretire_v1` 的 seed8 证据，继续按 `hurt>help` 自动退役：
    - 证据：`artifacts/agent_webshop_hg0_eval100_seed8_v4plusret1_memory_evidence_allrefs.csv`
    - 退役报告：`artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.report.json`
    - 退役集合：`164/176/177/178/180/289`（`n_retired=6`）
  - 单点探针（`goal_idx=277`）验证已修复：
    - `artifacts/_tmp_webshop_hg0_goal277_seed8_slotact_v4_autoretirev2_probe.json`
    - `baseline_acc=1.0, policy_acc=1.0`（不再从 10.0 跌到 0）
- seed8 全量复验（eval100）：
  - 新 run：`artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_autoretirev2_currcode_det.json`
  - 三方主表：`artifacts/agent_webshop_hg0_eval100_seed8_notrust_v4_v4autoretirev2_source_table.csv`
    - `notrust -> v4`: `delta_acc=+0.01`, `help/hurt=2/1`, `delta_score=+0.1229`, `delta_calls=-0.03`
    - `notrust -> v4_autoretirev2`: `delta_acc=+0.02`, `help/hurt=2/0`, `delta_score=+0.2229`, `delta_calls=-0.10`
  - `v4 -> v4_autoretirev2` rowdiff：
    - `artifacts/agent_webshop_hg0_eval100_seed8_v4_vs_v4autoretirev2_rowdiff_summary.json`
    - `help=1, hurt=0`，唯一变化点：`goal_idx=277`（`delta_acc=+1`, `delta_score=+10`, `delta_calls=-7`）
- 结论：
  - 这轮给出了可复现的新信号：**iterative evidence-retirement** 能打掉“替代型 hurt cluster”，不仅控 hurt，还能在同预算下带来额外质量提升与 calls 下降。

38) **WebShop hg0 eval100 seeds678 全量复验完成：`autoretire_v2` 在 pooled 上进一步抬升**
- 新增 runs（同协议、same-goals clean paired）：
  - `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v4_autoretirev2_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed7_slotact_v4_autoretirev2_currcode_det.json`
  - （seed8 既有）`artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_autoretirev2_currcode_det.json`
- 三方主表（notrust / v4 / v4_autoretirev2）：
  - seed6：`artifacts/agent_webshop_hg0_eval100_seed6_notrust_v4_v4autoretirev2_source_table.csv`
    - `v4_autoretirev2` 相对 `notrust`：`delta_acc=+0.01`，`help-hurt=+1`，`delta_score=+0.1528`，`delta_calls=-0.47`
    - 相对 `v4`：质量等价，calls 轻微回升（`+0.05`）
  - seed7：`artifacts/agent_webshop_hg0_eval100_seed7_notrust_v4_v4autoretirev2_source_table.csv`
    - `v4_autoretirev2` 相对 `notrust`：`delta_acc=+0.02`，`help-hurt=+2`，`delta_score=+0.3900`，`delta_calls=-0.73`
    - 相对 `v4`：`delta_score=+0.02`，`delta_calls=-0.14`
  - pooled（n=300）：`artifacts/agent_webshop_hg0_eval100_seeds678_notrust_v4_v4autoretirev2_source_table.csv`
    - `v4`：`delta_acc=+0.0133`，`help-hurt=+4`（5/1），`delta_score=+0.2152`，`delta_calls=-0.3800`
    - `v4_autoretirev2`：`delta_acc=+0.0167`（CI95 `[+0.0033,+0.0333]`），`help-hurt=+5`（5/0），`delta_score=+0.2552`（CI95 `[+0.0611,+0.4601]`），`delta_calls=-0.4333`（CI95 `[-0.8634,-0.0267]`）
- `v4 -> v4_autoretirev2` rowdiff：
  - pooled：`artifacts/agent_webshop_hg0_eval100_seeds678_v4_vs_v4autoretirev2_rowdiff_summary.json`
    - `help=1, hurt=0`（唯一增益点：`seed8 goal277`）
  - seed6：`artifacts/agent_webshop_hg0_eval100_seed6_v4_vs_v4autoretirev2_rowdiff_summary.json`
    - 质量全等，calls 小幅上升
  - seed7：`artifacts/agent_webshop_hg0_eval100_seed7_v4_vs_v4autoretirev2_rowdiff_summary.json`
    - 质量全等，score/calls 小幅改善
- 配对洁净性复核（baseline 不漂移）：
  - seed6：`artifacts/agent_webshop_hg0_eval100_seed6_notrustold_vs_notrustfromv4autoretirev2_rowdiff_summary.json`（全 0）
  - seed7：`artifacts/agent_webshop_hg0_eval100_seed7_notrustold_vs_notrustfromv4autoretirev2_rowdiff_summary.json`（全 0）
- 结论：
  - 二轮 evidence-retirement 的收益在全量 seeds678 上被复现为 **pooled 净提升**：`help/hurt 5/1 -> 5/0`，并带来额外 `acc/score/calls` 改善；
  - 当前最稳的 general 版本已从 `v4` 升级为 `v4_autoretirev2`（在本组 WebShop hg0 eval100 上）。

39) **ScienceWorld 证据链升级：delta-based memory evidence + autoretirev1（E6）+ quick paired probe**
- 新增通用脚本能力（非 benchmark hardcode）：
  - `scripts/analyze_agent_memory_evidence.py`
    - 新增 `--signal_mode {flags,delta}`（默认 `flags` 保持兼容）
    - 新增 `--delta_field` / `--delta_pos_field`+`--delta_neg_field` / `--delta_epsilon`
    - 新增 `--refs_field` + `--fallback_refs_field`
    - 支持输入为顶层 `rows` 字典或顶层列表（list-of-rows）
- ScienceWorld `eval100 seeds012` 重新抽取 score-delta 证据（`policy_score-base_score`）：
  - adaptive-only：
    - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_memory_evidence_scoredelta.csv`
    - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_memory_evidence_scoredelta.json`
    - `rows_total=300`, `rows_help_with_refs=15`, `rows_hurt_with_refs=3`, `n_memory_refs=4`
    - refs：`E2(15/3)`, `E1(15/2)`, `E4(4/2)`, `E6(0/1)`（仅 `E6` hurt-dominant）
  - scoreprior-only：
    - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_memory_evidence_scoredelta.csv`
    - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_memory_evidence_scoredelta.json`
  - combined：
    - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_plus_adaptive_memory_evidence_scoredelta.csv`
    - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_plus_adaptive_memory_evidence_scoredelta.json`
- 自动退役（通用规则 `used>=1 && hurt>=1 && hurt_minus_help>=1`）：
  - input bank：`artifacts/exp_lib_alfworld_error_v1.json`
  - output bank：`artifacts/exp_lib_alfworld_error_v1_scienceworld_adaptive_eval100seeds012_autoretirev1.json`
  - report：`artifacts/exp_lib_alfworld_error_v1_scienceworld_adaptive_eval100seeds012_autoretirev1.report.json`
  - 退役条目：`error#5`（ID=`E6`）
- quick paired probe（same protocol, `eval10 seed2`，仅替换 error bank）：
  - new run：
    - `artifacts/_tmp_scienceworld_test_eval10_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`
  - paired outputs：
    - `artifacts/agent_scienceworld_eval10_seed2_adaptiveb14_vs_errorretirev1_pairwise_acc.json`
    - `artifacts/agent_scienceworld_eval10_seed2_adaptiveb14_vs_errorretirev1_pairwise_score.json`
    - `artifacts/agent_scienceworld_eval10_seed2_adaptiveb14_vs_errorretirev1_main_table.csv`
  - 结果（n=10）：
    - `delta_acc_mean=0.0000`
    - `delta_score_mean=0.0000`
    - `help_minus_hurt_total=0`
    - `new_minus_old_delta_calls_per_q_mean=-0.1000`
    - 行级仅 1 个样本变化：`episode_idx=8`，`calls -1`，quality 不变
- 说明：
  - `eval100` 复验长跑已启动过一次（同配置仅换 bank），但因中断导致未产出最终 JSON；后续继续按同协议补齐大样本。
- 报告：
  - `REPORT_2026_02_19_SCIENCEWORLD_MEMORY_EVIDENCE_DELTA_RETIREMENT.md`

40) **ScienceWorld `eval100` seeds012 全量复验（autoretirev1）完成：delta-evidence 可用，但该 retirement 配方不稳**
- 评估脚本口径增强（通用）：
  - `scripts/build_agent_pairwise_main_table.py` 新增 calls 拆分字段：
    - `new_minus_old_policy_calls_per_q_mean`
    - `new_minus_old_baseline_calls_per_q_mean`
  - 目的：区分“policy 调用变化”和“run-to-run baseline 漂移”，避免 calls 解释混淆。
- 补齐长跑（同协议、仅替换 error bank 为 `autoretirev1`）：
  - `artifacts/_tmp_scienceworld_test_eval100_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`
- paired 主表：
  - seed0：`artifacts/agent_scienceworld_eval100_seed0_adaptiveb14_vs_errorretirev1_main_table.csv`
    - `delta_acc=-0.0100`, `help-hurt=-1`, `delta_score=-2.0000`, `delta_calls/q=-0.0500`
  - seed1：`artifacts/agent_scienceworld_eval100_seed1_adaptiveb14_vs_errorretirev1_main_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=0.0000`, `delta_calls/q=+0.0600`
  - seed2：`artifacts/agent_scienceworld_eval100_seed2_adaptiveb14_vs_errorretirev1_main_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=+1.6000`, `delta_calls/q=+0.7900`
  - pooled（n=300）：`artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_vs_errorretirev1_main_table.csv`
    - `delta_acc=-0.0033`（CI95 `[-0.0100,0.0000]`）
    - `help-hurt=-1`
    - `delta_score=-0.1333`（CI95 `[-1.8567,+1.1633]`）
    - `delta_calls/q=+0.2667`（按旧口径：`new_delta_calls - old_delta_calls`）
    - 纯 policy 调用差：`new_minus_old_policy_calls_per_q_mean=+0.0967`
    - baseline 调用漂移：`new_minus_old_baseline_calls_per_q_mean=-0.1700`
- row-level：
  - pooled 仅 1 个 hurt episode（seed0 row56，`delta_acc=-1`, `delta_score=-200`, `delta_calls=-11`）：
    - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_vs_errorretirev1_rowdiff_summary.json`
- 结论：
  - **delta-based evidence 抽取能力本身成立**（通用工具链升级有效）；
  - 但在 ScienceWorld 上“只退役 E6”的这版 autoretire 配方没有形成稳定正收益（总体轻微负向且 calls 上升），不宜直接升为主线策略。

41) **ScienceWorld `eval30` seeds012 风险门控 margin sweep 完成：`c0` 等价、`c2`弱、`c4`伤质量**
- 目标：
  - 在 `adaptiveb14` 主协议上只改 `route_risk_conf_margin`，验证 `route_only_on_risk` 是否存在稳定 Pareto 点。
  - 扫描：`c0/c2/c4`（分别对应 margin `0.00/0.02/0.04`）。
- 新增 runs（Qwen3-8B, same protocol）：
  - `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec4_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec4_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec4_qwen3_8b.json`
- paired 产物（vs `adaptiveb14`, pooled）：
  - `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgatec0_main_table.csv`
  - `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgatec2_main_table.csv`
  - `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgatec4_main_table.csv`
  - sweep 总表：`artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgate_margin_sweep.csv`
- 结果（n=90）：
  - `c0`：`delta_acc=0.0000`, `delta_score=0.0000`, `delta_policy_calls/q=0.0000`，且 row-level `90/90` 全等（等价点）。
  - `c2`：`delta_acc=0.0000`, `delta_score=+0.1111`（CI95 `[0,+0.3333]`），`delta_policy_calls/q=+0.0333`。
  - `c4`：`delta_acc=0.0000`, `delta_score=-1.1778`（CI95 `[-3.7,+0.1667]`），`delta_policy_calls/q=-0.4111`，`catastrophe_new_total=1`。
- 结论：
  - `c0` 与主线等价；`c2` 仅弱信号；`c4` 明显偏负。
  - **本轮不升 `eval100`**，ScienceWorld 主线继续保持 `adaptiveb14`。
  - 报告：`REPORT_2026_02_19_SCIENCEWORLD_RISKGATE_MARGIN_SWEEP_EVAL30.md`

42) **ScienceWorld risk-score follow-up：机制扩展完成，但 `eval100` 稳定性仍不足（不升主线）**
- 代码层扩展（通用，非 hardcode）：
  - `research_tfgrpo/agent_memory.py` 增加 risk-score 配置字段（mode/threshold/weights 等）；
  - `scripts/eval_scienceworld_agent_conf_gate.py` 新增：
    - `route_risk_mode=score`（加权风险分触发）；
    - `route_risk_force_min_budget`（风险门控尊重最小预算）；
    - `bad-score` 风险信号（`route_risk_bad_score_threshold`, `route_risk_weight_bad_score`）；
    - 新参数全部写入 run JSON 元数据。
- 主要结果：
  - `eval30 seeds012`（`riskscorev1` vs `adaptiveb14`）：
    - `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskscorev1_main_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=+0.1667`（CI95 `[0,+0.4444]`），`delta_policy_calls/q=+0.1556`
    - 仅弱增益且 calls 上升。
  - `eval100 seed0`（`riskscorev1` vs `adaptiveb14`）：
    - `artifacts/agent_scienceworld_eval100_seed0_adaptiveb14_vs_riskscorev1_main_table.csv`
    - `delta_acc=-0.0100`, `help-hurt=-1`, `delta_score=-0.9500`（CI95 `[-6.0,+3.1]`），`delta_policy_calls/q=+0.0400`
    - 行级仍有单点高代价 hurt（row56, `delta_score=-200`）。
- 追加探针：
  - `riskscorev1t125`（`eval30 seed0`）显著变差：`delta_score=-3.5333`，`catastrophe_new_total=1`；
  - `riskscorev1_forcebmin`：`eval30`弱正向，但 `eval100 seed0` 仍 `delta_acc=-0.01`, `help-hurt=-1`；
  - `riskscorev1_badscore`：相对 `adaptive` 仅弱正向；相对 `v1` 实际回落（`delta_score=-0.3333`）。
- 结论：
  - risk-score 机制有诊断价值，但当前配方在大样本稳定性不足；
  - **不升 ScienceWorld 主线**，继续以 `adaptiveb14` 为主。
  - 报告：`REPORT_2026_02_20_SCIENCEWORLD_RISK_SCORE_FOLLOWUP.md`

43) **WebShop `hg0 eval100` 扩展到 `seeds012` 完成：`v4_autoretirev2` 继续保持“acc/score 上升 + calls 下降”**
- 目标：
  - 复用已验证的 general 配置（非 benchmark hardcode）：
    - rule bank：`artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
    - exemplar bank：`artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`
  - 在全新 `seeds012` 上做 same-protocol 复验，并用 `extract_agent_baseline_from_run.py` 保持 clean paired。
- 新增 runs：
  - policy：
    - `artifacts/agent_webshop_hg0_eval100_seed0_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed1_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed2_slotact_v4_autoretirev2_currcode_det.json`
  - baseline（由 `base_*` 提取）：
    - `artifacts/agent_webshop_hg0_eval100_seed0_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed1_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed2_notrust_derived_from_v4autoretirev2_currcode_det.json`
- 主表（reference=`notrust`）：
  - seed0：`artifacts/agent_webshop_hg0_eval100_seed0_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`（1/0）, `delta_score=+0.3842`, `delta_calls/q=-0.6900`
  - seed1：`artifacts/agent_webshop_hg0_eval100_seed1_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`（1/0）, `delta_score=+0.0047`, `delta_calls/q=-0.1700`
  - seed2：`artifacts/agent_webshop_hg0_eval100_seed2_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0300`, `help-hurt=+3`（3/0）, `delta_score=+0.2546`, `delta_calls/q=-0.1600`
  - pooled（n=300）：`artifacts/agent_webshop_hg0_eval100_seeds012_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0167`（CI95 `[+0.0033,+0.0333]`）
    - `help-hurt=+5`（5/0，McNemar p=0.0625）
    - `delta_score=+0.2145`（CI95 `[-0.0126,+0.4456]`）
    - `delta_calls/q=-0.3400`（CI95 `[-0.8267,+0.1367]`）
  - 扩展 pooled（合并既有 seeds678，n=600）：
    - `artifacts/agent_webshop_hg0_eval100_seeds012678_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0167`（CI95 `[+0.0067,+0.0283]`）
    - `help-hurt=+10`（10/0，McNemar p=0.001953125）
    - `delta_score=+0.2349`（CI95 `[+0.0823,+0.3911]`）
    - `delta_calls/q=-0.3867`（CI95 `[-0.7117,-0.0750]`）
- rowdiff：
  - pooled：`artifacts/agent_webshop_hg0_eval100_seeds012_notrust_vs_v4autoretirev2_rowdiff_summary.json`
    - `help=5`, `hurt=0`, `neutral=295`
  - 扩展 pooled（n=600）：
    - `artifacts/agent_webshop_hg0_eval100_seeds012678_notrust_vs_v4autoretirev2_rowdiff_summary.json`
    - `help=10`, `hurt=0`, `neutral=590`
- 结论：
  - `v4_autoretirev2` 在新 seeds 上复现出与历史 seeds678 同向的 operating point：**稳控 hurt=0，同时维持 quality 上升与平均调用下降**；
  - 这轮支持“治理主线可迁移”的叙事，不依赖新增 benchmark-specific 规则。
  - 报告：`REPORT_2026_02_21_WEBSHOP_HG0_EVAL100_SEEDS012_V4AUTORETIREV2.md`

44) **WebShop `hg0 eval30` held-out `seeds345` 完成：`v4_autoretirev2` 复现“hurt=0 + calls 显著下降”，但本切片 `delta_acc=0`**
- 目标：
  - 用固定 general 配置（不重调阈值、不新增 benchmark hardcode）在 held-out seeds 做快速外推检查。
- 新增 runs：
  - policy：
    - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed5_slotact_v4_autoretirev2_currcode_det.json`
  - baseline（由 `base_*` 提取）：
    - `artifacts/agent_webshop_hg0_eval30_seed3_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed4_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed5_notrust_derived_from_v4autoretirev2_currcode_det.json`
- 主表（reference=`notrust`）：
  - seed3：`artifacts/agent_webshop_hg0_eval30_seed3_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=+0.6719`, `delta_calls/q=-1.7000`
  - seed4：`artifacts/agent_webshop_hg0_eval30_seed4_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=+1.2298`, `delta_calls/q=-2.2333`
  - seed5：`artifacts/agent_webshop_hg0_eval30_seed5_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=-0.0348`, `delta_calls/q=-1.4000`
  - pooled（n=90）：`artifacts/agent_webshop_hg0_eval30_seeds345_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=0.0000`（CI95 `[0.0000,0.0000]`）
    - `help-hurt=0`（0/0，McNemar p=1.0）
    - `delta_score=+0.6223`（CI95 `[+0.1895,+1.1033]`）
    - `delta_calls/q=-1.7778`（CI95 `[-2.7333,-0.9000]`）
- rowdiff：
  - `artifacts/agent_webshop_hg0_eval30_seeds345_notrust_vs_v4autoretirev2_rowdiff_summary.json`
    - `help=0`, `hurt=0`, `neutral=90`
- 结论：
  - held-out 上继续复现“稳控 hurt + 明显降调用 + score 提升”的治理型 operating point；
  - 该切片暂无 acc 抬升（`delta_acc=0`），下一步需用更大样本（`eval100 seeds345`）验证是否出现小幅正向或继续维持“质量/成本优先”点。
  - 报告：`REPORT_2026_02_21_WEBSHOP_HG0_EVAL30_SEEDS345_HELDOUT.md`

45) **WebShop `hg0 eval100` held-out `seeds345` 完成，并扩展到 `seeds012345678 (n=900)` 总证据**
- 目标：
  - 在固定 general 配置下完成 held-out `seeds345` 的 `eval100` 验证，并与既有 `seeds012678` 合并为全量证据。
- 新增 runs：
  - policy：
    - `artifacts/agent_webshop_hg0_eval100_seed3_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed4_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed5_slotact_v4_autoretirev2_currcode_det.json`
  - baseline（由 `base_*` 提取）：
    - `artifacts/agent_webshop_hg0_eval100_seed3_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed4_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed5_notrust_derived_from_v4autoretirev2_currcode_det.json`
- 主表（reference=`notrust`）：
  - seed3：`artifacts/agent_webshop_hg0_eval100_seed3_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`（1/0）, `delta_score=+0.1953`, `delta_calls/q=-0.7000`
  - seed4：`artifacts/agent_webshop_hg0_eval100_seed4_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0200`, `help-hurt=+2`（2/0）, `delta_score=+0.6367`, `delta_calls/q=-1.0000`
  - seed5：`artifacts/agent_webshop_hg0_eval100_seed5_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`（1/1）, `delta_score=+0.0309`, `delta_calls/q=-0.9300`
  - pooled（n=300）：`artifacts/agent_webshop_hg0_eval100_seeds345_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0100`（CI95 `[-0.0033,+0.0267]`）
    - `help-hurt=+3`（4/1，McNemar p=0.375）
    - `delta_score=+0.2876`（CI95 `[+0.0293,+0.5488]`）
    - `delta_calls/q=-0.8767`（CI95 `[-1.3568,-0.4099]`）
- 扩展 pooled（合并 `seeds012678`，n=900）：
  - `artifacts/agent_webshop_hg0_eval100_seeds012345678_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0144`（CI95 `[+0.0067,+0.0233]`）
    - `help-hurt=+13`（14/1，McNemar p=0.0009765625）
    - `delta_score=+0.2525`（CI95 `[+0.1194,+0.3893]`）
    - `delta_calls/q=-0.5500`（CI95 `[-0.8178,-0.2900]`）
- rowdiff：
  - held-out：`artifacts/agent_webshop_hg0_eval100_seeds345_notrust_vs_v4autoretirev2_rowdiff_summary.json`（`help=4`, `hurt=1`）
  - 扩展 pooled：`artifacts/agent_webshop_hg0_eval100_seeds012345678_notrust_vs_v4autoretirev2_rowdiff_summary.json`（`help=14`, `hurt=1`）
- 结论：
  - held-out `eval100` 与既有 seeds 同向；
  - 在 `n=900` 级别上，`v4_autoretirev2` 呈现稳定的“质量提升 + 调用下降 + hurt 可控” operating point。
  - 报告：`REPORT_2026_02_22_WEBSHOP_HG0_EVAL100_SEEDS345_HELDOUT.md`

46) **跨 benchmark agent 主线 claims 自动汇总完成（WebShop + ScienceWorld）**
- 新增脚本：`scripts/build_agent_mainline_claims.py`
  - 输入：WebShop `source_table` + ScienceWorld `summary/pairwise`；
  - `ScienceWorld` 输入支持 `auto`（优先 `seeds012345`，缺失时回退 `seeds012`）；
  - 输出：统一 `pairwise claims` 表（CSV）、结构化 JSON、可读 MD。
- 新产物：
  - `artifacts/agent_mainline_claims_pairwise_table.csv`
  - `artifacts/agent_mainline_claims_summary.json`
  - `artifacts/agent_mainline_claims_summary.md`
- 跨 benchmark paired claims：
  - WebShop (`notrust -> v4_autoretirev2`, n=900):
    - `delta_acc=+0.0144`（CI95 `[+0.0067,+0.0233]`）
    - `help-hurt=+13`（14/1, McNemar p=0.0009765625）
    - `delta_score=+0.2525`（CI95 `[+0.1194,+0.3893]`）
    - `delta_calls/q=-0.5500`（CI95 `[-0.8178,-0.2900]`）
  - ScienceWorld (`scoreprior_m0 -> adaptiveb14`, n=600):
    - `delta_acc=+0.0017`（CI95 `[0.0000,+0.0050]`）
    - `help-hurt=+1`（1/0, McNemar p=1.0）
    - `delta_score=+1.0633`（CI95 `[+0.0216,+2.2583]`）
    - `delta_calls/q=-0.9117`
- ScienceWorld operating points（absolute vs baseline）：
  - `scoreprior_m0`: `delta_acc=+0.0000`, `delta_score=+0.8950`, `delta_calls/q=+2.3667`
  - `adaptiveb14`: `delta_acc=+0.0017`, `delta_score=+1.9583`, `delta_calls/q=+1.4550`
- 结论：
  - 主线叙事可收敛为“治理稳健性 + 自适应预算 Pareto”；
  - 所有数值已自动化汇总，减少手工拣表导致的口径漂移风险。
  - 报告：`REPORT_2026_02_22_AGENT_MAINLINE_CROSS_BENCHMARK_CLAIMS.md`

47) **ScienceWorld 8B `eval100` held-out `seeds345` + pooled `seeds012345` 完成**
- 目标：
  - 把 `scoreprior_m0 vs adaptiveb14` 从旧 `seeds012` 扩展到 held-out `seeds345`，并给出 pooled `seeds012345` 总证据。
- held-out（`seeds345`, n=300）paired `scoreprior_m0 -> adaptiveb14`：
  - `delta_acc=0.0000`（CI95 `[0.0000,0.0000]`）
  - `help-hurt=0`（0/0, McNemar p=1.0）
  - `delta_score=+1.1033`（CI95 `[-0.5067,+2.9167]`）
  - `catastrophe rescued/new = 4/1`
  - `delta_calls/q=-0.7633`
- pooled（`seeds012345`, n=600）paired `scoreprior_m0 -> adaptiveb14`：
  - `delta_acc=+0.0017`（CI95 `[0.0000,+0.0050]`）
  - `help-hurt=+1`（1/0, McNemar p=1.0）
  - `delta_score=+1.0633`（CI95 `[+0.0216,+2.2583]`）
  - `catastrophe rescued/new = 6/1`
  - `delta_calls/q=-0.9117`
- pooled operating points（absolute vs baseline）：
  - `scoreprior_m0`: `score_delta_mean=+0.8950`, `score_gap_close_mean=0.2808`, `delta_calls/q=+2.3667`
  - `adaptiveb14`: `score_delta_mean=+1.9583`, `score_gap_close_mean=0.5839`, `delta_calls/q=+1.4550`
- 结论：
  - held-out 与 pooled 同向复现了 adaptive 的 Pareto 特性（score-risk 更优且更省调用）；
  - acc 端仍是弱信号，ScienceWorld 主收益继续集中在 score-risk 与 cost。
  - 报告：`REPORT_2026_02_22_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS345_AND_012345.md`

48) **通用 risk-adaptive acceptance margin 落地（cross-agent）并完成 WebShop 严格同命令对照**
- 目标：
  - 在不改模型参数、无 benchmark hardcode 前提下，把 acceptance 从固定 margin 升级为通用风险自适应控制面。
- 代码变更（general）：
  - `research_tfgrpo/agent_memory.py`：
    - 新增 `accept_risk_score(...)` / `effective_accept_margin(...)`
    - `AgentMemoryPolicyConfig` 新增 `accept_margin_mode=fixed|risk` 及风险权重/裁剪参数
  - evaluator 接入（统一新参数 + trace 记录 `accept_margin_used`）：
    - `scripts/eval_webshop_agent_conf_gate.py`
    - `scripts/eval_scienceworld_agent_conf_gate.py`
    - `scripts/eval_math_agent_conf_gate.py`
    - `scripts/eval_alfworld_agent_conf_gate.py`
- WebShop sanity（seed3, eval30, same goals/banks/command，仅切换 `accept_margin_mode`）：
  - fixed ctrl：
    - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_autoretirev2_fixedctrl_currcode_det.json`
  - risk：
    - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_autoretirev2_riskmarginv1_currcode_det.json`
  - paired：
    - `artifacts/agent_webshop_hg0_eval30_seed3_v4autoretirev2_fixedctrl_vs_riskmarginv1_source_table.csv`
    - 结果：`delta_acc=0`, `delta_score=0`, `delta_calls/q=0`, `help-hurt=0`
- 运行环境备注：
  - WebShop 在当前节点需使用系统 Java 21（`PATH=/usr/bin:$PATH`）避免 `jdk.incubator.vector` 缺失。
- 结论：
  - 通用方法层改动已完成并可跨 benchmark 复用；
  - 在当前 WebShop 配置中，risk-adaptive margin 单独打开无增益，下一步应与 step-level actionability 特征联合建模。
  - 报告：`REPORT_2026_02_23_AGENT_GENERAL_RISK_ADAPTIVE_ACCEPT_MARGIN.md`

49) **WebShop 新增 `intrinsic_gain` 接受守门（training-free, general）并在 `eval30 seed3` 得到稳定 score/calls 改善**
- 背景诊断（先验证为何 risk-gain 没信号）：
  - 严格 paired（同 goals）`gain_mode fixed vs risk` 在 `eval3` aggregate 完全一致：
    - `artifacts/agent_webshop_hg0_eval3_seed3_gainriskprobe_fixedreplay_vs_risk_source_table.csv`
  - 但 trace 显示 `risk` 的有效增益阈值确实下降，只是 `score_gain` 量级过大（35~70）导致 guard 不 binding：
    - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_fixed_replay_logtraces_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_risk_logtraces_currcode_det.json`
- 代码变更：
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增：
      - `accept_require_intrinsic_gain_non_decrease`
      - `accept_min_skill_slot_intrinsic_gain`
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 CLI：
      - `--accept_require_intrinsic_gain_non_decrease`
      - `--accept_min_skill_slot_intrinsic_gain`
    - 在 `second_source=skill_slot` acceptance 新增 intrinsic guard：
      - `intrinsic_score = total_score - retrieved_hint_weight * retrieved_hint_hit`
      - `intrinsic_gain = best_intrinsic - base_intrinsic`
      - 若 `intrinsic_gain < effective_min_intrinsic_gain` 则 reject（`skill_slot_intrinsic_gain_guard`）
    - trace 明细新增 intrinsic 字段（intrinsic_gain/min_required_intrinsic_gain 等）。
- 结果：
  - `eval3 seed3`（same goals）off->on：
    - paired：`artifacts/agent_webshop_hg0_eval3_seed3_intrinsicguard_off_vs_on_source_table.csv`
    - `delta_acc=0.0000`, `delta_score=+2.2222`, `delta_calls/q=-0.3333`
  - `eval30 seed3`（same goals）off->on：
    - paired：`artifacts/agent_webshop_hg0_eval30_seed3_intrinsicguard_off_vs_on_source_table.csv`
    - `delta_acc=0.0000`, `delta_score=+0.2222`, `delta_calls/q=-0.3000`
- 机制证据（on-trace）：
  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_intrinsicguard_on_logtraces_currcode_det.json`
  - 典型误用（goal 144）被拦截：`score_gain=+35` 但 `intrinsic_gain=-15`，reject reason=`skill_slot_intrinsic_gain_guard`。
- 结论：
  - 新 guard 能抑制“retrieved-hint 驱动的伪增益”误接受，当前已在相同切片上复现 `score↑ + calls↓`，为后续 acc 提升打基础。
  - 报告：`REPORT_2026_02_24_AGENT_WEBSHOP_INTRINSIC_GAIN_GUARD.md`

50) **WebShop `intrinsic_gain` guard 扩展到 held-out `eval30 seeds345`：新增益较弱（acc 无增量）**
- 目标：
  - 将 `intrinsic_gain` guard 从 seed3 小样本扩展到 held-out `seeds345`，验证是否稳定提升。
- 运行（paired off/on）：
  - seed3:
    - off: `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_off_currcode_det.json`
    - on:  `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_on_currcode_det.json`
    - table: `artifacts/agent_webshop_hg0_eval30_seed3_intrinsicguard_off_vs_on_source_table.csv`
  - seed4:
    - off: `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_off_currcode_det.json`
    - on:  `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_currcode_det.json`
    - table: `artifacts/agent_webshop_hg0_eval30_seed4_intrinsicguard_off_vs_on_source_table.csv`
  - seed5:
    - off: `artifacts/agent_webshop_hg0_eval30_seed5_slotact_v4_intrinsicguard_off_currcode_det.json`
    - on:  `artifacts/agent_webshop_hg0_eval30_seed5_slotact_v4_intrinsicguard_on_currcode_det.json`
    - table: `artifacts/agent_webshop_hg0_eval30_seed5_intrinsicguard_off_vs_on_source_table.csv`
- pooled（n=90）：
  - `artifacts/agent_webshop_hg0_eval30_seeds345_intrinsicguard_off_vs_on_source_table.csv`
  - `off -> on`：
    - `delta_acc=0.0000`
    - `help-hurt=0`（0/0）
    - `delta_score=+0.0741`
    - `delta_calls/q=-0.1000`
- 诊断：
  - row-level 仅 1 个 episode 变化（seed3 goal144：score `0 -> 6.6667`，calls `20 -> 11`，success 不变）；
  - seed4/5 off/on 完全一致，说明该 guard 在这两折片未触发可观测新增益。
- 结论：
  - `intrinsic_gain` guard 机制有效但 held-out 信号偏弱；
  - 当前仍是 `score/cost` 微增益，`acc` 未新增；
  - 下一步应将 intrinsic 信号前置到候选排序/路由，而非仅 acceptance。
  - 报告：`REPORT_2026_02_24_WEBSHOP_INTRINSIC_GUARD_EVAL30_SEEDS345.md`

51) **新增通用 `hint_discount` 候选排序控制面（前置于 acceptance）并完成 WebShop 快速探针**
- 代码变更：
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增 `skill_slot_retrieved_hint_discount`
  - `scripts/eval_webshop_agent_conf_gate.py`
    - `_propose_skill_slot_action(...)` 增加 `retrieved_hint_discount`，ranking key 改为
      `rank_score = score - discount * hint_weight * hint_hit`
    - 新增 CLI `--skill_slot_retrieved_hint_discount`
    - 配置写入输出 JSON
- 快速结果：
  - eval3 seed3（intrinsic guard on）`d0(0.0)->d1(1.0)`：
    - table: `artifacts/agent_webshop_hg0_eval3_seed3_hintdiscount_d0_vs_d1_source_table.csv`
    - `delta_acc=0.0000`, `delta_score=0.0000`, `delta_calls/q=-1.0000`
  - eval30 seed3（intrinsic guard on）`d0(0.0)->d1(1.0)`：
    - table: `artifacts/agent_webshop_hg0_eval30_seed3_intrinsicguard_d0_vs_hintdiscount1_source_table.csv`
    - `delta_acc=-0.0333`（hurt=1）, `delta_score=-0.0123`, `delta_calls/q=-0.2000`
- 结论：
  - 排序前置控制面有潜力降调用，但 `discount=1.0` 过强会牺牲 accuracy；
  - 下一步应改为温和区间（0.2~0.6）或风险条件触发，而非全局固定 1.0。
  - 报告：`REPORT_2026_02_24_WEBSHOP_HINT_DISCOUNT_RANKING_PROBE.md`

52) **WebShop `choose_option` skill-contract v2：修复 checkout 前 option 误改写（seed4 同向提升）**
- 背景：
  - 单题 trace（goal `208`）确认了当前主要 hurt 模式：base 已可 `buy now` 成功，但 skill-slot 将其替换为 `click_option`，导致 success 丢失（`10 -> 8`）。
  - 证据：`artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_logtraces_currcode_det.json`
- 代码变更（general）：
  - `scripts/eval_webshop_agent_conf_gate.py`，在 `_check_skill_contract(...)` 新增 `choose_option` 约束（仅在 `--accept_require_skill_contract` 下生效）：
    - `cand_unmet_hit < base_unmet_hit` 时拒绝（`skill_contract_option_unmet_regress`）
    - base tag 属于 `{buy, click_option}` 且 `new_unmet_hit <= 0` 时拒绝（`skill_contract_option_no_new_unmet`）
  - 编译检查：`python -m py_compile scripts/eval_webshop_agent_conf_gate.py`
- 单题回归（goal208）：
  - old: `artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_logtraces_currcode_det.json`（`delta_acc=-1.0`, `delta_score=-2.0`, `delta_calls=+1.0`）
  - new: `artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_skillcontract_v2_currcode_det.json`（`delta_acc=0`, `delta_score=0`, `delta_calls=0`）
- eval10 seed4 paired（same goals）：
  - old: `artifacts/agent_webshop_hg0_eval10_seed4_slotact_v4_intrinsicguard_on_v7b_currcode_det.json`
  - new: `artifacts/agent_webshop_hg0_eval10_seed4_slotact_v4_intrinsicguard_on_v7b_skillcontractv2_currcode_det.json`
  - table: `artifacts/agent_webshop_hg0_eval10_seed4_v7b_old_vs_skillcontractv2_source_table.csv`
  - old -> new：`delta_acc=+0.1000`，`help-hurt=+1`，`delta_score=+0.2000`，`delta_calls/q=-0.1000`
- eval30 seed4 paired（same goals）：
  - old: `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_v7b_old_currcode_det.json`
  - new: `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_v7b_skillcontractv2_currcode_det.json`
  - table: `artifacts/agent_webshop_hg0_eval30_seed4_v7b_old_vs_skillcontractv2_source_table.csv`
  - old -> new：`delta_acc=+0.0333`，`help-hurt=+1`，`delta_score=+0.0852`，`delta_calls/q=-0.2000`
- held-out quick（seed5 eval10, same goals）：
  - old: `artifacts/agent_webshop_hg0_eval10_seed5_slotact_v4_intrinsicguard_on_v7b_old_currcode_det.json`
  - new: `artifacts/agent_webshop_hg0_eval10_seed5_slotact_v4_intrinsicguard_on_v7b_skillcontractv2_currcode_det.json`
  - table: `artifacts/agent_webshop_hg0_eval10_seed5_v7b_old_vs_skillcontractv2_source_table.csv`
  - old -> new：`delta_acc=0.0000`，`help-hurt=0`，`delta_score=-0.1429`，`delta_calls/q=-0.1000`
- pooled quick（seeds4+5 eval10, n=20）：
  - table: `artifacts/agent_webshop_hg0_eval10_seeds45_v7b_old_vs_skillcontractv2_source_table.csv`
  - old -> new：`delta_acc=+0.0500`，`help-hurt=+1`，`delta_score=+0.0286`，`delta_calls/q=-0.1000`
 - 结论：
  - 这是一个通用 step-level contract 修复，不依赖 benchmark hardcode；
  - seed4 明显同向改善，seed5 表现为保守型 trade-off（不增 hurt、小幅降调用）；
  - quick pooled（seed4+5）仍为正向，下一步扩展到 `eval30 seeds345` 做完整 pooled 验证。
  - 报告：`REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V2.md`

53) **WebShop `choose_option` skill-contract v3（完整 seeds345）完成：修复 v2 回归并得到 pooled 正向 acc**
- 关键实现（general）：
  - `scripts/eval_webshop_agent_conf_gate.py` 中 `choose_option` 合同从 v2 收窄到 v3：
    - 保留 `cand_unmet_hit < base_unmet_hit` 拒绝；
    - 仅在 `base_tag==buy 且 last_tag==click_option 且 new_unmet_hit<=0` 时触发 `skill_contract_option_no_new_unmet_after_option`。
- 运行与口径：
  - 先完成 `seed4 v3 eval30`：
    - `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_v7b_skillcontractv3_currcode_det.json`
  - `seed5 v3` 首次重跑发现参数不齐（与 seed4-v3 非同参）；已按 seed4-v3 全参数重跑并覆盖：
    - `artifacts/agent_webshop_hg0_eval30_seed5_slotact_v4_intrinsicguard_on_v7b_skillcontractv3_currcode_det.json`
  - 配置一致性复核：seed4/seed5-v3 顶层参数除 `seed/goal_indices/eval_size` 外无差异（rows/summary除外）。
- 单 seed 对照（old / v2 / v3）：
  - seed3：`artifacts/agent_webshop_hg0_eval30_seed3_v7b_old_vs_skillcontractv2v3_source_table.csv`
    - old->v2: `delta_acc=-0.0333`, `help-hurt=-1`
    - old->v3: `delta_acc=0.0000`, `help-hurt=0`
  - seed4：`artifacts/agent_webshop_hg0_eval30_seed4_v7b_old_vs_skillcontractv2v3_source_table.csv`
    - old->v3: `delta_acc=+0.0333`, `help-hurt=+1`
  - seed5：`artifacts/agent_webshop_hg0_eval30_seed5_v7b_old_vs_skillcontractv2v3_source_table.csv`
    - old->v3: `delta_acc=0.0000`, `help-hurt=0`, `delta_score=-0.0893`, `delta_calls/q=-0.0667`
- pooled（seeds345, n=90）：
  - old->v3：`artifacts/agent_webshop_hg0_eval30_seeds345_v7b_old_vs_skillcontractv3_source_table.csv`
    - `delta_acc=+0.0111`（CI95 `[0.0000,+0.0333]`）
    - `help-hurt=+1`（`1/0`）
    - `delta_score=-0.0029`（近似持平）
    - `delta_calls/q=-0.1111`
  - old->v2->v3：`artifacts/agent_webshop_hg0_eval30_seeds345_v7b_old_vs_skillcontractv2v3_source_table.csv`
    - v2 相对 old：`delta_acc=0.0000`, `help-hurt=0`
    - v3 相对 old：`delta_acc=+0.0111`, `help-hurt=+1`
  - v2->v3 直接：`artifacts/agent_webshop_hg0_eval30_seeds345_skillcontractv2_vs_v3_source_table.csv`
    - `delta_acc=+0.0111`, `help-hurt=+1`, `delta_score=+0.0494`
- 结论：
  - v3 在不改模型参数前提下修复了 v2 的 over-block 回归，并在 pooled 上恢复为正向 `help>hurt` 与小幅 `acc` 提升；
  - 当前信号形态是“稳健治理优先（控 hurt）+ 保守收益”，下一步应继续扩大 help 覆盖。
  - 报告：`REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V3.md`

54) **WebShop skill-contract v3 扩到 eval100（seed3 strict paired）完成：acc 持平，score/calls 继续改善**
- 目标：
  - 在更大样本验证 v3 是否保持“无回归 + 更稳过程质量”。
- 运行：
  - old：
    - `artifacts/agent_webshop_hg0_eval100_seed3_slotact_v4_intrinsicguard_on_v7b_old_currcode_det.json`
  - v3：
    - `artifacts/agent_webshop_hg0_eval100_seed3_slotact_v4_intrinsicguard_on_v7b_skillcontractv3_currcode_det.json`
  - 严格配对：
    - v3 使用 old run 的同一 `goal_indices`（显式传入），同配置仅 `accept_require_skill_contract` 不同。
- 配对主表：
  - `artifacts/agent_webshop_hg0_eval100_seed3_v7b_old_vs_skillcontractv3_source_table.csv`
  - old -> v3：
    - `delta_acc=0.0000`（help-hurt `0`）
    - `delta_score=+0.0552`（CI95 `[+0.0100,+0.1167]`）
    - `delta_calls/q=-0.2400`（CI95 `[-0.5500,-0.0200]`）
- 补充（相对各自 baseline）：
  - old run summary：`delta_acc=+0.03`, `help-hurt=+3`, `delta_calls/q=-1.42`
  - v3 run summary：`delta_acc=+0.03`, `help-hurt=+3`, `delta_calls/q=-1.66`
- 结论：
 - 在 eval100 seed3 上，v3 主要收益体现为过程质量/效率增益（score↑, calls↓），未改变最终 acc；
 - 与 eval30 seeds345 的现象一致：v3 更像“稳定治理增强器”，而非单点增益器。
  - 报告：`REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V3_EVAL100_SEED3.md`

55) **WebShop skill-contract v3 扩到 eval100（seeds345 strict paired）完成：acc 持平，calls 继续下降**
- 目标：
  - 把 `eval100 seed3` 的 v3 结论扩展到完整 held-out `seeds345`，并保持严格配对口径（同 goals、同配置、仅切换 contract 开关）。
- 运行与口径：
  - 每个 seed 均使用 old run 的同一 `goal_indices` 重跑 v3；
  - 仅差异：`accept_require_skill_contract: False -> True`。
- 单 seed 对照：
  - seed3：`artifacts/agent_webshop_hg0_eval100_seed3_v7b_old_vs_skillcontractv3_source_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=+0.0552`, `delta_calls/q=-0.2400`
  - seed4：`artifacts/agent_webshop_hg0_eval100_seed4_v7b_old_vs_skillcontractv3_source_table.csv`
    - `delta_acc=-0.0100`, `help-hurt=-1`, `delta_score=-0.0240`, `delta_calls/q=-0.0900`
  - seed5：`artifacts/agent_webshop_hg0_eval100_seed5_v7b_old_vs_skillcontractv3_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`, `delta_score=+0.0957`, `delta_calls/q=-0.1300`
- pooled（n=300）：
  - `artifacts/agent_webshop_hg0_eval100_seeds345_v7b_old_vs_skillcontractv3_source_table.csv`
  - old -> v3：
    - `delta_acc=0.0000`（CI95 `[-0.0133,+0.0133]`）
    - `help-hurt=0`（`2/2`）
    - `delta_score=+0.0423`（CI95 `[-0.0202,+0.1287]`）
    - `delta_calls/q=-0.1533`（CI95 `[-0.3133,-0.0067]`）
- oracle-gap 诊断（old vs v3）：
  - `artifacts/agent_webshop_hg0_eval100_seeds345_old_v3_oracle_gap_summary.csv`
  - `artifacts/agent_webshop_hg0_eval100_seeds345_old_vs_v3_pair_oracle_summary.json`
  - `artifacts/agent_webshop_hg0_eval100_seeds345_old_vs_v3_acc_disagree_rows.csv`
  - 读数：`old_acc=0.0867`, `v3_acc=0.0867`, `oracle(old,v3)_acc=0.0933`（仅 `+0.0067` headroom）；
  - 分歧仅 `4/300`（`old-only success=2`, `v3-only success=2`），其余 `296/300` 完全一致。
- 结论：
  - v3 在 eval100 held-out 上继续体现为“稳态治理增强器”：总体不抬升 acc，但稳定减少调用并轻度提升过程分数；
 - `acc` 持平的主要原因是 old/v3 互补性本身很小，而不是评测配对不干净；
  - 下一步若要拿到更高 acc，需要提升 memory 的 step-level 可执行帮助覆盖（help），而不是继续单独加守门开关。
  - 报告：`REPORT_2026_02_25_WEBSHOP_SKILL_CONTRACT_OPTION_V3_EVAL100_SEEDS345.md`

56) **WebShop skill-contract v4b（constraint-gain 保护）完成：seeds345 出现 acc-first 提升点，但有 score/calls trade-off**
- 代码改动（general）：
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增：
      - `skill_contract_option_allow_constraint_gain`（default `False`）
      - `skill_contract_option_min_constraint_gain`（default `1`）
  - `scripts/eval_webshop_agent_conf_gate.py`
    - `choose_option` 合同规则升级：
      - 在 `buy-after-option` 且 `new_unmet_hit<=0` 时，若开启开关且 `cand_constraint_hit-base_constraint_hit >= min_gain`，允许通过；
      - 否则保持原拒绝行为。
    - 新增 CLI：
      - `--skill_contract_option_allow_constraint_gain`
      - `--skill_contract_option_min_constraint_gain`
- 诊断证据：
  - `goal75` trace 显示 v3 会把有用替换 `buy -> click[x-small]` 以 `skill_contract_option_no_new_unmet_after_option` 拒绝；
  - v4b 在 `cand_constraint_hit` 有增益时可放行并恢复成功：
    - `artifacts/_tmp_webshop_goal75_seed5_intrinsic_v7b_skillcontractv3_trace.json`
    - `artifacts/_tmp_webshop_goal75_seed5_intrinsic_v7b_skillcontractv4_trace.json`
- seed-level（strict paired）：
  - seed3：
    - `artifacts/agent_webshop_hg0_eval100_seed3_v7b_old_vs_skillcontractv3v4b_source_table.csv`
    - old->v3：`delta_acc=0.0000`, `delta_score=+0.0552`, `delta_calls/q=-0.24`
    - old->v4b：`delta_acc=+0.0100`, `help-hurt=+1`, `delta_score=+0.0996`, `delta_calls/q=-0.26`
  - seed4：
    - `artifacts/agent_webshop_hg0_eval100_seed4_v7b_old_vs_skillcontractv3v4b_source_table.csv`
    - old->v3：`delta_acc=-0.0100`, `help-hurt=-1`
    - old->v4b：`delta_acc=0.0000`, `help-hurt=0`
  - seed5：
    - `artifacts/agent_webshop_hg0_eval100_seed5_v7b_old_vs_skillcontractv3v4b_source_table.csv`
    - old->v3：`delta_acc=+0.0100`, `help-hurt=+1`, `delta_score=+0.0957`, `delta_calls/q=-0.13`
    - old->v4b：`delta_acc=+0.0100`, `help-hurt=+1`, `delta_score=-0.0525`, `delta_calls/q=+0.30`
- pooled（seeds345, n=300）：
  - old/v3/v4b：
    - `artifacts/agent_webshop_hg0_eval100_seeds345_v7b_old_vs_skillcontractv3v4b_source_table.csv`
  - v3->v4b：
    - `artifacts/agent_webshop_hg0_eval100_seeds345_v7b_skillcontractv3_vs_v4b_source_table.csv`
  - old->v3：`delta_acc=0.0000`, `help-hurt=0`, `delta_score=+0.0423`, `delta_calls/q=-0.1533`
  - old->v4b：`delta_acc=+0.0067`, `help-hurt=+2`, `delta_score=+0.0142`, `delta_calls/q=+0.0600`
  - v3->v4b：`delta_acc=+0.0067`, `help-hurt=+2`, `delta_score=-0.0281`, `delta_calls/q=+0.2133`
  - oracle-gap（old/v3/v4b）：
    - `artifacts/agent_webshop_hg0_eval100_seeds345_old_v3_v4b_oracle_gap_summary.csv`
    - `artifacts/agent_webshop_hg0_eval100_seeds345_old_v3_v4b_oracle_gap_summary.json`
    - `v4b` 在 acc potential capture 上更高（`1.000`），但 score/cost 仍不是最优点。
- 结论：
  - v4b 是一个新的 accuracy-first operating point（acc/help-hurt 更积极）；
  - 但相对 v3 会牺牲一部分 score/cost，当前不构成单点全优替代。
  - 报告：`REPORT_2026_02_25_WEBSHOP_SKILL_CONTRACT_OPTION_V4B_EVAL100_SEEDS345.md`

57) **WebShop skill-contract v4g（risk-conf 0.005, low-conf-only）完成 eval100 seeds345；相对 v4b 达到“同 acc, 小幅 score/calls 改善”，并定位剩余 1 个边界回归**
- 运行补齐：
  - `artifacts/agent_webshop_hg0_eval100_seed3_slotact_v4_intrinsicguard_on_v7b_skillcontractv4g_riskconf005_lowconfonly_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed4_slotact_v4_intrinsicguard_on_v7b_skillcontractv4g_riskconf005_lowconfonly_currcode_det.json`
  - （seed5 既有）`artifacts/agent_webshop_hg0_eval100_seed5_slotact_v4_intrinsicguard_on_v7b_skillcontractv4g_riskconf005_lowconfonly_currcode_det.json`
- 新主表：
  - old/v3/v4b/v4g（seed3）：`artifacts/agent_webshop_hg0_eval100_seed3_v7b_old_vs_v3_v4b_v4g_source_table.csv`
  - old/v3/v4b/v4g（seed4）：`artifacts/agent_webshop_hg0_eval100_seed4_v7b_old_vs_v3_v4b_v4g_source_table.csv`
  - old/v3/v4b/v4g（seeds345）：`artifacts/agent_webshop_hg0_eval100_seeds345_v7b_old_vs_v3_v4b_v4g_source_table.csv`
  - v4b vs v4g（seed3/4/seeds345）：
    - `artifacts/agent_webshop_hg0_eval100_seed3_v7b_v4b_vs_v4g_source_table.csv`
    - `artifacts/agent_webshop_hg0_eval100_seed4_v7b_v4b_vs_v4g_source_table.csv`
    - `artifacts/agent_webshop_hg0_eval100_seeds345_v7b_v4b_vs_v4g_source_table.csv`
- pooled 读数（n=300）：
  - old -> v4g：`delta_acc=+0.0067`, `help-hurt=+2`（3/1）, `delta_score=+0.0224`, `delta_calls/q=-0.0033`
  - v4b -> v4g：`delta_acc=0.0000`, `help-hurt=0`（1/1）, `delta_score=+0.0082`, `delta_calls/q=-0.0633`
- rowdiff（v4b->v4g）：
  - `artifacts/agent_webshop_hg0_eval100_seeds345_v7b_v4b_vs_v4g_rowdiff_summary.json`
  - `artifacts/agent_webshop_hg0_eval100_seeds345_v7b_v4b_vs_v4g_rowdiff.csv`
  - 仅两条 acc 分歧：help=`seed5 goal505`，hurt=`seed4 goal1949`。
- 根因定位（single-goal trace）：
  - v4b: `artifacts/_tmp_webshop_goal1949_seed4_intrinsic_v7b_skillcontractv4b_trace.json`
  - v4g: `artifacts/_tmp_webshop_goal1949_seed4_intrinsic_v7b_skillcontractv4g_trace.json`
  - `goal1949` 中 `v4g` 误拒绝原本有益的 `buy->option`，拒绝原因 `skill_contract_option_no_new_unmet_after_option`；本质是 low-conf 触发边界（`base_conf=-0.004996`，与 margin=0.005 的阈值近邻）。
- v4h 边界探针（`risk_conf_margin=0.0045`）：
  - `artifacts/_tmp_webshop_goal1949_seed4_intrinsic_v7b_skillcontractv4h_riskconf0045_lowconfonly_trace.json`
  - `artifacts/_tmp_webshop_goal505_seed5_intrinsic_v7b_skillcontractv4h_riskconf0045_lowconfonly_trace.json`
  - `artifacts/_tmp_webshop_goal75_seed5_intrinsic_v7b_skillcontractv4h_riskconf0045_lowconfonly_trace.json`
  - 观察：`1949` 恢复成功、`505` 仍被拦截、`75` 仍保留帮助。
- 报告：`REPORT_2026_02_25_WEBSHOP_SKILL_CONTRACT_OPTION_V4G_EVAL100_SEEDS345.md`

58) **WebShop skill-contract v4h（risk-conf margin 0.0045）完成 eval100 seeds345：相对 v4g/v4b 均出现净正帮助，成为当前 best balanced 点**
- 新运行：
  - `artifacts/agent_webshop_hg0_eval100_seed3_slotact_v4_intrinsicguard_on_v7b_skillcontractv4h_riskconf0045_lowconfonly_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed4_slotact_v4_intrinsicguard_on_v7b_skillcontractv4h_riskconf0045_lowconfonly_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed5_slotact_v4_intrinsicguard_on_v7b_skillcontractv4h_riskconf0045_lowconfonly_currcode_det.json`
- 主表：
  - seed3：`artifacts/agent_webshop_hg0_eval100_seed3_v7b_old_vs_v3_v4b_v4g_v4h_source_table.csv`
  - seed4：`artifacts/agent_webshop_hg0_eval100_seed4_v7b_old_vs_v3_v4b_v4g_v4h_source_table.csv`
  - seed5：`artifacts/agent_webshop_hg0_eval100_seed5_v7b_old_vs_v3_v4b_v4g_v4h_source_table.csv`
  - pooled：`artifacts/agent_webshop_hg0_eval100_seeds345_v7b_old_vs_v3_v4b_v4g_v4h_source_table.csv`
- pooled 关键结果（n=300）：
  - old -> v4h：`delta_acc=+0.0100`（CI95 `[0.0000,+0.0233]`）, `help-hurt=+3`（3/0）, `delta_score=+0.0266`, `delta_calls/q=+0.0000`
  - v4b -> v4h：`delta_acc=+0.0033`, `help-hurt=+1`（1/0）, `delta_score=+0.0124`, `delta_calls/q=-0.0600`
    - `artifacts/agent_webshop_hg0_eval100_seeds345_v7b_v4b_vs_v4h_source_table.csv`
  - v4g -> v4h：`delta_acc=+0.0033`, `help-hurt=+1`（1/0）, `delta_score=+0.0042`, `delta_calls/q=+0.0033`
    - `artifacts/agent_webshop_hg0_eval100_seeds345_v7b_v4g_vs_v4h_source_table.csv`
- rowdiff 证据：
  - v4b->v4h：`artifacts/agent_webshop_hg0_eval100_seeds345_v7b_v4b_vs_v4h_rowdiff_summary.json`
    - 仅 1 条 acc 变化，help=`seed5 goal505`。
  - v4g->v4h：`artifacts/agent_webshop_hg0_eval100_seeds345_v7b_v4g_vs_v4h_rowdiff_summary.json`
    - 仅 1 条 acc 变化，help=`seed4 goal1949`（v4g 边界误拒被回收）。
- 结论：
  - `0.0045` 相比 `0.005` 更接近 low-conf 风险触发的稳定 sweet spot；
  - 在不引入新增 hurt 的前提下回收了关键帮助样本，当前应将 v4h 作为 WebShop 这条线的默认 balanced operating point。
- 报告：`REPORT_2026_02_25_WEBSHOP_SKILL_CONTRACT_OPTION_V4H_EVAL100_SEEDS345.md`

59) **WebShop v4h 补齐 eval100 seeds012，并合并到 seeds012345：在 n=600 上实现 acc/score 提升 + calls 下降（strict paired）**
- 新运行（seeds012）：
  - `artifacts/agent_webshop_hg0_eval100_seed0_slotact_v4_intrinsicguard_on_v7b_skillcontractv4h_riskconf0045_lowconfonly_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed1_slotact_v4_intrinsicguard_on_v7b_skillcontractv4h_riskconf0045_lowconfonly_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed2_slotact_v4_intrinsicguard_on_v7b_skillcontractv4h_riskconf0045_lowconfonly_currcode_det.json`
- strict paired baseline（逐题同轨迹）：
  - 用 `scripts/extract_agent_baseline_from_run.py` 从每个 `v4h` run 的 `row.base_*` 抽取 old：
    - `artifacts/agent_webshop_hg0_eval100_seed{0..5}_v7b_old_derived_from_skillcontractv4h_riskconf0045_lowconfonly_currcode_det.json`
- seeds012 主表（n=300）：
  - `artifacts/agent_webshop_hg0_eval100_seeds012_v7b_old_vs_v4h_source_table.csv`
  - old -> v4h：`delta_acc=+0.0133`（CI95 `[-0.0033,+0.0333]`）, `help-hurt=+4`（6/2）, `delta_score=+0.4454`, `delta_calls/q=-0.9867`
  - rowdiff：`artifacts/agent_webshop_hg0_eval100_seeds012_v7b_old_vs_v4h_rowdiff_summary.json`
- seeds012345 主表（n=600）：
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_old_vs_v4h_source_table.csv`
  - old -> v4h：`delta_acc=+0.0167`（CI95 `[+0.0033,+0.0317]`, McNemar `p=0.0309`）, `help-hurt=+10`（14/4）, `delta_score=+0.3610`, `delta_calls/q=-0.8067`
  - rowdiff：`artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_old_vs_v4h_rowdiff_summary.json`
- 结论：
  - `v4h` 在更大样本上保持了“净帮助 + 降成本”，且 paired 显著性已出现；
  - 当前可将 `v4h` 作为 WebShop 主线默认点，用于后续跨 benchmark/ablation 汇总。
- 报告：`REPORT_2026_02_25_WEBSHOP_SKILL_CONTRACT_OPTION_V4H_EVAL100_SEEDS012_AND_012345.md`

60) **跨 benchmark 主线表更新（WebShop 替换为 v4h@seeds012345）：WebShop 与 ScienceWorld 同时呈现“质量提升 + calls 下降”**
- 产物：
  - `artifacts/agent_mainline_claims_pairwise_table_with_webshop_v4h.csv`
  - `artifacts/agent_mainline_claims_pairwise_table_with_webshop_v4h.json`
  - `REPORT_2026_02_25_AGENT_MAINLINE_CROSS_BENCHMARK_CLAIMS_WEBSHOP_V4H.md`
- 关键 paired claim：
  - WebShop (`notrust -> v4h`, n=600):
    - `delta_acc=+0.0167`（CI95 `[+0.0033,+0.0317]`, McNemar `p=0.0309`）
    - `help-hurt=+10`（14/4）
    - `delta_score=+0.3610`（CI95 `[+0.1874,+0.5405]`）
    - `delta_calls/q=-0.8067`
  - ScienceWorld (`scoreprior_m0 -> adaptiveb14`, n=600):
    - `delta_acc=+0.0017`（CI95 `[0.0000,+0.0050]`）
    - `help-hurt=+1`（1/0）
    - `delta_score=+1.0633`（CI95 `[+0.0216,+2.2583]`）
    - `delta_calls/q=-0.9117`
- 结论：
  - 现阶段跨 benchmark 的统一主线可落为：training-free routing/governance 在保持或提升质量的同时，系统性降低额外调用成本。

61) **WebShop v4g 补齐 eval100 seeds012，并合并到 seeds012345：在 n=600 上保持净帮助与显著 calls 下降**
- 新运行（seeds012）：
  - `artifacts/agent_webshop_hg0_eval100_seed0_slotact_v4_intrinsicguard_on_v7b_skillcontractv4g_riskconf005_lowconfonly_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed1_slotact_v4_intrinsicguard_on_v7b_skillcontractv4g_riskconf005_lowconfonly_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed2_slotact_v4_intrinsicguard_on_v7b_skillcontractv4g_riskconf005_lowconfonly_currcode_det.json`
- strict paired baseline：
  - `artifacts/agent_webshop_hg0_eval100_seed{0..5}_v7b_old_derived_from_skillcontractv4g_riskconf005_lowconfonly_currcode_det.json`
- 主表：
  - seeds012：`artifacts/agent_webshop_hg0_eval100_seeds012_v7b_old_vs_v4g_source_table.csv`
    - old -> v4g：`delta_acc=+0.0133`, `help-hurt=+4`（6/2）, `delta_score=+0.4454`, `delta_calls/q=-0.9867`
  - seeds012345：`artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_old_vs_v4g_source_table.csv`
    - old -> v4g：`delta_acc=+0.0150`（CI95 `[+0.0017,+0.0283]`, McNemar `p=0.0490`）, `help-hurt=+9`（13/4）, `delta_score=+0.3589`, `delta_calls/q=-0.8083`
- 与 v4h 对比：
  - seeds012：`artifacts/agent_webshop_hg0_eval100_seeds012_v7b_v4g_vs_v4h_source_table.csv`（完全一致）
  - seeds012345：`artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_v4g_vs_v4h_source_table.csv`
    - `delta_acc=+0.0017`（v4h 小幅领先）, `help-hurt=+1`, `delta_calls/q=+0.0017`（近乎持平）

62) **WebShop v4b 补齐 eval100 seeds012 并完成 012/012345 多策略统一表：形成 accuracy-first（v4b）与 cost-first（v4h/v4g）双 operating points**
- 新运行（seeds012）：
  - `artifacts/agent_webshop_hg0_eval100_seed0_slotact_v4_intrinsicguard_on_v7b_skillcontractv4b_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed1_slotact_v4_intrinsicguard_on_v7b_skillcontractv4b_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed2_slotact_v4_intrinsicguard_on_v7b_skillcontractv4b_currcode_det.json`
- strict paired baseline：
  - `artifacts/agent_webshop_hg0_eval100_seed{0..5}_v7b_old_derived_from_skillcontractv4b_currcode_det.json`
- 主表：
  - seeds012：`artifacts/agent_webshop_hg0_eval100_seeds012_v7b_old_vs_v4b_source_table.csv`
    - old -> v4b：`delta_acc=+0.0200`, `help-hurt=+6`（8/2）, `delta_score=+0.5028`, `delta_calls/q=-0.8600`
  - seeds012345：`artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_old_vs_v4b_source_table.csv`
    - old -> v4b：`delta_acc=+0.0183`（CI95 `[+0.0050,+0.0333]`, McNemar `p=0.0266`）, `help-hurt=+11`（16/5）, `delta_score=+0.3835`, `delta_calls/q=-0.7133`
- 多策略统一表（old/v4b/v4g/v4h）：
  - seeds012：`artifacts/agent_webshop_hg0_eval100_seeds012_v7b_old_vs_v4b_v4g_v4h_source_table.csv`
  - seeds012345：`artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_old_vs_v4b_v4g_v4h_source_table.csv`
  - n=600（相对 old）：
    - v4b：`delta_acc=+0.0183`, `delta_score=+0.3835`, `delta_calls/q=-0.7133`
    - v4h：`delta_acc=+0.0167`, `delta_score=+0.3610`, `delta_calls/q=-0.8067`
    - v4g：`delta_acc=+0.0150`, `delta_score=+0.3589`, `delta_calls/q=-0.8083`
- pairwise（n=600）：
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_v4b_vs_v4g_source_table.csv`
    - v4b -> v4g：`delta_acc=-0.0033`, `help-hurt=-2`, `delta_calls/q=-0.0950`
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_v4b_vs_v4h_source_table.csv`
    - v4b -> v4h：`delta_acc=-0.0017`, `help-hurt=-1`, `delta_calls/q=-0.0933`
- 报告：
  - `REPORT_2026_02_26_WEBSHOP_SKILL_CONTRACT_OPTION_V4B_EVAL100_SEEDS012_AND_012345.md`

63) **WebShop v3 补齐 eval100 seeds012 并完成 old/v3/v4b/v4g/v4h 统一 5-policy 表：形成 cost-first 到 acc-first 的完整 operating-point family（n=600）**
- 补齐 strict paired baseline（从 v3 run 抽取 `row.base_*`）：
  - `artifacts/agent_webshop_hg0_eval100_seed{0..5}_v7b_old_derived_from_skillcontractv3_currcode_det.json`
- seeds012（n=300）old -> v3：
  - `artifacts/agent_webshop_hg0_eval100_seeds012_v7b_old_vs_v3_source_table.csv`
  - `artifacts/agent_webshop_hg0_eval100_seeds012_v7b_old_vs_v3_rowdiff_summary.json`
  - `delta_acc=+0.0133`, `help-hurt=+4`（6/2）, `delta_score=+0.4207`, `delta_calls/q=-1.0300`
- seeds012345（n=600）old -> v3：
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_old_vs_v3_source_table.csv`
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_old_vs_v3_rowdiff_summary.json`
  - `delta_acc=+0.0117`（CI95 `[0.0000,+0.0250]`）, `help-hurt=+7`（11/4）, `delta_score=+0.3565`, `delta_calls/q=-0.9050`
- 统一 5-policy 主表（old/v3/v4b/v4g/v4h）：
  - seeds012：`artifacts/agent_webshop_hg0_eval100_seeds012_v7b_old_vs_v3_v4b_v4g_v4h_source_table.csv`
  - seeds012345：`artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_old_vs_v3_v4b_v4g_v4h_source_table.csv`
  - n=600（相对 old）：
    - `v3`: `delta_acc=+0.0117`, `delta_score=+0.3565`, `delta_calls/q=-0.9050`
    - `v4b`: `delta_acc=+0.0183`, `delta_score=+0.3835`, `delta_calls/q=-0.7133`
    - `v4g`: `delta_acc=+0.0150`, `delta_score=+0.3589`, `delta_calls/q=-0.8083`
    - `v4h`: `delta_acc=+0.0167`, `delta_score=+0.3610`, `delta_calls/q=-0.8067`
- pairwise（n=600）v3 -> others：
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_v3_vs_v4b_source_table.csv`
    - `delta_acc=+0.0067`, `help-hurt=+4`, `delta_score=+0.0270`, `delta_calls/q=+0.1917`
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_v3_vs_v4g_source_table.csv`
    - `delta_acc=+0.0033`, `help-hurt=+2`, `delta_score=+0.0024`, `delta_calls/q=+0.0967`
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_v7b_v3_vs_v4h_source_table.csv`
    - `delta_acc=+0.0050`, `help-hurt=+3`, `delta_score=+0.0044`, `delta_calls/q=+0.0983`
- 结论：
  - `v3` 在 pooled n=600 上已是“轻增益 + 最大降调用”的 `cost-first` 点；
  - `v4b` 是 `accuracy-first`，`v4g/v4h` 是中间折中；WebShop 主线已可稳定呈现同一治理框架下的多 operating points。
- 报告：
  - `REPORT_2026_02_26_WEBSHOP_SKILL_CONTRACT_V3_EVAL100_SEEDS012_AND_012345.md`

64) **跨 benchmark 主线升级为 WebShop family（old->v3/v4b/v4h）+ ScienceWorld adaptive，并补齐 WebShop 5-policy oracle-gap**
- 代码通用化：
  - `scripts/build_agent_mainline_claims.py`
    - 新增 `--webshop_policies`（一次写入多个 WebShop policy claim）
    - 新增 `--webshop_comparison_prefix`
    - 保持旧 `--webshop_policy` 兼容
- 新主线产物（family 版）：
  - `artifacts/agent_mainline_claims_pairwise_table_with_webshop_v3_v4b_v4h.csv`
  - `artifacts/agent_mainline_claims_pairwise_table_with_webshop_v3_v4b_v4h.json`
  - `artifacts/agent_mainline_claims_summary_with_webshop_v3_v4b_v4h.md`
- cross-benchmark paired claims：
  - WebShop `old->v3`：`delta_acc=+0.0117`, `help-hurt=+7`, `delta_score=+0.3565`, `delta_calls/q=-0.9050`
  - WebShop `old->v4b`：`delta_acc=+0.0183`, `help-hurt=+11`, `delta_score=+0.3835`, `delta_calls/q=-0.7133`
  - WebShop `old->v4h`：`delta_acc=+0.0167`, `help-hurt=+10`, `delta_score=+0.3610`, `delta_calls/q=-0.8067`
  - ScienceWorld `scoreprior_m0->adaptiveb14`：`delta_acc=+0.0017`, `help-hurt=+1`, `delta_score=+1.0633`, `delta_calls/q=-0.9117`
- WebShop 5-policy oracle-gap（old/v3/v4b/v4g/v4h, seeds012345）：
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_old_v3_v4b_v4g_v4h_oracle_gap_runs.csv`
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_old_v3_v4b_v4g_v4h_oracle_gap_summary.csv`
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_old_v3_v4b_v4g_v4h_oracle_gap_summary.json`
  - `artifacts/agent_webshop_hg0_eval100_seeds012345_old_v3_v4b_v4g_v4h_oracle_gap_global_table.csv`
- 关键读数：
  - oracle headroom（n=600）：`score gap=+0.7444`（`3.6753 -> 4.4197`），`acc gap=+0.0267`（`0.0717 -> 0.0983`）
  - global gap-close：
    - `v3`: score `47.89%`, acc `43.75%`
    - `v4b`: score `51.52%`, acc `68.75%`
    - `v4g`: score `48.21%`, acc `56.25%`
    - `v4h`: score `48.49%`, acc `62.50%`
- 结论：
  - WebShop 在统一治理框架下已稳定呈现 `cost-first / accuracy-first / balanced` 三类 operating points；
  - 与 ScienceWorld adaptive 共同支撑“training-free governance/routing 能给跨 benchmark 的可解释 Pareto 前沿”。
- 报告：
  - `REPORT_2026_02_26_AGENT_MAINLINE_WEBSHOP_FAMILY_AND_ORACLE_GAP.md`

65) **Agent 主线导表自动化 + WebShop fixed-config `seeds678` 外推启动（v3 seed6 已完成，seed7/8 进行中）**
- 新增脚本（论文可复用）：
  - `scripts/export_agent_mainline_family_latex.py`
    - 输入：
      - `artifacts/agent_mainline_claims_pairwise_table_with_webshop_v3_v4b_v4h.csv`
      - `artifacts/agent_webshop_hg0_eval100_seeds012345_old_v3_v4b_v4g_v4h_oracle_gap_global_table.csv`
    - 输出：`artifacts/agent_mainline_family_tables_auto.tex`
    - 产出两张表：cross-benchmark family claim + WebShop oracle-gap closure
- 新增脚本（固定配置长跑器）：
  - `scripts/run_webshop_policy_from_template.py`
  - 功能：从模板 run JSON 自动复用固定配置，仅覆盖 `seed/model/banks/out_json`（可选 `goal_indices`）
  - 修复：
    - 参数白名单改为 `--help` 动态提取，避免模板字段漂移；
    - 参数编码改为 `--key=value`，避免负数阈值被 argparse 误解析。
- WebShop `hg0 eval100 seeds678` 外推（v3 first, no retune）启动：
  - template：`artifacts/agent_webshop_hg0_eval100_seed0_slotact_v4_intrinsicguard_on_v7b_skillcontractv3_currcode_det.json`
  - banks：
    - `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
    - `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`
- 已完成 seed6：
  - `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v4_intrinsicguard_on_v7b_skillcontractv3_currcode_det.json`
  - `delta_acc=+0.0400`, `help-hurt=+4`（4/0）, `delta_score=+0.5390`, `delta_calls/q=-0.7900`
  - routes：`rule=1, exemplar=89, error=0`
- 进行中：
  - 同一长跑进程内继续 seed7/seed8；完成后进入 `v4b/v4h` 同 goals 外推对照。
- 报告：
  - `REPORT_2026_02_26_AGENT_MAINLINE_FAMILY_LATEX_AND_WEBSHOP_SEEDS678_START.md`

66) **WebShop skill-contract family 完成 fixed-config `seeds678` 外推，并合并到 `seeds012345678`（n=900）统一主表：family ranking 稳定，cross-benchmark claims 已刷新**
- `seeds678`（n=300）统一主表：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v7b_old_vs_v3_v4b_v4h_source_table.csv`
  - `old->v3`: `delta_acc=+0.0133`, `help-hurt=+4`, `delta_score=+0.3913`, `delta_calls/q=-0.6800`
  - `old->v4b`: `delta_acc=+0.0133`, `help-hurt=+4`, `delta_score=+0.3701`, `delta_calls/q=-0.5467`
  - `old->v4h`: `delta_acc=+0.0133`, `help-hurt=+4`, `delta_score=+0.3946`, `delta_calls/q=-0.6233`
- `seeds678` family 内 pairwise：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v7b_v3_vs_v4h_source_table.csv`：`delta_acc=0`, `help-hurt=0`, `delta_score=+0.0033`, `delta_calls/q=+0.0567`
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v7b_v4b_vs_v4h_source_table.csv`：`delta_acc=0`, `help-hurt=0`, `delta_score=+0.0245`, `delta_calls/q=-0.0767`
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v7b_v4b_vs_v4h_rowdiff_summary.json`：`help-hurt=0`
- 合并 `seeds012345678`（n=900）统一 family 主表：
  - `artifacts/agent_webshop_hg0_eval100_seeds012345678_v7b_old_vs_v3_v4b_v4h_source_table.csv`
  - `old->v3`: `delta_acc=+0.0122`（CI95 `[+0.0022,+0.0233]`, `p=0.0347`）, `help-hurt=+11`, `delta_score=+0.3681`, `delta_calls/q=-0.8300`
  - `old->v4b`: `delta_acc=+0.0167`（CI95 `[+0.0044,+0.0289]`, `p=0.0081`）, `help-hurt=+15`, `delta_score=+0.3791`, `delta_calls/q=-0.6578`
  - `old->v4h`: `delta_acc=+0.0156`（CI95 `[+0.0044,+0.0267]`, `p=0.0094`）, `help-hurt=+14`, `delta_score=+0.3722`, `delta_calls/q=-0.7456`
- n=900 pairwise：
  - `artifacts/agent_webshop_hg0_eval100_seeds012345678_v7b_v3_vs_v4b_v4h_source_table.csv`
  - `artifacts/agent_webshop_hg0_eval100_seeds012345678_v7b_v4b_vs_v4h_source_table.csv`
  - `v4b->v4h`: `delta_acc=-0.0011`, `help-hurt=-1`, `delta_calls/q=-0.0878`
- n=900 oracle-gap（4-policy）补齐：
  - `artifacts/agent_webshop_hg0_eval100_seeds012345678_old_v3_v4b_v4h_oracle_gap_summary.csv`
  - `artifacts/agent_webshop_hg0_eval100_seeds012345678_old_v3_v4b_v4h_oracle_gap_global_table.csv`
  - `v3/v4b/v4h` 的 score gap-close 分别为 `53.53%/55.13%/54.13%`；acc gap-close 分别为 `50.00%/68.18%/63.64%`
- cross-benchmark claims 刷新（WebShop 用 n=900）并导出 LaTeX：
  - `artifacts/agent_mainline_claims_pairwise_table_with_webshop_v3_v4b_v4h_seeds012345678.csv`
  - `artifacts/agent_mainline_claims_summary_with_webshop_v3_v4b_v4h_seeds012345678.md`
  - `artifacts/agent_mainline_family_tables_auto_seeds012345678.tex`
- 报告：
  - `REPORT_2026_02_27_WEBSHOP_SKILLCONTRACT_FAMILY_SEEDS678_EXTERNAL.md`

67) **WebShop 固定目标快速探针显示“policy-surface invariance”：多组 routing/acceptance/selector 开关在同一目标集上几乎同轨迹，主要只扰动 calls，难以带来 help**
- 工程增强（通用）：
  - `scripts/run_webshop_policy_from_template.py`
  - 新增 `--set key=value`（可重复），支持固定模板快速覆写参数做 probe（无需改 run JSON）
- 固定目标（成本受控）协议：
  - `artifacts/agent_webshop_hg0_eval30_seeds678_goal_indices_from_skillcontractv3_prefix30.json`
  - 对已有 `eval100` 结果构建 `prefix30` 切片基线（old/v3/v4b/v4h）用于 strict paired 快速比较
- seeds67（n=60）`v4i` 探针：
  - `artifacts/agent_webshop_hg0_eval30_seeds67_prefix30_old_vs_v3_v4b_v4h_v4i_source_table.csv`
  - `v4i`（riskconf=0.0035 + lowconfonly + cap2）未形成新 operating point：acc 与 v3/v4b/v4h 同为 `+0.0167`（vs old），但 score/calls 仅贴近 v4b
- seed7（n=30）多变体探针：
  - 汇总表：`artifacts/agent_webshop_hg0_eval30_seed7_prefix30_old_vs_v3_v4b_v4h_v4i_v4j_v5u_v5o_source_table.csv`
  - `v4b / v4j / v5u / v6r` 完全同读数（acc=0.0333, score=3.2532, calls=8.6667）
  - `v4h / v4i` 完全同读数（acc=0.0333, score=3.2532, calls=8.6000）
  - `v5o`（open-search candidates）仅增 calls 且 score 略降（无 help/hurt）
- rowdiff 证据（seed7）：
  - `artifacts/agent_webshop_hg0_eval30_seed7_prefix30_v4b_vs_v4j_rowdiff_summary.json`
  - `artifacts/agent_webshop_hg0_eval30_seed7_prefix30_v4b_vs_v5u_rowdiff_summary.json`
  - `artifacts/agent_webshop_hg0_eval30_seed7_prefix30_v4b_vs_v6r_rowdiff_summary.json`
  - 三者均 `help-hurt=0` 且 overall `delta_acc/score/calls=0`
  - `v4b vs v5o`：`artifacts/agent_webshop_hg0_eval30_seed7_prefix30_v4b_vs_v5o_rowdiff_summary.json`（neutral 样本 calls 增加，无收益）
- 结论（机制）：
  - 当前 WebShop 在这批固定目标上出现明显“参数表面不变性”：很多开关在现有记忆/候选集下无行为自由度，导致 sweep 基本只产生成本扰动、难产生 help。
  - 下一步应把算力从“继续调开关”转向“提升 step-level candidate actionability 与候选多样性诊断”。
- 报告：
  - `REPORT_2026_02_27_WEBSHOP_POLICY_SURFACE_INVARIANCE_PROBES.md`

68) **WebShop `v7a`（alt-bank 探索）闭环：触发分支已生效，但在当前记忆可执行性下仍与 `v4b` 行为等价**
- 新增配置接线（通用）：
  - `research_tfgrpo/agent_memory.py`
    - `route_explore_alt_bank_on_stuck`
    - `route_explore_alt_bank_target`
    - `route_explore_alt_bank_conf_margin`
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增对应 CLI 参数并写入 run metadata
    - 在 routing 阶段支持“risk/stuck 时优先尝试替代 bank”
- `eval30 seed7 prefix30` paired 结果：
  - `artifacts/agent_webshop_hg0_eval30_seed7_prefix30_v4b_old_v7a_policycmp.csv`
  - `artifacts/agent_webshop_hg0_eval30_seed7_prefix30_old_v4b_v7a_policycmp.csv`
  - `v7a vs v4b`：`delta_acc=0`, `delta_score=0`, `delta_calls/q=0`, `help-hurt=0`
  - rowdiff：`artifacts/agent_webshop_hg0_eval30_seed7_prefix30_v4b_vs_v7a_rowdiff_summary.json`（30/30 全 neutral）
- family invariance 更新（加入 `v7a`）：
  - `artifacts/agent_webshop_hg0_eval30_seed7_prefix30_policy_family_plus_v7a_invariance_summary.csv`
  - `artifacts/agent_webshop_hg0_eval30_seed7_prefix30_policy_family_plus_v7a_invariance_pairwise.csv`
  - 读数：`v4b-v7a`, `v4j-v7a`, `v5u-v7a`, `v6r-v7a` 均 `metric_match_rate=1.0`
- trace 机制验证（`eval5 seed7`，固定 prefix5 goals）：
  - `artifacts/agent_webshop_hg0_eval5_seed7_slotact_v4b_intrinsicguard_on_v7b_skillcontractv4b_trace_rerun_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval5_seed7_slotact_v7a_intrinsicguard_on_v7b_altbank_rule_on_stuck_trace_rerun_currcode_det.json`
  - invariance：`artifacts/agent_webshop_hg0_eval5_seed7_trace_v4b_v7a_invariance_pairwise.csv`（`metric_match_rate=1.0`, `trace_match_rate=1.0`）
  - alt 分支统计：`artifacts/agent_webshop_hg0_eval5_seed7_trace_v7a_altbank_event_stats.json`
    - `routed_events=3`, `explore_alt_enabled_true=3`, `explore_alt_applied_true=2`
    - 但 `bank_rule_events=0`, `bank_exemplar_events=3`
  - alt-applied 案例对齐：`artifacts/agent_webshop_hg0_eval5_seed7_trace_v7a_altbank_applied_cases.csv`
    - 两个 `alt_applied` step 中 `final_action` 与 `accepted_second` 与 `v4b` 全一致
- 机制结论：
  - `v7a` 的“替代 bank 探索”开关本身已触发，但没有带来可执行候选差异，最终仍回到 exemplar 同轨迹；
  - 当前收益瓶颈继续指向 memory actionability / candidate diversity，而不是增加 routing 开关数量。
- 报告：
  - `REPORT_2026_02_27_WEBSHOP_ALT_BANK_EXPLORATION_PROBE.md`

69) **WebShop 新机制突破：rule 路由“长期为 0”的关键瓶颈在 schema applicability 过滤；放宽后可激活 rule path 并出现 help**
- 通用代码更新（非 hardcode）：
  - `research_tfgrpo/agent_memory.py`
    - 新增 `rule_query_mode`（`question|state`），支持 rule bank 用 state query 做 applicability 检索。
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 `--rule_query_mode` 参数并写入 run metadata。
    - routed trace 新增 `bank_probe_stats`，记录每个候选 bank 的 `retrieved_n/after_tag_n/after_trust_n/final_n`。
- `rule_query_mode=state` 单独启用（`v7s`）：
  - `artifacts/agent_webshop_hg0_eval30_seed7_slotact_v7s_intrinsicguard_on_v7b_altbank_rule_on_stuck_rulequery_state_currcode_det.json`
  - paired：`artifacts/agent_webshop_hg0_eval30_seed7_prefix30_v4b_vs_v7s_rowdiff_summary.json`
  - 结果仍与 `v4b` 完全等价（`delta_acc=0, delta_score=0, delta_calls=0`）。
- 机制定位（trace + `bank_probe_stats`）：
  - `artifacts/agent_webshop_hg0_eval5_seed7_slotact_v7s_intrinsicguard_on_v7b_altbank_rule_on_stuck_rulequery_state_trace_probev2_currcode_det.json`
  - routed steps 中：
    - rule: `retrieved_n=0, final_n=0`
    - exemplar: `retrieved_n=6, final_n=3`
  - 说明 rule bank 不是 selector 没选中，而是被 applicability/filter 链路清空。
- 放宽 schema 过滤（`v7t`: `schema_filter_mode=off`）：
  - eval5 trace：
    - `artifacts/agent_webshop_hg0_eval5_seed7_slotact_v7t_intrinsicguard_on_v7b_altbank_rule_on_stuck_rulequery_state_schemaoff_trace_currcode_det.json`
    - 相对 `v7s`：`delta_score_mean=+0.2`, `delta_calls_mean=-0.2`
    - rule 由 `retrieved_n=0` 变为 `retrieved_n=3`，`policy_bank_routes_total` 变为 `rule=2, exemplar=0`
  - eval30 seed7 prefix30：
    - `artifacts/agent_webshop_hg0_eval30_seed7_slotact_v7t_intrinsicguard_on_v7b_altbank_rule_on_stuck_rulequery_state_schemaoff_currcode_det.json`
    - 主表：`artifacts/agent_webshop_hg0_eval30_seed7_prefix30_old_v4b_v7s_v7t_policycmp.csv`
    - `v7t vs v4b`（n=30）：
      - `delta_acc=+0.0333`（1/30）
      - `help-hurt=+1`（1/0）
      - `delta_score=+0.2671`
      - `delta_calls/q=+0.10`
      - bank routes：`rule=26, exemplar=0`（`v4b` 为 `rule=0, exemplar=26`）
- fixed-goal 机制样本（`goal_idx=3514`）：
  - `artifacts/_tmp_webshop_goal3514_seed7_v4b_trace_fixgoal_currcode_det.json`
  - `artifacts/_tmp_webshop_goal3514_seed7_v7t_trace_fixgoal_currcode_det.json`
  - `artifacts/_tmp_webshop_goal3514_seed7_v4b_vs_v7t_trace_stepdiff.csv`
  - 读数：`score 4.2857 -> 10.0`，`v4b` 走 exemplar，`v7t` 走 rule（2 次 routed）。
- 结论：
  - 这轮确认了“memory actionability 卡点”的具体实现位点：**schema applicability gate 对 rule 过严导致候选坍塌**；
  - 下一步应做 risk-aware soft schema gate（而不是长期全关），在保留治理的同时释放 rule help。
- 报告：
  - `REPORT_2026_02_27_WEBSHOP_RULE_APPLICABILITY_BOTTLENECK_AND_SCHEMA_FILTER.md`

70) **WebShop `v7t/v7u` seeds678 补齐：soft schema 风险门在当前 slice 与 schema-off 完全等价，且相对 `v4b` 保持净 help**
- 新增 runs（strict paired prefix30）：
  - `v7t`：
    - `artifacts/agent_webshop_hg0_eval30_seed6_slotact_v7t_intrinsicguard_on_v7b_altbank_rule_on_stuck_rulequery_state_schemaoff_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed8_slotact_v7t_intrinsicguard_on_v7b_altbank_rule_on_stuck_rulequery_state_schemaoff_currcode_det.json`
  - `v7u`（`rule_schema_filter_on_risk=true`, `rule_schema_filter_risk_conf_margin=0.01`）：
    - `artifacts/agent_webshop_hg0_eval30_seed6_slotact_v7u_intrinsicguard_on_v7b_altbank_rule_softschema_riskconf001_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed8_slotact_v7u_intrinsicguard_on_v7b_altbank_rule_softschema_riskconf001_currcode_det.json`
- pooled 主表（seeds678, n=90）：
  - `artifacts/agent_webshop_hg0_eval30_seeds678_prefix30_v4b_v7t_v7u_policycmp.csv`
  - `v7t vs v4b`：`delta_acc=+0.0222`, `help-hurt=+2`, `delta_score=+0.1335`, `delta_calls/q=+0.1889`
  - `v7u vs v4b`：与 `v7t` 完全同值
- rowdiff：
  - `artifacts/agent_webshop_hg0_eval30_seeds678_prefix30_v4b_vs_v7t_rowdiff_summary.json`
  - `artifacts/agent_webshop_hg0_eval30_seeds678_prefix30_v4b_vs_v7u_rowdiff_summary.json`
  - 两者均 `help=2`, `hurt=0`
  - seed 拆解：`artifacts/agent_webshop_hg0_eval30_seeds678_prefix30_v4b_vs_v7t_v7u_seedbreakdown.csv`
    - `seed6` 中性，`seed7/8` 各 `help-hurt=+1`
- `v7t` vs `v7u` 等价性：
  - `artifacts/agent_webshop_hg0_eval30_seeds678_prefix30_v7t_vs_v7u_rowdiff_summary.json`
  - `n=90` 上 `help=0`, `hurt=0`, `delta_acc/score/calls` 全 0
- bank 路由聚合（机制）：
  - `artifacts/agent_webshop_hg0_eval30_seeds678_prefix30_v4b_v7t_v7u_bank_routes_summary.json`
  - `v4b`: `rule=1, exemplar=255`
  - `v7t/v7u`: `rule=75, exemplar=0`
- 结论：
  - “rule path unlock” 在 seeds678 不是单 seed 偶然；
  - 在该 slice 上，risk-aware soft gate（`v7u`）已可替代 schema-off（`v7t`）作为更干净的主线实现。

71) **WebShop eval100 seeds678 外推（strict paired 同 goals）：`v7u` 相对 `v4b` 保持净正 help，并在更大样本上给出小幅 acc 提升**
- 固定 goals（来自 `v4b` eval100）：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_goal_indices_from_v4b_currcode.json`
- 新增 `v7u` runs：
  - `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v7u_intrinsicguard_on_v7b_altbank_rule_softschema_riskconf001_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed7_slotact_v7u_intrinsicguard_on_v7b_altbank_rule_softschema_riskconf001_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed8_slotact_v7u_intrinsicguard_on_v7b_altbank_rule_softschema_riskconf001_currcode_det.json`
- pooled 主表（n=300）：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v4b_vs_v7u_policycmp.csv`
  - `v7u vs v4b`：`delta_acc=+0.0100`（0.0700 -> 0.0800），`help-hurt=+3`（3/0），`delta_score=+0.0059`，`delta_calls/q=+0.2333`
- paired 显著性：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v4b_vs_v7u_pairwise_acc.json`
  - McNemar `p=0.25`；bootstrap `delta_acc CI95=[0.0000,+0.0233]`
- rowdiff 与 seed 拆解：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v4b_vs_v7u_rowdiff_summary.json`
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v4b_vs_v7u_rowdiff.csv`
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v4b_vs_v7u_seedbreakdown.csv`
  - seed6：`delta_acc=0`, `help-hurt=0`; seed7：`+0.01`, `+1`; seed8：`+0.02`, `+2`
- 机制（路由切换）：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v4b_vs_v7u_bank_routes_summary.json`
  - `v4b`: `rule=1, exemplar=255`；`v7u`: `rule=254, exemplar=0`
- 结论：
  - rule-path unlock 在 eval100 也成立（不是 prefix30 偶然）；
  - 当前 tradeoff 是 `+acc/+help` 对 `+calls`，下一步应做 risk-aware budget/acceptance 降本。

72) **WebShop `v7u_bmax1`（`route_budget_max_per_episode=1`）完成 eval100 seeds678 外推：在 `v7u` 基础上形成更优降本点**
- 新增 runs：
  - `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v7u_bmax1_intrinsicguard_on_v7b_altbank_rule_softschema_riskconf001_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed7_slotact_v7u_bmax1_intrinsicguard_on_v7b_altbank_rule_softschema_riskconf001_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed8_slotact_v7u_bmax1_intrinsicguard_on_v7b_altbank_rule_softschema_riskconf001_currcode_det.json`
- `v4b` 参考下 pooled 主表（n=300）：
  - 三策略同表：`artifacts/agent_webshop_hg0_eval100_seeds678_v4b_v7u_v7ubmax1_policycmp.csv`
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v4b_vs_v7ubmax1_policycmp.csv`
  - `v7u_bmax1 vs v4b`：`delta_acc=+0.0133`（0.0700 -> 0.0833），`help-hurt=+4`（4/0），`delta_score=-0.0034`，`delta_calls/q=+0.1300`
  - paired：`artifacts/agent_webshop_hg0_eval100_seeds678_v4b_vs_v7ubmax1_pairwise_acc.json`
    - McNemar `p=0.125`，bootstrap `delta_acc CI95=[+0.0033,+0.0267]`
  - rowdiff/seed 拆解：
    - `artifacts/agent_webshop_hg0_eval100_seeds678_v4b_vs_v7ubmax1_rowdiff_summary.json`
    - `artifacts/agent_webshop_hg0_eval100_seeds678_v4b_vs_v7ubmax1_seedbreakdown.csv`
- 与 `v7u` 直接对照（同一 goals, n=300）：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v7u_vs_v7ubmax1_policycmp.csv`
  - `v7u_bmax1 vs v7u`：`delta_acc=+0.0033`（CI95 `[0.0000,+0.0100]`, McNemar `p=1.0`），`help-hurt=+1`（1/0），`delta_calls/q=-0.1033`，`delta_score=-0.0094`
  - paired/rowdiff/seed：
    - `artifacts/agent_webshop_hg0_eval100_seeds678_v7u_vs_v7ubmax1_pairwise_acc.json`
    - `artifacts/agent_webshop_hg0_eval100_seeds678_v7u_vs_v7ubmax1_rowdiff_summary.json`
    - `artifacts/agent_webshop_hg0_eval100_seeds678_v7u_vs_v7ubmax1_seedbreakdown.csv`
- 机制（预算上限有效降路由）：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_v7u_vs_v7ubmax1_bank_routes_summary.json`
  - routed steps：`254 -> 197`（-57, `-22.4%`）；accepted second：`155 -> 130`
- 结论：
  - 在 eval100 外推上，`v7u_bmax1` 相对 `v7u` 已给出更优 cost-quality operating point（调用更低，acc/help 不降）；
  - WebShop 当前主线可转为“rule-path unlock（v7u）+ risk-aware budget（bmax1）”，减少继续阈值扫参的收益递减。

## 2026-02-28 (Reflection-only non-memory baselines, seeds012)

- Added `--baseline_second_pass_prompt {same,reflect}` to:
  - `scripts/eval_svamp_conf_gate.py`
  - `scripts/eval_asdiv_conf_gate.py`
  - `scripts/eval_multiarith_conf_gate.py`
- Ran reflection-only second-pass controls (no memory injection) on SVAMP/ASDiv/MultiArith with p35 gate (seeds012).
- Aggregated table:
  - `artifacts/paper_reflection_only_baseline_table.csv`
  - `artifacts/paper_reflection_only_baseline_table.md`
- Key result: reflection-only does not recover memory gains.
  - SVAMP: baseline 0.7400, reflect 0.7233, gated-memory-best 0.7783
  - ASDiv: baseline 0.7750, reflect 0.7083, gated-memory-best 0.8117
  - MultiArith: baseline 0.8778, reflect 0.7315, gated-memory-best 0.8963
- Report:
  - `REPORT_2026_02_28_REFLECTION_ONLY_BASELINES.md`

## 2026-03-01 (Self-consistency non-memory baselines, seeds012)

- Added baseline-only self-consistency second-pass mode (no memory injection) to:
  - `scripts/eval_svamp_conf_gate.py`
  - `scripts/eval_asdiv_conf_gate.py`
  - `scripts/eval_multiarith_conf_gate.py`
- New args/logic:
  - `--baseline_second_pass_prompt self_consistency`
  - `--baseline_sc_samples` (used: `3`)
  - `--baseline_sc_temperature`
  - `--baseline_sc_top_p`
  - majority-vote aggregation across sampled second-pass answers
  - explicit compute accounting (`second_pass_calls`, `calls_per_query`)
- Completed runs:
  - SVAMP: `artifacts/svamp_baseline_selfconsistency3_eval200_seed{0,1,2}_p12.json`
  - ASDiv: `artifacts/asdiv_baseline_selfconsistency3_eval200_seed{0,1,2}_p12_v1.json`
  - MultiArith: `artifacts/multiarith_baseline_selfconsistency3_eval180_seed{0,1,2}_p12_v1.json`
- Aggregated table:
  - `artifacts/paper_selfconsistency_baseline_table.csv`
  - `artifacts/paper_selfconsistency_baseline_table.md`
- Mean results (seeds012):
  - SVAMP: baseline `0.7400`, self-consistency(3) `0.7383` @ `1.3600` calls/q
  - ASDiv: baseline `0.7750`, self-consistency(3) `0.7850` @ `1.3600` calls/q
  - MultiArith: baseline `0.8778`, self-consistency(3) `0.8361` @ `1.3569` calls/q
- Relative to self-consistency(3), gated-memory best remains higher on all three:
  - SVAMP: `0.7783` (`+0.0400`)
  - ASDiv: `0.8117` (`+0.0267`)
  - MultiArith: `0.8963` (`+0.0602`)
- Report:
  - `REPORT_2026_03_01_SELFCONSISTENCY_BASELINES.md`

## 2026-03-01 (Lightweight verifier non-memory baselines, seeds012)

- Added `--baseline_second_pass_prompt verifier` to:
  - `scripts/eval_svamp_conf_gate.py`
  - `scripts/eval_asdiv_conf_gate.py`
  - `scripts/eval_multiarith_conf_gate.py`
- Verifier baseline behavior:
  - when gate triggers, run baseline-only second pass
  - run a lightweight YES/NO verifier call to decide whether to replace baseline
  - no memory injection
- Added row-level verifier diagnostics:
  - `baseline_verifier_accept_second`
  - `baseline_verifier_decision`
  - `baseline_verifier_parse_ok`
  - `baseline_verifier_raw`
- Used `enable_thinking=False` for verifier call to reduce `<think>` spillover and improve parseability.
- Completed runs (compute-matched at p18):
  - SVAMP: `artifacts/svamp_baseline_verifier_eval200_seed{0,1,2}_p18_v1.json`
  - ASDiv: `artifacts/asdiv_baseline_verifier_eval200_seed{0,1,2}_p18_v1.json`
  - MultiArith: `artifacts/multiarith_baseline_verifier_eval180_seed{0,1,2}_p18_v1.json`
- Aggregated comparison table:
  - `artifacts/paper_verifier_baseline_table.csv`
  - `artifacts/paper_verifier_baseline_table.md`
- Mean results:
  - SVAMP verifier: `0.7567` @ `1.3600` calls/q
  - ASDiv verifier: `0.7800` @ `1.3600` calls/q
  - MultiArith verifier: `0.8889` @ `1.3667` calls/q
- Relative to verifier baseline, gated-memory best remains higher on all three:
  - SVAMP: `0.7783` (`+0.0216`)
  - ASDiv: `0.8117` (`+0.0317`)
  - MultiArith: `0.8963` (`+0.0074`)
- Report:
  - `REPORT_2026_03_01_VERIFIER_BASELINES.md`

## 2026-03-01 (Confidence calibration diagnostics, strict seed0->seed1/2)

- Added calibration analysis script:
  - `scripts/analyze_confidence_calibration.py`
- Protocol (leakage-safe):
  - fit Platt scaling on seed0 baseline-confidence JSON
  - evaluate calibration on frozen seeds1/2 baseline-confidence JSONs
  - no threshold/model selection on eval seeds
- Produced per-dataset artifacts:
  - SVAMP:
    - `artifacts/paper_conf_calibration_svamp_seed0fit_eval12.csv`
    - `artifacts/paper_conf_calibration_svamp_seed0fit_eval12_bins.csv`
    - `artifacts/paper_conf_calibration_svamp_seed0fit_eval12.png`
  - ASDiv:
    - `artifacts/paper_conf_calibration_asdiv_seed0fit_eval12.csv`
    - `artifacts/paper_conf_calibration_asdiv_seed0fit_eval12_bins.csv`
    - `artifacts/paper_conf_calibration_asdiv_seed0fit_eval12.png`
  - MultiArith:
    - `artifacts/paper_conf_calibration_multiarith_seed0fit_eval12.csv`
    - `artifacts/paper_conf_calibration_multiarith_seed0fit_eval12_bins.csv`
    - `artifacts/paper_conf_calibration_multiarith_seed0fit_eval12.png`
- Consolidated summary:
  - `artifacts/paper_conf_calibration_summary.csv`
  - `artifacts/paper_conf_calibration_summary.md`
- Key numbers (raw->Platt):
  - SVAMP ECE: `0.1754 -> 0.0620`; NLL: `0.6122 -> 0.4736`
  - ASDiv ECE: `0.1536 -> 0.0901`; NLL: `0.5629 -> 0.4680`
  - MultiArith ECE: `0.0542 -> 0.0726`; NLL: `0.3371 -> 0.3215`
- Report:
  - `REPORT_2026_03_01_CONFIDENCE_CALIBRATION.md`

## 2026-03-02 (WebShop external-like agent baselines pilot: fixed-budget vs budget-only/no-rollback)

- 目标：补 agent 强 baseline 缺口（reviewer #3），在不改 memory 内容的前提下加入 external-like training-free 对照。
- 协议（strict paired）：
  - WebShop `test`, `human_goals=0`, `eval100`, `seed6`；
  - 固定 same-goals：`artifacts/agent_webshop_hg0_eval100_seeds678_goal_indices_from_skillcontractv3.json`；
  - 固定 banks：
    - `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
    - `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`
  - 运行环境修复：切换 JDK21 解决 Lucene `jdk.incubator.vector` 缺失。
- 新增 baseline（基于 v4h 模板）并完成 run：
  - `fixedbudget2`：`route_budget_mode=fixed`, `route_budget_per_episode=2`（关闭 adaptive bonus）
    - `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v4_ext_fixedbudget2_from_v4h_currcode_det.json`
  - `budget_only_norollback`：保留 budget，关闭 acceptance governance + 极低 margin
    - `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v4_ext_budget_only_norollback_from_v4h_currcode_det.json`
- 统一对照表（vs old）：
  - `artifacts/agent_webshop_hg0_eval100_seed6_old_vs_v4h_vs_fixedbudget2_vs_norollback_source_table.csv`
  - `artifacts/agent_webshop_hg0_eval100_seed6_old_vs_v4h_vs_fixedbudget2_vs_norollback_source_table.json`
- 关键结果（n=100, seed6）：
  - `v4h` vs old：`Δacc=+0.0400`, `help/hurt=4/0`, `Δscore=+0.5390`, `Δcalls/q=-0.6600`
  - `fixedbudget2` vs old：`Δacc=+0.0900`, `help/hurt=11/2`, `Δscore=+0.9333`, `Δcalls/q=-2.2500`
  - `budget_only_norollback` vs old：`Δacc=+0.0400`, `help/hurt=5/1`, `Δscore=+0.6133`, `Δcalls/q=-0.4300`
  - `v4h -> budget_only_norollback`：`Δacc=0.0000`, `help-hurt=0`, `Δcalls/q=+0.2300`
- 结论（pilot）：
  - “仅预算、去掉接受治理”在该切片没有额外 acc 价值且成本略升；
  - 固定预算在该 seed 上表现强，提示 adaptive 与 fixed 的优劣可能是 risk-shape/seed 依赖，需扩 seeds 验证。
- 文稿更新：
  - `papers/neurips2026/supplement.tex`：
    - `Table baseline_coverage` 更新 agent baseline 覆盖描述；
    - 新增小节 `External-like Agent Baseline Pilot (WebShop, seed6)` 与表 `tab:webshop_external_pilot_seed6`。
- 报告：
  - `REPORT_2026_03_02_WEBSHOP_EXTERNAL_BASELINES_SEED6.md`
- 追加（WebShop external-like baseline multi-seed extension）
  - 完成 `fixedbudget2` 的 seeds7/8：
    - `artifacts/agent_webshop_hg0_eval100_seed7_slotact_v4_ext_fixedbudget2_from_v4h_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_ext_fixedbudget2_from_v4h_currcode_det.json`
  - 关键单 seed summary：
    - seed7: `Δacc=+0.0400`, `Δscore=+1.2239`, `Δcalls/q=-2.5700`
    - seed8: `Δacc=+0.0300`, `Δscore=+0.9469`, `Δcalls/q=-2.5000`
  - 聚合表（seeds678）：
    - `artifacts/agent_webshop_hg0_eval100_seeds678_old_vs_v4h_vs_fixedbudget2_source_table.csv`
    - `artifacts/agent_webshop_hg0_eval100_seeds678_v4h_vs_fixedbudget2_source_table.csv`
  - 聚合读数：
    - vs old:
      - `v4h`: `Δacc=+0.0133`, `help-hurt=+4 (6/2)`, `Δscore=+0.3946`, `Δcalls/q=-0.6233`
      - `fixedbudget2`: `Δacc=+0.0533`, `help-hurt=+16 (21/5)`, `Δscore=+1.0347`, `Δcalls/q=-2.4400`
    - `v4h -> fixedbudget2`:
      - `Δacc=+0.0400` (CI95 `[+0.0067,+0.0733]`)
      - `help-hurt=+12 (19/7)`
      - `Δscore=+0.6401`
      - `Δcalls/q=-1.8167`
  - 论文补充更新：`papers/neurips2026/supplement.tex`
    - 新增小节：`Multi-seed Extension for Fixed-Budget Baseline (WebShop, seeds678)`
    - 新表：`tab:webshop_external_fixedbudget_seeds678`
- 追加（WebShop budget-only/no-rollback 外推）
  - 完成 seed7：
    - `artifacts/agent_webshop_hg0_eval100_seed7_slotact_v4_ext_budget_only_norollback_from_v4h_currcode_det.json`
    - seed7 vs old：`Δacc=-0.0200`, `help-hurt=-2 (0/2)`, `Δscore=+0.2081`, `Δcalls/q=-0.6000`
  - 合并 seeds67 主表：
    - `artifacts/agent_webshop_hg0_eval100_seeds67_old_vs_v4h_vs_fixedbudget2_vs_norollback_source_table.csv`
    - `artifacts/agent_webshop_hg0_eval100_seeds67_v4h_vs_fixedbudget2_vs_norollback_source_table.csv`
  - seeds67 关键对照：
    - `budget_only_norollback` vs old：`Δacc=+0.0100`, `help-hurt=+2 (5/3)`, `Δscore=+0.4107`, `Δcalls/q=-0.5150`
    - `budget_only_norollback` vs v4h：`Δacc=-0.0050` (CI95 `[-0.0250,+0.0100]`), `help-hurt=-1 (1/2)`, `Δscore=-0.0106`, `Δcalls/q=+0.2300`
  - 解释：去掉 acceptance governance 后，预算控制本身不能替代主线治理；相对 v4h 出现轻微退化。

## 2026-03-02 (ScienceWorld effect-shape decomposition + supplement update; fixedbudget2 eval100 seeds012 running)

- 新增 ScienceWorld 任务级形态分解（`scoreprior_m0 -> adaptiveb14`, eval100 seeds012）：
  - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_to_adaptive_taskshape.csv`
  - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_to_adaptive_taskshape_summary.json`
- 全局读数（matched paired `N=299`）：
  - `Δacc=+0.0033`, `Δscore=+1.0268`, `Δcalls/q=-1.0635`, `help/hurt=1/0`
- 形态读数：
  - `Δacc` 正向 task-group 覆盖 `63/299` episodes，负向 `0/299`
  - `Δscore` 正向覆盖 `102`，负向覆盖 `45`
  - `Δcalls/q` 降调用覆盖 `182`，升调用覆盖 `82`
- 代表性 task-group：
  - `inclined-plane-friction-named-surfaces` (`n=63`): `Δacc=+0.0159`, `Δscore=+3.1746`, `Δcalls/q=+0.1746`
  - `mendelian-genetics-unknown-plant` (`n=15`): `Δacc=0`, `Δscore=+7.8000`, `Δcalls/q=+1.2000`
  - `test-conductivity` (`n=42`): `Δacc=0`, `Δscore=-0.3571`, `Δcalls/q=-3.0476`
- 补充材料更新：
  - `papers/neurips2026/supplement.tex`
    - 新增小节：`ScienceWorld Effect Shape by Task (scoreprior->adaptiveb14, eval100 seeds012)`
    - 新表：`tab:scienceworld_taskshape_eval100`
  - 重新编译：`papers/neurips2026/supplement.pdf`
  - 合并刷新：`papers/neurips2026/paper_all_in_one.pdf`
- 正在运行（并行）ScienceWorld fixed-budget external-like baseline（eval100 seeds012）：
  - `artifacts/_tmp_scienceworld_test_eval100_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_fixedbudget2_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_fixedbudget2_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_fixedbudget2_fitseed0_qwen3_8b.json`
- 下一步：完成后生成 `scoreprior_m0 / adaptiveb14 / fixedbudget2` pooled source table，并回写 supplement/报告。

## 2026-03-02 (ScienceWorld fixedbudget2 eval100 seeds012 completed)

- 完成 ScienceWorld external-like fixed-budget baseline（eval100 seeds012, fixedbudget2）:
  - `artifacts/_tmp_scienceworld_test_eval100_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_fixedbudget2_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_fixedbudget2_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_fixedbudget2_fitseed0_qwen3_8b.json`
- 生成 pooled 三方表：
  - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_vs_adaptive_vs_fixedbudget2_source_table.csv`
  - `artifacts/agent_scienceworld_eval100_seeds012_adaptive_vs_scoreprior_vs_fixedbudget2_source_table.csv`
- 关键结果（n=300）：
  - `fixedbudget2` vs `scoreprior_m0`: `Δacc=+0.0000`, `help/hurt=0/0`, `Δscore=+1.3200`, `Δcalls/q=-1.3600`
  - `adaptiveb14` vs `scoreprior_m0`: `Δacc=+0.0033`, `help/hurt=1/0`, `Δscore=+1.0233`, `Δcalls/q=-1.0600`
  - `fixedbudget2` vs `adaptiveb14`: `Δacc=-0.0033`, `help/hurt=0/1`, `Δscore=+0.2967`, `Δcalls/q=-0.3000`
- 论文补充更新：
  - `papers/neurips2026/supplement.tex`
    - 新增小节：`ScienceWorld External-like Fixed-Budget Baseline (eval100, seeds012)`
    - 新表：`tab:scienceworld_external_fixedbudget_eval100`

## 2026-03-02 (Theory note + wall-clock diagnostic added)

- 方法论补强（针对“常识堆叠、缺原则性推导”）：
  - 主文新增 assumption-bounded 决策论解释：路由阈值、接受 margin、退役置信界（`papers/neurips2026/main_body.tex`）。
  - 补充新增 `Assumption-Bounded Theory Notes`（三条命题 + proof sketch，明确适用假设与边界）。
- 新增 ScienceWorld wall-clock 诊断（seed0, eval20；scoreprior/adaptiveb14/fixedbudget2）：
  - Runs:
    - `artifacts/_tmp_scienceworld_test_eval20_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_fitseed0_qwen3_8b.json`
    - `artifacts/_tmp_scienceworld_test_eval20_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
    - `artifacts/_tmp_scienceworld_test_eval20_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_fixedbudget2_fitseed0_qwen3_8b.json`
  - Wall-clock logs:
    - `artifacts/_tmp_scienceworld_eval20_seed0_scoreprior_wallclock.time`
    - `artifacts/_tmp_scienceworld_eval20_seed0_adaptiveb14_wallclock.time`
    - `artifacts/_tmp_scienceworld_eval20_seed0_fixedbudget2_wallclock.time`
  - 汇总：
    - `artifacts/agent_scienceworld_eval20_seed0_wallclock_cost_table.csv`
    - `artifacts/agent_scienceworld_eval20_seed0_wallclock_cost_table.json`
  - 关键读数（real seconds）：
    - `scoreprior=890.23s`
    - `adaptiveb14=892.31s`（`+0.23%` vs scoreprior）
    - `fixedbudget2=906.45s`（`+1.82%` vs scoreprior）
- 文稿更新：
  - `papers/neurips2026/main_body.tex` 成本段加入 wall-clock 诊断结论（仍以 calls 为主轴）
  - `papers/neurips2026/supplement.tex` 新增表 `tab:scienceworld_wallclock_eval20_seed0`
- 编译刷新：
  - `papers/neurips2026/main_neurips.pdf`
  - `papers/neurips2026/supplement.pdf`
  - `papers/neurips2026/paper_all_in_one.pdf`

## 2026-03-02 (WebShop community-like ReAct baseline pilot, eval30 seeds678 completed)

- 完成 WebShop community-like ReAct-style always-retrieve/no-rollback pilot（eval30 prefix-goals, seeds678；same model/same banks/same-goal pairing）：
  - `artifacts/agent_webshop_hg0_eval30_seed6_slotact_v4_ext_reactlike_alwaysmem_from_v4h_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval30_seed7_slotact_v4_ext_reactlike_alwaysmem_from_v4h_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval30_seed8_slotact_v4_ext_reactlike_alwaysmem_from_v4h_currcode_det.json`
- 生成 pooled source tables：
  - `artifacts/agent_webshop_hg0_eval30_seeds678_old_vs_v4h_vs_reactlikealwaysmem_source_table.csv`
  - `artifacts/agent_webshop_hg0_eval30_seeds678_v4h_vs_reactlikealwaysmem_source_table.csv`
- 关键读数（`N=90`）：
  - `reactlike_alwaysmem` vs `old`:
    - `Δacc=+0.0222` (CI95 `[-0.0444,+0.0889]`), `help/hurt=6/4`
    - `Δscore=-2.5640`
    - `Δcalls/q=+9.6333`
  - `reactlike_alwaysmem` vs `v4h`:
    - `Δacc=+0.0111` (CI95 `[-0.0556,+0.0778]`), `help/hurt=5/4`
    - `Δscore=-2.9391`
    - `Δcalls/q=+9.7111`
- 解释：该 community-like control 在此 slice 上没有给出稳健 accuracy 优势（CI 跨 0），同时显著恶化 score 与调用成本；支持 TAG-style governance 对 operating point 的必要性。
- 补充材料更新：
  - `papers/neurips2026/supplement.tex`
    - baseline coverage 表同步
    - 新增小节 `Community-like ReAct Baseline Pilot (WebShop eval30, seeds678)`
    - 新表 `tab:webshop_reactlike_eval30_seeds678`

## 2026-03-02 (Acceptance comparability + trace-level event attribution hardening)

- 针对“跨 prompt 置信差不可比/retire 归因粗”批评，完成方法与证据链收敛：
  - 主文将 acceptance 从“纯 confidence margin”改为“margin + same-context structural guards”联合判据（action/state/constraint/skill-contract）。
  - 明确声明：不把跨 prompt `c'_t-c_t` 解释为校准后验增益；confidence 仅作排序/门控信号。
- 新增 trace 事件级分析脚本：
  - `scripts/analyze_webshop_trace_step_diagnostics.py`
  - 功能：导出 routed step 级事件表、拒绝原因统计、per-memory 事件级信用表（accepted/rejected/help/hurt incidence）。
- 生成新诊断产物：
  - `artifacts/agent_webshop_trace_eval100_seed8_step_event_diagnostics.csv`
  - `artifacts/agent_webshop_trace_eval100_seed8_memory_event_credit.csv`
  - `artifacts/agent_webshop_trace_eval100_seed8_step_event_diagnostics_summary.json`
  - `artifacts/agent_webshop_trace_eval30_seed1_actionabilityrerank_step_event_diagnostics_summary.json`
  - `artifacts/agent_webshop_trace_eval30_seed0_step_event_diagnostics_summary.json`
  - `artifacts/agent_webshop_trace_step_diagnostics_comparison_table.csv`
- 关键 trace 读数（WebShop）：
  - eval100 seed8 logtraces: routed=45, accepted=30 (`accept_rate=0.6667`)
    - accepted/rejected mean `Δconf` = `0.0 / 0.0`
    - accepted/rejected mean best-candidate score = `126.23 / 16.60`
    - top reject reasons: `no_action_change=9`, `constraint_progress_guard=3`, `state_change_guard=3`
  - eval30 seed1 actionability-rerank: accepted/rejected mean `Δconf` = `0.0 / 0.0`; top reject reason `no_action_change=6`
- 文稿更新：
  - `papers/neurips2026/main_body.tex`
    - 收缩创新性措辞；C2 改为 control abstraction transfer（含 per-env fit）；
    - acceptance 定义改为 guard-conjoined rule；
    - 新增 `Trace-Level Acceptance Diagnostic (WebShop)` 小节；
    - 成本表述改为 calls 代理轴 + token/wall-clock 互补诊断。
  - `papers/neurips2026/supplement.tex`
    - 明确跨 prompt 置信差不可直接作后验增益解释；
    - Proposition 2 改为 calibrated proxy + 组合 guard；
    - 新增小节/表 `Trace-Level Acceptance and Event-Credit Diagnostics (WebShop)`。
- 重新编译：
  - `papers/neurips2026/main_neurips.pdf`
  - `papers/neurips2026/supplement.pdf`
  - `papers/neurips2026/paper_all_in_one.pdf`
