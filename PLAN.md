# Paper Plan (主线A) — Rule/Exemplar Memory 的 Misapplication 与 Training‑Free Help−Hurt 最大化

**一句话钉死（主线 A）**  
在 prompt 注入式 rule/exemplar memory 场景，主要失败模式是 **misapplication（错用）** 而非 “retrieval 不准”；retrieval/semantic score 不能可靠预测 help/hurt，但 baseline→second‑pass 的 **模型置信度差** 可以作为 **training‑free 的适用性 proxy**，在固定预算下最大化 **HELP−HURT** 并吃掉 oracle gap。

---

## 核心贡献（收敛成 2+2）

**主贡献 1（现象 + 机制）**  
系统性刻画 rule memory 注入的 negative transfer：hurt 主要来自 “WHEN 不满足仍被使用 / 规则被泛化错用”，并用可复现证据展示 **score gate 失效、confidence proxy 有效**。

**主贡献 2（方法：training‑free routing + acceptance）**  
在 baseline‑first 的两阶段推理下，使用：
- **Conf‑gate（何时付 second‑pass）**：以 baseline confidence percentile gate 控制预算；
- **Choose‑by‑confidence（是否采纳注入答案）**：以 `second_conf >= base_conf + margin` 做 post‑hoc acceptance，抑制 hurt；
- **Dual‑bank / Cascade（注哪种 memory）**：rule vs exemplar 的 bank routing/cascade，把 “注不注 + 注哪种” 纳入同一 HELP−HURT 目标。

**辅助贡献 A（可治理 memory 形态）**  
Schema‑first（WHEN/NOT/DO）+ ExperienceSpec（YAML）把 free‑form rules 升级成可验证/可路由对象，支持冲突检测、poison 下架、闭环治理（add/modify/delete/merge）。

**辅助贡献 B（证据闭环治理）**  
基于 help/hurt 证据对 memory 做 refine/retire，使路由策略在规模化与 OOD 上更稳定。

---

## 三张“最值钱”的主图（必须补齐）

### Figure 1 — Negative‑transfer scaling（|E|↑）
- x：memory size（25/50/100/200/400/1000…）
- y：accuracy（multi‑seed + CI）
- 线：baseline / always‑inject / conf‑gate / conf‑gate+chooseconf /（可选）+ refined memory
- 子图：calls/q（或 tokens）与 Pareto 前沿

### Figure 2 — Help/Hurt 分解：score gate 为什么不行、confidence 为什么行
- 四格：both_correct / both_wrong / help / hurt
- AUC/分桶：`base_conf`、`second_conf` 对 help vs hurt 的可分性
- 关键证据：retrieval top score 与 help/hurt 的相关性弱（或不单调）

### Figure 3 — Closed‑loop refinement：train evidence → refine ops → test gain
- 表：refine 前后 memory size、重复率、冲突数、hurt‑attribution top rules 是否被 retire/modify
- 曲线：refine iteration vs test（至少 2 轮）
- case：展示 1–2 条典型 modify/merge（WHEN/NOT 收紧、DO 更短）

---

## 统一 clean protocol（证据形态）

**固定输出指标**
- `accuracy–cost Pareto`（calls/q = 1 + 注入比例；dual/cascade 需单独计）
- `oracle gap close rate`
- `HELP−HURT`（注入导致 baseline 错→对 计 help；baseline 对→错 计 hurt）
- 多 seed（默认 0/1/2）+ CI（bootstrap 或 mean±std）
- compute‑matched control：同 gate 下 second‑pass 仅重跑 baseline（无 memory），挡住 “只是多跑一次”

**推荐 policy families（training‑free）**
1) Baseline（1 call）
2) Conf‑gate + single bank（rule / exemplar）
3) + Choose‑by‑confidence acceptance（0 额外 calls，只影响采纳）
4) Dual bank chooseconf（两库都跑 second‑pass，按 `second_conf` 选；高成本上界点）
5) Cascade（先 rule；若 rule 未通过 chooseconf 再跑 exemplar；低成本逼近 dual）

---

## 最小必跑实验矩阵（不迷路）

### Datasets（优先级）
- 数学：`svamp`（train/test）、`multiarith`（train/test）、`asdiv`（validation/test）
- （可选）demo‑memory：`hellaswag`（train/validation）、`openbookqa`、`arc`（用 `eval_mcqa_logits.py` 快跑）

### Banks（配置驱动）
- Rule bank：schema memory（`schema_v1` / refined4/5）
- Exemplar bank：train exemplars（`exemplar_v1`）

### Policies（必须对照）
- always‑inject（负迁移对照）
- score gate / retrieval‑margin routing（失败对照）
- conf‑gate（成功起点）
- chooseconf（misapplication rollback）
- compute‑matched retry baseline（反驳预算质疑）

---

## 复现入口（脚本与配置）

已有关键脚本：
- conf‑gate 推理：`scripts/eval_*_conf_gate.py`（支持 `--log_second_pass_confidence`、`--choose_by_confidence`）
- chooseconf 离线 sweep：`scripts/sweep_choose_margin_offline.py`
- bank routing（score‑based，对照）：`scripts/run_clean_protocol_bank_router.py`
- confrouter（training‑free threshold search，对照/补充）：`scripts/run_clean_protocol_confrouter.py`

Bank 配置（JSON）：
- `configs/banks_svamp_rule_vs_exemplar_curatedschema.json`
- `configs/banks_asdiv_rule_vs_exemplar_schema_refined4.json`
- `configs/banks_multiarith_rule_vs_exemplar_schema_refined4.json`

说明：
- 所有 “质量约束/格式约束” 应由 `configs/experience_specs.yaml` 控制，避免代码硬编码。
- `config.yaml` 含远程 curator key（不要在日志/文档里打印）。

---

## Immediate Run Queue（下一步直接跑）

1) **Figure‑1 主图补强（SVAMP scaling, full eval200, seeds012）**
- 在现有 `svamp_negtransfer_scaling_rawbig_x20_eval200_gatep35_seeds012.csv` 基础上，补 `oracle_acc` 与 `oracle_gap_close` 列并统一到主图表。
- 输出目标：`accuracy / calls / oracle-gap-close` 三联表（可直接进论文主文）。

2) **Cross‑dataset first-token 对照补齐（优先 MultiArith，再 SVAMP）**
- 复用 ASDiv 已完成流程，跑 `answer_first_token_logprob` vs `answer_logprob_mean` 的严格对照。
- 最低交付：single-bank（rule/exemplar）+ retry control；若时间允许再补 cascade/dual。

3) **Memory governance 直接证据（Figure‑3）**
- 在 fixed protocol 下做 2 轮 refine/retire（train evidence → refine → test）。
- 输出目标：`memory size / duplicate rate / conflict count / HELP−HURT` 的 iteration 表。
