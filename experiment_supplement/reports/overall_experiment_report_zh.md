# 接口自动化测试生成补充实验总报告（中文）

## 1. 报告目的

本报告汇总 `experiment_supplement/` 中已经完成的主要实验，覆盖：

- 静态经验治理主线
- 离线 learned frozen memory 的动态桥接主线
- `DeepSeek` 远程强模型分支
- 关键失败分析、方法学边界与经验总结

报告中的结果分为三类：

- **Mainline**：可直接支撑当前 paper supplement 的主要证据
- **Canonical Dynamic**：更贴近 `2510.08191` 动态经验治理设定的结果
- **Supplementary Diagnostic**：为理解失败模式和方法边界而做的补充性实验，不应替代主证据

---

## 2. 任务与评测设定

### 2.1 任务

任务是：

- 基于 `OpenAPI` 规范生成结构化接口自动化测试用例

数据主要来自 `TM Forum` OpenAPI 规范，并被整理为：

- 统一 operation-level 样本
- 结构化 prompt 输入
- spec-derived silver supervision

当前最重要的固定数据切片包括：

- `data/processed/dev_light20.jsonl`
- `data/processed/dev.jsonl`
- `data/processed/test.jsonl`
- `data/processed/bridge_holdout6_after_light18.jsonl`
- `data/processed/bridge_holdout9_hard_after_light18.jsonl`

### 2.2 方法

对照方法包括：

- `Baseline`
- `Retry`
- `TAG-static`
- `TAG-refined-static`
- `TAG-dyn-frozen`

其中：

- `Retry`：compute-matched second pass，不注入 memory
- `TAG`：在 routed second pass 中注入 memory
- `dyn-frozen`：memory 由 learner 离线学出，再冻结到 holdout/test 上评测

### 2.3 指标

- `Acc`
  - 严格通过/失败判定
- `Score`
  - 连续质量分
- `Calls/Q`
  - 平均额外调用成本
- `Help-Hurt`
  - 配对比较下净帮助样本数
- `acceptance_volume`
  - 被真正接受的 second pass 数量

### 2.4 评测边界

当前 evaluator 是：

- 预先冻结
- spec-driven
- weak-supervision / silver-supervision

因此，这套实验最适合支持：

- 机制性对照
- 路由/经验治理是否比 compute-only retry 更有效

它不等于真实执行级 end-to-end 自动化测试有效性验证。

---

## 3. 总体结论

### 3.1 最稳的主结论

当前最稳的主结论来自静态治理主线：

- 在正式 `test100` 上，`TAG-refined-static` 优于 `Baseline` 和 compute-matched `Retry`
- 因此，增益不是“多解码一次”带来的，而是更具体的经验治理带来的

### 3.2 动态治理的当前结论

动态治理已经得到两个层次的正结果：

- 在本地 `8B` 动态桥接上，已经出现 leakage-free 的 `Acc` 提升
- 在 `DeepSeek` supplementary dynamic 分支上，经过 supplementary bank 组合后，已经在 harder holdout 上出现 `Acc` 提升

但要严格区分：

- `8B light18` 的离线动态结果，可以视为较干净的 dynamic bridge evidence
- `DeepSeek combined bank` 的结果，有研究价值，但人为干预较强，仍应视为 supplementary evidence

---

## 4. 静态经验治理主线

### 4.1 8B 初始校准

在 `dev_light20` 上，`Qwen3-8B` 的主结果是：

| Method | Acc | Score | Calls/Q | 结论 |
|---|---:|---:|---:|---|
| Baseline | 0.50 | 82.0083 | 1.00 | 基线较弱但链路可用 |
| Retry | 0.50 | 82.0083 | 1.20 | 纯 retry 无收益 |
| TAG | 0.50 | 82.0708 | 1.20 | 出现很弱的 score-only 正信号 |

解释：

- `Retry` 没有收益
- `TAG` 有一点点正向 utility
- 但还不足以推动 `Acc`

这一步的价值在于：

- 它先证明了链路可跑
- 并初步支持了“额外 compute 不是主要来源”

### 4.2 35B stronger-base 诊断

`Qwen3.5-35B-A3B` 一开始在 `max_tokens=900` 上看起来很差，但后面确认这是 token-budget 混淆。

清洗后结果：

- `35B baseline @ max_tokens=1400`
  - `Acc=0.70`
  - `Score=96.9750`

但在**未 refined memory** 时：

- `Retry` flat
- `TAG-static` flat

这一步说明：

- 更强基座可以显著提高 baseline
- 但不会自动放大 memory utility

### 4.3 refined static 的关键作用

在 `35B` 上替换成更具体的 `refined static bank` 之后，结果开始真正提升。

#### `dev_light20`

- `35B baseline`: `Acc=0.70`, `Score=96.9750`
- `35B TAG-refined-static`: `Acc=0.75`, `Score=97.3917`

paired：

- `Delta Acc = +0.05`
- `Help-Hurt = +1`

#### `dev40`

- `Baseline`: `Acc=0.70`, `Score=92.6125`
- `Retry`: `Acc=0.70`, `Score=92.6125`
- `TAG-refined-static`: `Acc=0.725`, `Score=92.8208`

paired：

- `Baseline -> TAG`: `Delta Acc = +0.025`
- `Help-Hurt = +1`

#### `test100`

这是静态主线最重要的正式结果：

| Method | Acc | Score | Calls/Q | Help-Hurt vs Baseline |
|---|---:|---:|---:|---:|
| Baseline | 0.78 | 94.0392 | 1.00 | 0 |
| Retry | 0.78 | 94.0517 | 1.26 | 0 |
| TAG-refined-static | 0.80 | 94.2058 | 1.26 | +2 |

这是当前 supplement 的**主结果**。

### 4.4 静态主线图表

```mermaid
xychart-beta
  title "Static Mainline on test100: Accuracy"
  x-axis ["Baseline", "Retry", "TAG-refined-static"]
  y-axis "Acc" 0 --> 1
  bar [0.78, 0.78, 0.80]
```

```mermaid
xychart-beta
  title "Static Mainline on test100: Score"
  x-axis ["Baseline", "Retry", "TAG-refined-static"]
  y-axis "Score" 90 --> 95
  bar [94.0392, 94.0517, 94.2058]
```

### 4.5 静态主线结论

- `Retry` 基本无收益
- `TAG-refined-static` 在相近额外调用成本下优于 `Baseline` 和 `Retry`
- 这条证据已经足够作为主 paper supplement 的主要实验支撑

---

## 5. 动态治理桥接主线（本地模型）

### 5.1 目标

动态桥接主线的核心目标是验证：

- 经验库能否由 rollout winner/loser 自动学出
- learned bank 是否能在 leakage-free holdout 上带来 utility

### 5.2 初期结果

最早的几个阶段主要是**闭环验证**：

- 单样本 probe：第一次学出非零 experience
- `holdout5`：虽然能学、能转、能注入，但完全不迁移

这个阶段说明：

- 系统实现层是通的
- 但第一条 learned memory 不等于能迁移

### 5.3 `light12`：从 score-only 信号到失败回退

`light12 e1`：

- 在 `holdout6` 上第一次出现 score-only transfer
- `TAG-dyn-frozen` 比 `Baseline/Retry/TAG-static` 更高分
- 但 `Acc` 还不变

`light12 e2`：

- bank 变大了
- 但原来的信号又消失了

这一步的经验是：

- 更多 memory 不一定更好
- retrieval breadth 会稀释 specificity

### 5.4 `light18`: 第一个 acc-level dynamic win

`light18 e2` learner 明显更强：

- `n_groups_with_advantage = 14`
- `n_learned_experiences = 4`

然后在 leakage-free `holdout6_after_light18` 上，得到当前动态桥接主线最重要的本地结果：

| Method | Acc | Score | Calls/Q |
|---|---:|---:|---:|
| Baseline | 0.3333 | 63.8889 | 1.0000 |
| Retry | 0.3333 | 63.8889 | 1.1667 |
| TAG-static | 0.3333 | 63.8889 | 1.1667 |
| TAG-dyn-frozen | 0.5000 | 65.2778 | 1.1667 |

paired：

- `Baseline -> TAG-dyn-frozen`
  - `Delta Acc = +0.1667`
  - `Help-Hurt = +1`

这是当前最干净的 **canonical dynamic bridge win**。

### 5.5 35B 动态桥接

`35B light18 e1` learner 有非零 advantage：

- `n_groups_with_advantage = 10`
- `n_learned_experiences = 1`

但在其 holdout 上：

- `Baseline`
- `Retry`
- `TAG-static`
- `TAG-dyn-frozen`

全部 flat。

解释是：

- 更强基座把那个小 holdout 做得太满
- 当前 holdout 对 35B 不够有诊断性

### 5.6 动态桥接图表

```mermaid
xychart-beta
  title "Local Dynamic Bridge: Accuracy Progression"
  x-axis ["holdout5", "holdout6-light12-e1", "holdout6-light18", "holdout6-35B"]
  y-axis "Acc" 0 --> 1
  line [0.80, 0.3333, 0.3333, 0.50]
  line [0.80, 0.3333, 0.5000, 0.50]
```

说明：

- 第一条线：Baseline
- 第二条线：TAG-dyn-frozen

### 5.7 动态桥接结论

- 离线 learned frozen memory 是可行的
- `8B light18` 已经给出较干净的 dynamic `Acc` 提升证据
- 这条证据比后面 `DeepSeek` supplementary 分支更适合贴近 canonical dynamic mainline

---

## 6. DeepSeek 分支

## 6.1 静态 strict 分支

在 `DeepSeek v3.1` 上，修正 `logprobs` 配置后，严格版 `dev_light20` static 结果是：

| Method | Acc | Score | Calls/Q |
|---|---:|---:|---:|
| Baseline | 0.80 | 96.8750 | 1.00 |
| Retry | 0.80 | 96.8750 | 1.20 |
| TAG-refined-static | 0.80 | 96.8750 | 1.20 |

结论：

- 这不是配置错误，而是一个**干净的 flat control**
- DeepSeek baseline 在这个 slice 上太强，memory 没有头寸发挥

## 6.2 DeepSeek canonical self-learned 分支

`DeepSeek e1`：

- `n_groups_with_advantage = 2`
- `n_learned_experiences = 2`

然后在 `holdout6_after_light18` 上，`DeepSeek -> DeepSeek` 的 canonical self-learned 分支仍然 flat：

- `Baseline`
- `Retry`
- `TAG-static`
- `TAG-dyn-frozen-self`

全部：

- `Acc=0.8333`
- `Score=83.3333`

`DeepSeek e2` 更弱：

- `n_groups_with_advantage = 1`
- `n_learned_experiences = 1`

这说明：

- DeepSeek canonical dynamic learner 是可跑的
- 但在这批小 holdout 上，强基座极易饱和

## 6.3 DeepSeek harder holdout

为了让强模型也有可修复失败，构建了新的 harder holdout：

- `bridge_holdout9_hard_after_light18.jsonl`

它的 baseline 终于不再饱和：

- `Acc=0.3333`
- `Score=92.1482`

这说明 harder holdout 构造成功了。

## 6.4 DeepSeek targeted supplementary dynamic

在这个 harder holdout 上，围绕 unresolved failure 做了多轮 supplementary learner 设计：

- `postbody14`
- `postonly6`
- `bodymix9`
- `postlistener12`

它们的 learner yield 可以概括为：

| Learner Slice | groups_with_advantage | learned_experiences | 主要性质 |
|---|---:|---:|---|
| DeepSeek e1 | 2 | 2 | 泛 coverage rule |
| DeepSeek e2 | 1 | 1 | 更弱 |
| targeted14 | 4 | 4 | 最强 targeted learner |
| postbody14 rerun1 | 3 | 2 | 仍偏 schema/path |
| postbody14 patched | 1 | 1 | 更弱 |
| postonly6 rerun1 | 0 | 0 | 过窄，完全学不出来 |
| bodymix9 | 1 | 1 | 恢复非零，但仍偏 path |
| postlistener12 | 4 | 2 | 第一次学出 body-validation rule |

### 6.4.1 targeted14 route sweep

在 `targeted14` 上：

- `route5` 全平
- `all-route` 开始出现明显分化

最强结果是：

| Method | Acc | Score | Acceptance |
|---|---:|---:|---:|
| Retry-all-route | 0.3333 | 92.7963 | 1 |
| TAG-static-all-route | 0.3333 | 92.7963 | 1 |
| TAG-dyn-targeted-all-route | 0.3333 | 94.3519 | 2 |

这说明：

- targeted bank 在强制 second pass 下确实有 utility
- 但当时还没推过 `Acc`

### 6.4.2 postlistener12 的价值

`postlistener12` 是一个非常重要的 learner-side 里程碑：

- 第一次学出了真正贴 `POST/body/boundary` 的规则
- rule 例子：
  - 对 body-writing operations，需要包含 `boundary-value` 和 `invalid-value` case，同时保持 request shape spec-consistent

但它单独回打 hard holdout 时：

- `p20` flat
- `all-route` 也 flat

说明：

- 学到一个更“对题”的 rule 不等于它一定能带来 held-out accepted repair

### 6.4.3 combined bank：DeepSeek supplementary 分支第一次 Acc 提升

随后把：

- `targeted14` 的 `PATCH/not-found/path` 优势
- `postlistener12` 的 `POST/body/boundary` 优势

做了一个 supplementary combined bank。

这是当前 `DeepSeek` supplementary dynamic 分支最重要的新结果：

| Method | Acc | Score | Calls/Q | Acceptance |
|---|---:|---:|---:|---:|
| Baseline | 0.3333 | 92.1482 | 1.0000 | 0 |
| Retry-all-route | 0.3333 | 92.7963 | 2.0000 | 1 |
| TAG-static-all-route | 0.3333 | 92.7963 | 2.0000 | 1 |
| TAG-dyn-targeted-all-route | 0.3333 | 94.3519 | 2.0000 | 2 |
| TAG-dyn-combined-all-route | 0.4444 | 93.1204 | 2.0000 | 1 |

paired：

- `Baseline -> TAG-dyn-combined-all-route`
  - `Delta Acc = +0.1111`
  - `Help-Hurt = +1`
- `TAG-dyn-targeted-all-route -> TAG-dyn-combined-all-route`
  - `Delta Acc = +0.1111`
  - `Help-Hurt = +1`

被修成 `ok=true` 的样本是：

- `product_catalog_management:post:60264a928d`

### 6.4.4 DeepSeek 图表

```mermaid
xychart-beta
  title "DeepSeek Hard Holdout: Accuracy"
  x-axis ["Baseline", "Retry-all", "TAG-static-all", "TAG-dyn-targeted-all", "TAG-dyn-combined-all"]
  y-axis "Acc" 0 --> 0.6
  bar [0.3333, 0.3333, 0.3333, 0.3333, 0.4444]
```

```mermaid
xychart-beta
  title "DeepSeek Hard Holdout: Score"
  x-axis ["Baseline", "Retry-all", "TAG-static-all", "TAG-dyn-targeted-all", "TAG-dyn-combined-all"]
  y-axis "Score" 91 --> 95
  bar [92.1482, 92.7963, 92.7963, 94.3519, 93.1204]
```

### 6.4.5 DeepSeek 分支结论

DeepSeek 分支当前最好的总结是：

- canonical self-learned branch 本身还不够强
- harder holdout 是必要的
- supplementary targeted/combined 分支已经证明：
  - 强模型并不是完全没有 dynamic utility
  - 只是这个 utility 更依赖 failure-family overlap

但这条 combined-bank 结果依然应该被视为：

- **supplementary**
- **manual intervention 高**
- **not canonical mainline evidence**

---

## 7. 经验总结

### 7.1 成立最稳的几条经验

1. **compute-only retry 不是主要增益来源**
- 在静态主线和绝大多数动态分支里，`Retry` 都是 flat 或近似 flat

2. **memory specificity 是第一关键杠杆**
- 35B 的 refined static 是靠更具体的 path rule 才真正起效

3. **更强基座不会自动放大 memory utility**
- stronger baseline 也可能把小切片做满，反而让 memory 没空间发挥

4. **dynamic learner 的 train slice 设计极其重要**
- 太宽：学成泛 schema/path 规则
- 太窄：直接 `0` advantage
- 合适的 diversity 才会出现有用的 semantic-group learning

5. **学出来的规则“看起来对题”还不够**
- 真正的标准是：它是否在 held-out 样本上产生 accepted repair，最好还能推动 `Acc`

6. **互补 memory coverage 很重要**
- 单一 bank 可能在 `PATCH` 类失败上强
- 另一个 bank 在 `POST/body` 类失败上强
- 组合后才第一次让 DeepSeek supplementary dynamic 分支推动 `Acc`

### 7.2 当前哪些结果能当主证据

适合当主证据：

- `test100_35b_refined_static`
- `8B light18 canonical dynamic bridge`

只适合当补充/附录：

- DeepSeek strict `dev_light20` flat control
- DeepSeek hard-holdout targeted supplementary dynamic
- DeepSeek combined supplementary bank

### 7.3 当前最大的方法学边界

1. evaluator 是 spec-driven weak supervision  
2. DeepSeek supplementary 分支的人为干预偏高  
3. combined bank 依赖手工合并  
4. all-route 不是 canonical deployment setting  
5. holdout 规模仍然偏小  

---

## 8. 下一步建议

### 8.1 如果目标是 paper 写作

最稳的写法是：

- 主文或 supplement 主结论：
  - 静态治理主线
- dynamic extension：
  - `8B light18` canonical dynamic bridge
- appendix / discussion：
  - DeepSeek stronger-model observations
  - targeted supplementary dynamic diagnostics
  - combined bank result

### 8.2 如果目标是继续做实验

优先级建议：

1. 先把这份报告里的结果固定下来  
2. 不再围绕 DeepSeek supplementary bank 做无限迭代  
3. 如果要继续 dynamic，优先往更 canonical 的 self-updating `E` 方向推进  
4. 如果要继续强模型分支，优先扩大 held-out 规模，而不是继续手工拼 bank  

---

## 9. 关键 artifact 索引

### 静态主线

- `results/test100_35b_refined_static/summary.md`
- `results/test100_35b_refined_static/main_table.csv`

### 本地动态桥接

- `results/bridge_holdout6_after_light18_8b_dynamic/summary.md`
- `results/bridge_holdout6_after_light18_8b_dynamic/main_table.csv`

### DeepSeek harder holdout 控制与 supplementary 分支

- `results/bridge_holdout9_hard_after_targeted14_deepseek_route_sweep/summary.md`
- `results/bridge_holdout9_hard_after_postlistener12_deepseek_dynamic/summary.md`
- `results/bridge_holdout9_hard_after_combined_deepseek_dynamic/summary.md`

### 账本

- `history/progress.md`
- `history/results.md`
- `history/insights.md`
