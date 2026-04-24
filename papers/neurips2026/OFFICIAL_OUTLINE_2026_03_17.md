# Official Outline (2026-03-17)

Derived from the current submission entry:
- `papers/neurips2026/main_neurips.tex`
- `papers/neurips2026/main_body_new.tex`

This outline keeps the formal paper structure of the current official draft, but tightens emphasis according to the current evidence state:
- reasoning is the claim-critical mainline;
- WebShop is the main agent-side support benchmark;
- ScienceWorld is a score/cost-dominant support benchmark;
- extended controls and diagnostics should be pushed to the supplement unless they are needed to defend a main-text claim.

## Title

When Should Memory Be Applied? Training-Free Applicability Governance for Memory-Augmented LLM Systems and Agents

## One-Sentence Claim

The practical bottleneck in prompt-injected memory is not retrieval strength alone, but applicability: training-free routing, guarded acceptance, and memory governance improve quality-cost-risk operating points by deciding when memory should be applied and when it should be rolled back.

## Main Paper

### Abstract

- Set up memory augmentation as an applicability-governance problem rather than a retrieval-only problem.
- Introduce TAG as a three-part training-free control stack:
  - uncertainty-based routing;
  - guarded acceptance with rollback;
  - evidence-based memory retirement.
- Lead with reasoning results as the strongest evidence:
  - SVAMP and ASDiv: strong positive gains;
  - MultiArith: smaller but directionally positive result.
- Then summarize agent transfer conservatively:
  - WebShop: governance improves the operating point, but fixed-budget retrieval can be stronger on some slices;
  - ScienceWorld: gains are mainly score/cost-dominant.
- Close with the scope statement:
  - this is a control-layer contribution, not a universal retrieval-optimality claim.

### 1. Introduction

- Motivate memory-augmented inference as useful but fragile.
- Define the core failure mode: retrieved memory can be topically relevant but behaviorally misapplied.
- Name the central problem as applicability governance.
- Explain why "retrieve better" is not enough:
  - some errors happen after retrieval, at intervention time.
- State the three linked decisions:
  - when to retrieve;
  - when to accept a memory-conditioned output;
  - when to retire harmful memory.
- Contributions:
  - problem formulation;
  - training-free control stack;
  - protocol-locked evaluation standard;
  - cross-domain evidence.
- Scope paragraph:
  - main claim is robust operating points under locked protocol;
  - not universal dominance over all training-free alternatives.

### 2. Related Work

- Selective prediction and abstention.
- Retrieval-augmented generation and retrieval control.
- Memory-augmented agents.
- Prompt optimization.
- Memory governance and risk control.
- End each subsection by clarifying what TAG adds beyond that line of work.

### 3. Method

- Problem formulation with quality-cost tradeoff.
- Control 1: uncertainty-based routing.
- Control 2: guarded acceptance with rollback.
- Control 3: evidence-based retirement.
- Budget discipline.
- Short decision-theoretic note.

Author emphasis:
- In reasoning, confidence margin is an important control.
- In agents, structural guards matter more than raw cross-prompt confidence differences.

### 4. Experimental Setup

- Benchmarks:
  - reasoning mainline: SVAMP, ASDiv, MultiArith;
  - agent support: WebShop, ScienceWorld.
- Memory bank construction and retrieval setup.
- Confidence instantiation.
- Evaluation protocol:
  - paired evaluation;
  - fit-to-test lock;
  - claim eligibility rules;
  - calls/query as claim-critical cost metric.
- Metrics:
  - accuracy / score / calls;
  - help / hurt;
  - paired confidence intervals and McNemar tests.
- Baselines:
  - no-memory baseline;
  - compute-matched retry;
  - fixed-budget retrieval;
  - always-retrieve controls;
  - note that reflection / self-consistency / verifier are supplementary non-memory controls.

### 5. Results

#### 5.1 Reasoning Results

This should be the main-text centerpiece.

- Table 1: reasoning main results.
- Lead claims:
  - SVAMP and ASDiv are strong, significant wins;
  - MultiArith is smaller and should be written conservatively.
- Keep the compute-matched retry rebuttal in this subsection.
- Include the Pareto figure here.

Preferred narrative:
- Memory helps when governed.
- Retry alone does not explain the gains.
- Always-inject can hurt.

#### 5.2 WebShop Results

This is the first post-mainline support benchmark.

- Present WebShop as evidence that the same governance abstraction transfers to agent settings.
- Keep the wording conservative:
  - governance is necessary;
  - acceptance removal is not enough;
  - best operating point can be benchmark-dependent.
- Do not write this as "v4h is globally best."

Preferred main-text claim:
- TAG-style governance gives a better governed operating point than no-memory and no-rollback controls.
- A fixed-budget retrieval baseline can outperform the current balanced TAG point on some WebShop slices, which shows benchmark-specific tradeoffs rather than invalidating the governance story.

#### 5.3 ScienceWorld Results

- Present ScienceWorld as a score/cost-dominant benchmark.
- Emphasize:
  - small binary success gains;
  - stronger trajectory score and call-efficiency gains.
- Keep this section shorter than WebShop.

#### 5.4 Strong Baseline Note

- One short paragraph or mini-table on fixed-budget retrieval.
- Purpose:
  - show that simpler retrieval-heavy baselines can recover more upside on some slices;
  - reinforce that TAG is a governed operating-point contribution, not a claim of unconditional optimality.

### 6. Analysis

#### 6.1 Why Confidence Routing Works

- Confidence-binned reasoning evidence.
- Show gains concentrate in low-confidence regions.

#### 6.2 Acceptance Guards vs. Confidence Margin

- In reasoning: confidence margin matters.
- In agents: structural guards dominate because cross-prompt confidence is not fully comparable.

#### 6.3 Governance Loop

- Use closed-loop refinement evidence here.
- Main idea:
  - fit-side evidence can improve test-time behavior without weight updates.

#### 6.4 Boundary Cases

- MultiArith near-ceiling behavior.
- WebShop operating-point dependence.
- ScienceWorld score-to-success conversion bottleneck.
- Memory quality as an upper bound on what governance can recover.

### 7. Conclusion

- Restate applicability governance as the paper's main contribution.
- Summarize the strongest empirical takeaway:
  - reasoning mainline is the clearest success case;
  - agent benchmarks show transfer, but with benchmark-specific ceilings.
- Limitations:
  - only a small number of model checkpoints;
  - reasoning domain concentration;
  - weak absolute agent performance;
  - governance cannot fix poor memory content.
- Future work:
  - stronger models;
  - broader reasoning domains;
  - stronger agent memory content/actionability;
  - better cross-prompt acceptance signals.

## Supplement

### A. Protocol and Claim Eligibility

- Paired evaluation requirements.
- Fit-to-test lock.
- Compute proxy coverage.
- Agent determinism notes.

### B. Confidence Signal Diagnostics

- Confidence sweep.
- Help-vs-hurt separability.
- Calibration diagnostics.

### C. Full Significance Ledger

- All paired tests backing main-text statements.

### D. Non-Memory and Always-Inject Controls

- Retry.
- Reflection-only.
- Self-consistency.
- Verifier.
- Always-inject on reasoning.

### E. WebShop Extended Tables

- Policy family tables.
- Fixed-budget vs balanced-governance contrasts.
- No-rollback control.
- ReAct-like always-retrieve pilot.
- Trace-level acceptance diagnostics.

### F. ScienceWorld Extended Tables

- Task-shape breakdown.
- Fixed-budget baseline.
- Wall-clock diagnostics.

### G. Closed-Loop Governance Detail

- Iteration tables for SVAMP, ASDiv, MultiArith.
- Memory retirement / refine summaries.
- Misapplication evidence tables and figures.

### H. Reproducibility and Artifact Map

- Source-of-truth tables.
- Generated LaTeX tables.
- Artifact bundle notes.

## Writing Priorities

1. Keep reasoning as the main text center of gravity.
2. Use WebShop to show transfer plus benchmark dependence, not universal superiority.
3. Use ScienceWorld as a supporting score/cost benchmark.
4. Push expanded controls and diagnostics to supplement unless they are needed for a direct rebuttal.
5. Avoid overclaiming cross-prompt confidence comparability in agents.
