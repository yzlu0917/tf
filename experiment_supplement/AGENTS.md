# Experiment Supplement Agent Rules

This directory and all child paths are governed by the protocol in [agent.md](/cephfs/luyanzhen/research/experiment_supplement/agent.md).

## Mandatory Rules

1. Before every experiment task, read `agent.md` once and follow it strictly.
2. Treat any task that produces metrics, comparisons, result tables, or reproducible experiment paths as an experimental task.
3. Experimental tasks in this directory must follow:
   - `ALIGN -> Plan -> Execute -> Verify -> Deliver`
4. Experimental tasks in this directory must maintain:
   - `history/results.md`
   - `history/progress.md`
5. If there is uncertainty that could change goal, scope, DoD, constraints, assumptions, or success criteria, pause and return to ALIGN before continuing.
6. Do not weaken goals, simplify DoD, or silently change experiment scope for speed.
7. Keep outputs maintainable, organized, and scoped to this directory unless the user explicitly asks otherwise.

## Practical Default

- `agent.md` is the canonical detailed protocol.
- If there is any conflict between convenience and protocol, follow the protocol.
