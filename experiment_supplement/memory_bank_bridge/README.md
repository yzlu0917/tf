This directory stores learned or converted memory artifacts for the dynamic-governance bridge branch.

Scope:
- `TAG-static` mainline artifacts should continue using `memory_bank/` or `memory_bank_refined_static/`.
- Files here are for `offline learned frozen memory` experiments only.

Notes:
- Empty JSONL files can appear during implementation smoke runs when the learner completes but does not observe any non-tied group advantage.
- Do not overwrite the static mainline memory banks with files from this directory.
