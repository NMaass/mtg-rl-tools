# MTG research team kit

December 10, 2026 · Draft · 70 scoped tasks · 10 researcher roles plus coordinator

## Start here

Open BOARD.html for the searchable task board, knowledge notes, expert plan and coordination overview. Read PROGRAM.md for the substantive recommendations. The HTML is a self-contained offline view; no server, sign-in or network dependency is required for its controls. Source links open the cited external resources.

This kit drafts the research program. It does not resume training, run matches, send messages, provision compute or create tasks in an external tracker.

## Contents

| File or folder | Purpose |
|---|---|
| PROGRAM.md | Full recommendations and staged research approach |
| BOARD.html | Interactive offline board and knowledge view |
| TASK_BOARD.md | All 70 detailed cards in a portable text format |
| task_board.json / task_board.csv | Authoritative structured cards and tracker import table |
| COORDINATOR.md | Dispatch, context, budgets, review and decision process |
| CONTRACTS.md | Shared information, action, data and evaluation boundaries |
| EXPERT_GUIDE.md | Nick’s contribution plan and short review format |
| DECISIONS.md | Proposed operating decisions and future decision schema |
| briefs/ROLE_*.md | Narrow role briefs |
| briefs/tasks/*.md | One scoped context packet per task |
| message_board/posts/*.json | Append-only findings, questions and decisions |
| templates/ | Ready-to-fill context, evidence, annotation, data and experiment records |
| sources/ | Primary sources and explicitly labeled reading leads |
| scripts/refresh_board.py | Rebuild offline board and task exports from current JSON |
| VALIDATION.md | Structural and rendering checks performed on this draft |
| manifest.sha256 | File integrity manifest for this exported kit |

## Using it as a team

Put the extracted folder in a shared repository or team folder. The coordinator assigns one packet at a time. Researchers add separate message files and task output artifacts. The coordinator records reviewed decisions and updates task status in task_board.json. Run python scripts/refresh_board.py from the extracted folder to regenerate BOARD.html, TASK_BOARD.md, task_board.csv and the message index. The script only reads and writes local research documents.

Resource caps and implementation hashes are intentionally unset until the execution context is known. The proposed 200-judgment budget includes the pilot. Positive outcome criteria are promotion gates; a credible negative finding can complete a task.

## Existing project context

- [Original findings](https://chatgpt.com/library?file_id=libfile_e40420521db48191a7e2035c7ae5d983&account_id=3b093c2b-edbc-439b-b8fc-0fbecf652067)
- [Prior methods review](https://chatgpt.com/library?file_id=libfile_b987dba3f20c81918e8af907947c90a8&account_id=3b093c2b-edbc-439b-b8fc-0fbecf652067)

PROGRAM.md updates the prior review’s dataset emphasis using later DraftZero work and additional public-data leads. The original source report’s linked checkpoints and implementation artifacts were not supplied for independent reproduction.
