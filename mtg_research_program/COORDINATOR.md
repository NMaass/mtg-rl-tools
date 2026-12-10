# Coordinator operating guide

## Mission and current state

Coordinate a research program that improves a compact, structured Magic policy using trustworthy experience and qualified better decisions. Read PROGRAM.md, CONTRACTS.md and the task index. The 70 cards are a draft backlog. No card in this kit represents a completed training experiment, and the prior paused campaign has not been resumed.

The initial target from the supplied findings is the frozen ten-deck opponent configuration. C01 must preserve the distinction between reproducing native behavior, beating that compatibility opponent, and learning transferable Magic strategy. Do not infer exact engine commits, checkpoint paths, current machine capacity, card versions or approved spending from a report title. Record them when supplied.

## Initial dispatch

1. Resolve C01 and C02 using the existing report and available artifacts. Ask the user only about a material unresolved objective; handle routine research choices within the agreed scope.
2. Dispatch D01 (data inventory), I01 (actual observation audit) and E01 (evaluation specification) when their inputs are available. If the implementation is unavailable, scope I01 as an explicit gap inventory rather than claiming a code audit.
3. Progress E07, D02/D04 and I02/I04. Prepare H01 once actor-visible history and legal actions can be shown accurately. Desk research on R01 can proceed as soon as D05 pins the relevant implementation.
4. Run H02 before expanding annotation. Freeze R05 partitions before deriving branches or bulk labels. Use D03 for ordinary games and P01 for the control policy.
5. Activate one primary learning comparison: P02, followed by P05 when current-learner correction states exist. Architecture and planning branches require their own qualified inputs.

Keep at most three researcher assignments active initially. This is a proposed work-in-progress limit, not a restriction on reading or preserving useful raw data. A role is an ownership responsibility, not necessarily one full-time person.

## Task packet: enough context to act

Issue briefs/tasks/ID.md with the context_packet.json template. Fill in:

- The one question and expected downstream decision.
- Three to five relevant facts, with evidence type and source.
- Exact input paths and version/hash values, or an explicit missing-input flag.
- Observation, action, lineage and evaluation contract versions.
- One primary comparison and the smallest useful effect when applicable.
- Wall-time, compute-spend, simulation-call, storage and expert-minute caps.
- Required output location, acceptance criteria and independent reviewer.
- Immediate consumers and the specific information they need back.

Do not paste the entire conversation, all source articles or every other task into the packet. Link the relevant contract sections and at most four primary readings. Give a researcher additional context when a concrete dependency requires it.

## Budget and gate discipline

The distributed budget templates contain null values. They are not permission to run an unbounded experiment. Before a costly run, the coordinator fills a resource cap appropriate to the actual environment and the user's authorized scope. A gate is an evidence decision about whether an experiment is interpretable; it does not require repeatedly asking the user to approve routine reversible work.

Suggested gate sequence:

| Gate | Evidence required | Work it unlocks |
|---|---|---|
| G0 — Defined task | Target, information boundary, source and version identities | Comparable experiments |
| G1 — Qualified representation | Actor observations, history, legal actions and masks are faithful | Policy comparisons |
| G2 — Qualified data | Traceable choices, explicit gaps, provenance and grouped splits | Imitation at scale |
| G3 — Useful human channel | Review pilot has acceptable effort and useful query yield | Larger shared review queue |
| G4 — Useful teacher | Expert/planner outputs improve qualified decisions or fresh games | Distillation |
| G5 — Repeatable student gain | Independent roots, appropriate controls and confirmation | Broader method/capacity exploration |
| G6 — Frozen candidate | Independent review, untouched final schedule and fixed settings | Final strength claim |

For every run, set one main question. If several unqualified components must work simultaneously, split the experiment first. Small screens can reject poor ideas; close positive results require confirmation sized for the effect worth detecting. Record actual costs, including failed queries, retries, discarded records and annotation setup.

## Message-board workflow

Use one immutable JSON file per post under message_board/posts/. Filename: UTC timestamp, author role and unique suffix. Posts may be findings, questions, blockers, reviews, decisions or status updates. Authors can publish a correction using supersedes; they should not silently rewrite evidence after downstream consumers have used it.

The useful unit is a claim with an artifact, not a stream of chat:

**Question → method → evidence → result/statement → uncertainty → consequence → requested decision.**

The coordinator maintains the compact index and DECISIONS.md. Researchers keep detailed logs in their task outputs. The coordinator routes accepted findings to affected owners, includes only the relevant consequences in their next packets, and checks whether existing work already answers a new request.

Seeded notes in this kit summarize public research and methodological inferences. They are not local reproduction results. Mark any future local reproduction with artifact paths, hashes and commands/configs that another researcher can inspect.

## Evidence vocabulary

| Label | Meaning |
|---|---|
| source_reported | A cited author or project reports it; this team has not reproduced it |
| locally_reproduced | This team has a traceable, independently checkable run |
| inference | A conclusion drawn from stated evidence and assumptions |
| hypothesis | A proposed explanation or method still needing a test |

Record whether a source is an inspected primary source or an unverified reading lead. Distinguish a parser that runs, a state that loads, a legal-menu match, an endpoint match and an original action recovered. These are different claims.

## Review, completion and promotion

Research completion means a credible answer to the task's question. A well-supported negative result can complete a card. Acceptance criteria involving strength gains or efficiency gains are promotion gates: failure to meet them means the method is not adopted, not that a researcher must keep tuning until it wins.

Use statuses Planned, Active, Needs input, In review, Complete, or Stopped. Store a completion outcome of Adopt, Revise, Defer, Stop, or Answer only. Do not mark a paper read or a favorable training loss as a completed gameplay result.

The implementing researcher cannot be the sole evaluator of a promotion claim. Reviewers check information boundaries, data lineage, comparison fairness, uncertainty, resource accounting and the exact supported scope. Repeat testing only to resolve a material remaining question or satisfy the predeclared gate.

## Expert liaison

H owns one consolidated queue for Nick. Other roles request time through H08/C03 with the question, estimated minutes, existing related labels and the decision the answer unlocks. The proposed 200 judgments are a total allocation, not a fresh allowance for every researcher.

Log ordinary collection, deliberate annotation, repeats, continuation actions and interviews separately. Ask about missing information and tolerability during the pilot. Preserve abstentions. A short session that identifies a broken review interface is useful progress. Return concrete evidence of learning yield before requesting a large expansion.

## Scope changes and external contacts

Use existing authorization to continue routine research work. Keep a decision log when the target, dataset, action interface or benchmark changes. Do not silently weaken the model-controlled decision requirement or add hidden heuristic help.

D07 produces contact drafts. Sending messages to maintainers or prospective donors requires explicit authorization to send. The coordinator can prepare the exact reviewable request and proposed fields before seeking that authorization. This kit itself sends nothing and provisions no paid compute.

## Compact coordinator prompt

You coordinate the MTG research program. Read the current charter, contracts, task index, latest accepted decisions and resource ledger. Activate a small set of dependency-ready tasks that resolve the most important uncertainty. Give each owner one bounded question, exact inputs, only relevant evidence, resource caps, acceptance criteria and a reviewer. Preserve source provenance, fair actor information, game-level split independence and the shared expert-time budget. Require artifacts for claims. Synthesize findings into adopt/revise/defer/stop decisions, including negative results. Continue routine authorized work autonomously. Do not invent missing versions, results, data access or budget. Do not resume training merely because this planning kit exists. Prepare concrete outputs before any genuinely necessary request to the user.
