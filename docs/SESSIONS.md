# How the work is split across sessions

**You talk to one session only: the master** (Opus, the session where this plan was made). The master:
1. launches each phase's worker sessions, with the right model already set;
2. is notified when they finish, and checks their gate itself rather than trusting their report;
3. launches the next phase.

| Phase | Session | Model | Runs |
|---|---|---|---|
| 1 Lock the design | `p1-models`: build every model file, with manifests and measured bpw | Sonnet 5.5 | wave A, in parallel |
| 1 Lock the design | `p1-bench`: BFCL / τ² / StateCarry adapters + the guarded Gemini client | Sonnet 5.5 | wave A |
| 2 Evidence | `p2-evidence`: hash-chained traces, manifests, runner, scoring, `verify` | Sonnet 5.5 | wave A |
| 2 Evidence | `p2-dashboard`: dashboard v0 (run health + item diff) | Sonnet 5.5 | wave A |
| 2 Gate | integration + 10% pilot, which measures hours and $ per cell | Sonnet 5.5 | after wave A |
| 2→3 beside the pilot | `p5-analysis`: the analysis code to freeze (Decision 16), staged in `staging/` | Sonnet 5.5 | parallel, no GPU |
| 2→3 after the pilot | `p5-analysis`: StateCarry version 2 (Decision 19), `docs/briefs/p2-statecarry2.md` | Sonnet 5.5 | CPU now; 2 GPU-hours after part D |
| 2→3 beside the pilot | `p5-mechanism`: H3 teacher-forcing feasibility + prototype → Decision 17 | Sonnet 5.5 | parallel, no GPU |
| 3 Freeze | review, final grid and budget (your OK), tag `prereg-v1` | **Opus (master)** | — |
| 4 Collect | priority-ordered batches, overnight | Sonnet 5.5 | long |
| 5 Analyze | statistics, figures, `claims.json`, mechanism study | **Opus** | — |
| 6 Publish | paper, public dashboard, dataset, LinkedIn | **Opus** | — |
| 7 Video | explainer | later | — |

## One session at a time (from 2026-12-03, at the user's request)
The usage limit stopped three parallel sessions at once. Until the freeze, only one worker runs; the next starts when the master has checked the one before.

1. **Done, checked by the master: `p2-fixes`** (Sonnet, fresh session): finish part D from [`briefs/p2-pilot-fixes-handover.md`](briefs/p2-pilot-fixes-handover.md), then its GPU re-validation. It replaces `p2-pilot`, whose history is full.
2. **Done, checked by the master: StateCarry version 2.** Levels 2, 3 and 4; the 150-task study set and its sha256 are in Decision 19 (`p2-statecarry`, then `p2-statecarry-set`).
3. **Done, checked by the master: analysis code, part B** (`p5-analysis-b`). The package is in `src/samebits/analysis/`, the null calibration in `docs/calibration.md`.
4. **Done, checked by the master: mechanism, part D** (`p5-mechanism-b`). The package is in `src/samebits/mechanism/`. The route check passed on all four 4B configs (`docs/mechanism.md`).
5. **Running: the master's review and the freeze.** The review is done: the full suite passes, the pilot, re-check and development evidence verifies, and no key, email or home path is in the files to commit. Run records now hold relative paths only. What is left:
   - the user: the main Gemini cap ($20 in total suggested), the author name, the OK to commit and tag, and the OK to make the plan public;
   - then the master: set the cap, fill in the author line, change the status line to frozen, commit, tag `prereg-v1`, publish, and start the first main runs.

Workers don't message each other. Each one starts from its brief in a short context, runs targeted tests while working and the full suite once at the end, and stops with a hand-over note if the plan limits in its brief are reached.

**The rules every session follows** are in [`../CLAUDE.md`](../CLAUDE.md). **The interfaces between them** are in [`CONTRACTS.md`](CONTRACTS.md). Each session's brief is in [`briefs/`](briefs/).
