# svgym-trading

Run a perpetual-futures desk by the rulebook. An agent sizes positions inside a risk limit, builds valid orders, checks a signed ledger for tampering, and runs a desk bar by bar under written rules. Every task is graded by code against real Hyperliquid hourly bars; no judge model is involved.

Source and full write-up: https://github.com/subashmokshya/svgym

Install: `prime env install signalview/svgym-trading`

## Tiers

Pick one with `--taskset.tier` (default `core`; `all` loads everything).

| Tier | Tasks | What the agent does | Tool calls |
|---|---|---|---|
| `core` | 50 | Sizing, order building, feed reading, ledger checks, short trades | 1 to 40 |
| `hard` | 20 | Resolve calls against bars, reconcile a trade record, run a desk session under seven rules | up to 120 |
| `expert` | 6 | Long desk sessions with reversals, trailing stops and risk halvings | up to 848 |
| `audit` | 8 | Find the planted rule breaks in a finished session | up to 600 |
| `induce` | 8 | Work out a rulebook's unwritten parameters from a session | up to 600 |
| `plan` | 6 | Choose the best set of signals with hindsight | up to 800 |

## Tools

Each task offers only the tools it needs, bare-named, over MCP: `submit` and `calc` for questions; `get_state`, `get_bars`, `place_order`, `set_stop`, `close`, `wait` and `finish` for desk work; `body_sha256` for ledger checks.

## Scoring

The reward is the grader's score from 0 to 1. A task counts as passed only when every check holds. A desk session is graded against the one correct list of actions and credit stops at the first wrong one, because every later size depends on it. A session the agent leaves unfinished is graded as it stands; an unanswered question scores 0.

## Run

```bash
uv run vf-validate svgym-trading --taskset.tier all     # no model: reference solution passes, untouched task fails
uv run vf-run svgym-trading -n 5 -r 1
```

## What to expect

On the original harness (one run each, December 2026), Claude Haiku 5.5 passed 47 of 50 core tasks, 15 of 20 hard tasks and 1 of 6 expert sessions; Claude Sonnet 5.5 passed all 20 hard tasks. The rule-following tiers separate small models and do not trouble large ones. Those figures were not re-measured through this package.

## Limits

The strategies in the tasks are textbook rules, not ones that make money, and nothing here is financial advice. Bars cover a short period of 2026. Funding is not charged in the simulator.
