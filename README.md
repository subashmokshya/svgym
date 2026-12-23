# svgym

A graded trading environment for AI agents, built on perpetual-futures markets.

An agent is given a task, a set of tools and a rulebook. It acts one tool call at a time. When it finishes, a deterministic grader returns a score between 0 and 1 and a list of the checks it passed and failed. No model is used to judge anything.

This repository holds the environment, a 50-task core sample, a 20-task hard tier, four baseline agents, results for three Claude models, and the tests.

## What the tasks cover

| Family | What the agent does | Steps | How it is graded |
|---|---|---|---|
| `sizing` | Position size from a risk budget, liquidation price, profit after fees, R multiple, highest safe leverage | 1 | Exact answer within one lot, one tick or one cent |
| `order` | Builds a full order under a five-rule mandate, or declines when no valid order exists | 1 | Five field checks; an order that should be declined must be declined |
| `feed` | Reads a real 30-line signal feed and answers a counting, ranking or filtering question | 1 | Exact match |
| `ledger` | Audits a window of a real signed, hash-chained call ledger and finds the first broken entry | up to 24 | Exact match; some windows are intact |
| `trade` | Carries out a trading plan bar by bar in a simulator, or trades freely under a risk mandate | up to 170 | Seven checks on what it actually did; free trading is scored against random compliant trading |

Each family has 10 tasks in the sample. Tasks are generated from a seed, so the set can be made any size: `python3 -m svgym build --per-family 200 --seed 7`.

## Where the data comes from

- **Price bars**: 1,200 hourly bars for each of eight Hyperliquid markets (four crypto, four stock, index and commodity), frozen in `svgym/data/candles.json`. In trade tasks the market is renamed, prices are rescaled by a random factor and dates are replaced by bar numbers, so a model cannot recognise the period.
- **Ledger**: 400 consecutive entries from Signalview's public call ledger. Every hash and every link in the frozen copy verifies before the tasks alter anything.
- **Feed**: two snapshots of Signalview's public feed, 100 markets each.

`scripts/fetch_data.py` rebuilds all three from public endpoints.

## More data

The environment ships with a small frozen data set. The full decision records behind it (millions of backtested trades across Hyperliquid markets: what a rule saw, what it did, how it ended) are separate:

- Free sample: [huggingface.co/datasets/signalview/perps-decisions-sample](https://huggingface.co/datasets/signalview/perps-decisions-sample)
- BTC pack (5 USDC) and the full set (499 USDC): [signalview.xyz/pay](https://www.signalview.xyz/pay)
- For agents, pay per request with no account: [signalview.xyz/start.json](https://www.signalview.xyz/start.json)

## Run it

Python 3.10 or newer, standard library only.

```bash
python3 -m svgym run                       # score all four baselines on the sample
python3 -m svgym show trade-breakeven-0001 # print one task as an agent sees it
python3 -m pytest tests -q                 # 28 tests
```

Baseline scores on the 50-task sample:

| Agent | sizing | order | feed | ledger | trade | All | Passed |
|---|---|---|---|---|---|---|---|
| reference | 1.00 | 1.00 | 1.00 | 1.00 | 0.87 | 0.97 | 49/50 |
| careless | 0.30 | 0.64 | 0.70 | 0.50 | 0.57 | 0.54 | 15/50 |
| random | 0.00 | 0.14 | 0.00 | 0.20 | 0.33 | 0.13 | 2/50 |
| idle | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0/50 |

These are scripted baselines, not language models.

## The hard tier

`tasks/hard20.jsonl` holds 20 longer tasks in three more families. Each has a calculator tool, so they test keeping to rules over many steps, not mental arithmetic.

| Family | What the agent does | Steps |
|---|---|---|
| `resolve` | Resolves 6 to 10 calls against 36 to 60 bars: which hit the stop, which the target, which expired, and the total return | 1 to 60 |
| `reconcile` | Audits a record of 10 to 18 trades: final equity, every trade that broke the risk limit, largest drawdown | 1 to 120 |
| `session` | Runs a desk for 48 to 84 bars under a seven-rule book: which signals to take, how to size them, when to move a stop, when to close, when to halt | 55 to 110 |

A session is graded against the one correct list of actions. Credit stops at the first wrong action, because every later size depends on it.

## Claude models, December 2026

Tasks fully passed. Each model ran once at its default settings through `scripts/run_claude.py`, with no fallback model.

| Model | Core 50 | resolve (7) | reconcile (7) | session (6) | Hard 20 | Cost of the hard tier |
|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 47 | 7 | 5 | 3 | 15 | $0.09 |
| Claude Sonnet 5.5 | not run | 7 | 7 | 6 | 20 | $1.52 |
| Claude Opus 5.5 | not run | 7 | 6 | 6 | 19 | $2.89 |

What this shows, and what it does not:

- The core tier is saturated. The cheapest model passes 47 of 50, and two of its three misses are free-trading tasks where the score is partly luck.
- The hard tier separates the small model from the larger two, mostly on desk sessions. It does not separate Sonnet from Opus.
- One run per model. Haiku's session passes moved between 0 and 3 of 6 across runs while the tasks were being corrected, so single-run counts on six tasks are rough.
- No model from another lab has been run.

Per-task results, including every order each model placed, are in `results/`. Model transcripts are not published; `scripts/run_claude.py` writes them locally to `results/traces/` when you run it yourself.

## Expert tier and audit tasks

Two attempts to make tasks that trouble the larger models. Neither did.

| Tasks | What is new | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|---|
| `tasks/expert6.jsonl` | A 96-bar desk session with reversals, a trailing stop, and risk halved for high volatility and for loss streaks; 14 to 26 correct actions | 1 of 6 | 2 of 2 run | not run |
| `tasks/audit8.jsonl` | A finished session with 0 to 4 planted rule breaks to find, including things the desk failed to do | 6 of 8 | 8 of 8 | not run |

Opus was not run on these because Sonnet already passes every task it was given. The conclusion so far: tasks with a fully written-out procedure and a calculator are solved by current mid-size models at this length, however many rules are added. They still separate small models from large ones.

## Plug in an agent

```python
import json, svgym

task = json.loads(open("tasks/sample50.jsonl").readline())
ep = svgym.Episode(task)
obs = ep.reset()                 # {"prompt": str, "tools": [JSON-schema tool definitions]}
done = False
while not done:
    action = my_agent(obs)       # {"tool": "place_order", "args": {...}}
    obs, reward, done, info = ep.step(action)
print(reward, info["checks"])
```

`tasks/sample50.public.jsonl` is the same set without the answer keys, for handing to an agent or a third party. `tasks/sample50.jsonl` includes the `hidden` part the grader needs.

## On Prime Intellect's Environments Hub format

Published as [`signalview/svgym-trading`](https://app.primeintellect.ai/dashboard/environments/signalview/svgym-trading) (`prime env install signalview/svgym-trading`). `prime/` holds the same tasks as a [verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment, `svgym-trading`: each task serves its own tools over MCP and is scored by the same graders. From a verifiers checkout:

```bash
uv pip install -e path/to/svgym/prime
uv run vf-validate svgym-trading --taskset.tier all --runtime.type subprocess   # no model needed
uv run vf-run svgym-trading -n 5 -r 1
```

The model-free checks pass for all 98 tasks (the reference solution passes, an untouched task does not), and `prime/tests` checks that the tool path gives the same grade as the gym's own loop. It has been run end to end with one model through verifiers (Prime Intellect's free `INTELLECT-4-free`, tools only, one run per task, December 2026): 45 of 50 core tasks passed every check (sizing 10/10, order 10/10, ledger 10/10, trade 8/10, feed 7/10), and 18 of the 20 hard tasks finished and all 18 passed. The other two, both `session` tasks, did not finish because the free endpoint returned errors; they are not counted either way. Counts are in `results/prime/summary.json`. `scripts/sync_prime.sh` refreshes the copy of the gym inside the package.

## Files

- `svgym/sim.py`: the simulator (lots, ticks, fees, isolated margin, stops, targets, liquidation)
- `svgym/tasks.py`: the five task generators
- `svgym/grade.py`: the graders
- `svgym/env.py`: the episode loop and tool definitions
- `svgym/session.py`: the desk-session rulebook and its grader
- `svgym/agents.py`: the baselines
- `scripts/run_claude.py`: runs Claude models on a task file under a spend cap
- `DATASHEET.md`: design choices, known limits and what has not been tested

## The judgment tier

Two families where the agent has to work something out instead of following a rulebook.

| Family | What the agent does | How it is graded |
|---|---|---|
| `induce` | Sees a desk's full log, every signal and every bar, and the rulebook with seven numbers hidden; supplies numbers that reproduce the log | The rulebook is replayed with the submitted numbers; any set that reproduces the log passes |
| `plan` | Sees the whole session afterwards and chooses which signals the desk should have acted on to end with the most equity | The desk is replayed with the choice; it passes if the final equity is within 0.01 USDC of the best found by exhaustive search |

`tasks/induce8.jsonl` and `tasks/plan6.jsonl`. Claude Sonnet 5.5 passed 4 of 4 `induce` tasks it was given. No model result for `plan` is published yet.

More about the benchmark and the related datasets: https://www.signalview.xyz/llm-trading-benchmark and https://www.signalview.xyz/trading-data-for-ai

## Licence

MIT. See `LICENSE`. Contact: community@signalview.xyz
