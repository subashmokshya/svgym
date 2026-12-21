# Datasheet

## Purpose

To train and evaluate agents on the part of trading that can be marked right or wrong: arithmetic under venue rules, following a mandate, reading structured market data, checking a record's integrity, and carrying out a plan over many steps without drifting from it.

It does not claim to teach a model to make money. See "Outcome scores" below.

## Simulator rules

Stated in full in every task prompt. Sizes are lot multiples and prices are tick multiples. The taker fee is 0.045% of notional per side. The minimum order is 10 USDC. Margin is isolated. The maintenance rate is 1 / (2 x maximum leverage). Market actions fill at the next bar's open. Inside a bar the order of checks is liquidation, stop, target, so a bar that touches both stop and target exits at the stop. A gap through a stop or target fills at the open.

These follow the shape of a real perpetuals venue. They are the environment's own rules and do not reproduce any exchange exactly. Funding payments, slippage, partial fills and order-book depth are not modelled.

## Grading

- Every grader is code. The same actions always give the same score.
- `score` is the share of checks passed. `passed` is true only when all of them pass. Use `passed` as the headline number; `score` gives partial credit and is generous to near misses.
- The answer key lives in each task's `hidden` field and is never included in an observation. A test asserts this for every task.
- In `order`, two tasks in ten have no valid order. Declining is the only correct answer there, and declining a valid order scores zero.
- In `ledger`, two windows in ten are intact, so "always report a failure" does not work. Three have a body edited with its own hash recomputed, which only the link check catches.
- In `trade` execution tasks the grader reads the event log: was the entry at the right bar and side, were size, leverage, stop and target right, was the stop moved or the position closed at the right bar and only then, and was anything rejected. Tasks are drawn so that the managing rule comes into play in four of every five.

## Outcome scores

Three tasks in ten in the `trade` family are free trading under a mandate. Their score is `process x outcome`:

- `process` starts at 1 and loses a quarter for each mandate breach. Liquidation or never trading sets it to 0.
- `outcome` is the percentile of the agent's final equity among 300 random trades that keep the same mandate over the same bars.

One episode of trading is mostly luck. The reference rule (trade with the 48-bar trend) scores 0.41 to 0.69 on these three. Treat the outcome number as noisy on any single task and meaningful only across many. The other 47 tasks have a single right answer.

## Leakage

- Trade tasks disguise the market name, rescale prices and drop dates. The bars are from November and December 2026.
- Feed and ledger tasks use real public data with real market names. Their answers come from the text shown in the task, not from outside knowledge.
- A model trained on this sample would learn the sample. Fresh sets come from new seeds; fresh price history comes from rerunning `scripts/fetch_data.py`.

## What running real models changed

- The first two hard families and all five core families turned out to be easy for current models. Only desk sessions hold up, and only against the smallest model.
- A time-stop rule said "the fill bar" while the tool reply reported the order bar. Models followed the reply. The reply now reports `fill_bar` and the rule names it.
- In the desk session, two models stopped trading after a timed close took equity below the loss limit. The reference rulebook did not, because it only checked the limit after stop and target exits. The models' reading was the sensible one. The rule now says so explicitly, the reference follows it, and a test rebuilds equity from the event log to confirm no order follows a breach.
- Before the calculator tool was added, most session failures were sizes one lot off. With it, the remaining failures are missed stop moves, late entries and miscounted cooldowns.

## Known limits

- Top models pass nearly everything. For frontier-model training or evaluation the sessions need to be longer or carry more rules; the generators take those as parameters, but no harder setting has been tested.

- The `reference` baseline reads the answer key for `sizing`, `order`, `feed`, `resolve` and `reconcile`. It proves the grader accepts the key, not that an independent solver reaches it. Four sizing keys and one order key were checked by hand. `ledger` and `trade` are solved through the tools.
- Three Claude models have been run once each (see README). No other lab's model has been run. Difficulty labels in the task files are estimates and were not revised after the runs.
- Eight markets and fifty days of hourly bars. No order book, no news, no multi-market portfolios.
- Size, stop and target checks allow half a lot or half a tick. The target check in `order` allows one tick, because rounding a midpoint can go either way.
- The code and tasks are under the MIT licence. Signalview's ledger and feed are its own data. The price bars come from Hyperliquid's public API; we found no published terms on redistributing them, and `scripts/fetch_data.py` rebuilds them from the source.
