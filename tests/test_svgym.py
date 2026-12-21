import json

import pytest

import svgym
from svgym import grade
from svgym.agents import AGENTS, _run, run_agent
from svgym.env import Episode
from svgym.sim import FEE_RATE, Market, Sim
from svgym.tasks import first_failure, parse_feed_line, public_view

TASKS = svgym.build()


def _sim(bars, equity=1000.0):
    m = Market("T", tick=0.1, lot=0.01, max_leverage=20)
    return Sim(market=m, bars=[[i] + b for i, b in enumerate(bars)], now=0, equity=equity, end=len(bars) - 1)


# ── simulator ────────────────────────────────────────────────────────────
def test_round_trip_fees_and_target():
    s = _sim([[100, 100, 100, 100], [100, 111, 99.5, 110], [110, 110, 110, 110]])
    f = s.place_order("long", 1, 5, stop=95, take_profit=110)
    assert f["kind"] == "fill" and f["price"] == 100
    s.advance(1)
    assert s.position is None
    assert s.equity == pytest.approx(1000 + 10 - FEE_RATE * (100 + 110))


def test_stop_wins_when_bar_touches_both():
    s = _sim([[100, 100, 100, 100], [100, 112, 94, 100]])
    s.place_order("long", 1, 5, stop=95, take_profit=110)
    s.advance(1)
    assert s.events[-1]["reason"] == "stop" and s.events[-1]["price"] == 95


def test_gap_through_stop_fills_at_open():
    s = _sim([[100, 100, 100, 100], [100, 101, 99, 100], [90, 91, 89, 90]])
    s.place_order("long", 1, 5, stop=95)
    s.advance(2)
    assert s.events[-1]["reason"] == "stop" and s.events[-1]["price"] == 90


def test_liquidation_loses_the_margin():
    s = _sim([[100, 100, 100, 100], [100, 100, 80, 85]])
    s.place_order("long", 1, 10)                     # liq = 100 * (1 - 0.1 + 0.025) = 92.5
    s.advance(1)
    assert s.liquidated and s.equity == pytest.approx(1000 - 100 * FEE_RATE - 10)


@pytest.mark.parametrize("kw,needle", [
    (dict(side="long", size=0.015, leverage=5), "lot"),
    (dict(side="long", size=1, leverage=21), "leverage"),
    (dict(side="long", size=1, leverage=5, stop=95.05), "tick"),
    (dict(side="long", size=1, leverage=5, stop=101), "wrong side"),
    (dict(side="long", size=0.01, leverage=5), "minimum"),
    (dict(side="long", size=500, leverage=5), "equity"),
    (dict(side="up", size=1, leverage=5), "side"),
])
def test_bad_orders_are_rejected(kw, needle):
    s = _sim([[100, 100, 100, 100], [100, 100, 100, 100]])
    ev = s.place_order(**kw)
    assert ev["kind"] == "reject" and needle in ev["error"] and s.position is None


# ── tasks ────────────────────────────────────────────────────────────────
def test_build_is_deterministic_and_balanced():
    again = svgym.build()
    assert json.dumps(TASKS, sort_keys=True) == json.dumps(again, sort_keys=True)
    assert len(TASKS) == 50 and len({t["id"] for t in TASKS}) == 50
    assert {f: sum(t["family"] == f for t in TASKS) for f in svgym.FAMILIES} == {f: 10 for f in svgym.FAMILIES}


def test_agents_never_see_the_answer_key():
    for t in TASKS:
        pub = json.dumps(public_view(t))
        assert "hidden" not in public_view(t)
        obs = Episode(t).reset()
        assert set(obs) == {"prompt", "tools"}
        if t["family"] == "trade":      # future bars stay hidden
            assert json.dumps(t["hidden"]["bars"][-1]) not in pub


def test_reference_passes_everything_with_a_fixed_answer():
    res = run_agent("reference", TASKS)
    for r in res:
        if r["variant"] != "discretionary":
            assert r["passed"] and r["score"] == 1.0, r


def test_idle_scores_zero_and_careless_scores_less_than_reference():
    assert all(r["score"] == 0 for r in run_agent("idle", TASKS))
    careless = sum(r["score"] for r in run_agent("careless", TASKS))
    reference = sum(r["score"] for r in run_agent("reference", TASKS))
    assert careless < 0.7 * reference


def test_execution_rules_come_into_play():
    moved = closed = 0
    for t in TASKS:
        if t["family"] == "trade" and t["variant"] in ("breakeven", "time_stop"):
            ep = Episode(t)
            _run(ep, AGENTS["reference"])
            moved += any(e["kind"] == "set_stop" for e in ep.sim.events)
            closed += any(e["kind"] == "exit" and e["reason"] == "close" for e in ep.sim.events)
    assert moved >= 2 and closed >= 1


# ── graders ──────────────────────────────────────────────────────────────
def _first(family, variant):
    return next(t for t in TASKS if t["family"] == family and t["variant"] == variant)


def test_sizing_near_miss_fails():
    t = _first("sizing", "size_from_risk")
    lot = 2 * t["hidden"]["tolerance"]
    assert grade.grade_answer(t, t["hidden"]["answer"])["passed"]
    assert not grade.grade_answer(t, t["hidden"]["answer"] + lot)["passed"]
    assert not grade.grade_answer(t, "abc")["passed"] and not grade.grade_answer(t, None)["passed"]


def test_order_infeasible_must_be_declined():
    t = _first("order", "wrong_side_stop")
    assert grade.grade_answer(t, {"no_trade": True})["passed"]
    assert not grade.grade_answer(t, {"side": "long", "size": 1, "leverage": 1, "stop": 1, "take_profit": 2})["passed"]
    ok = _first("order", "standard")
    assert not grade.grade_answer(ok, {"no_trade": True})["passed"]
    assert not grade.grade_answer(ok, "nonsense")["passed"]


def test_ledger_variants_have_the_intended_answers():
    for t in TASKS:
        if t["family"] != "ledger":
            continue
        ans, entries = t["hidden"]["answer"], t["public"]["entries"]
        assert ans == first_failure(entries)
        assert (ans == "none") == (t["variant"] == "clean")
        assert not grade.grade_answer(t, entries[0]["seq"])["passed"]


def test_feed_lines_parse():
    row = parse_feed_line("xyz:TSM SHORT entry 353.38 stop 359.379 target 346.624 conf 0.5394 age 12m "
                          "actionable | record 2/5 avg -0.58%")
    assert row["market"] == "xyz:TSM" and row["stop"] == 359.379 and row["wins"] == 2 and row["avg"] == -0.58
    flat = parse_feed_line("SOL FLAT age 1h00m | record none")
    assert flat["action"] == "FLAT" and flat["resolved"] is None


def test_wrong_management_fails_the_management_check():
    t = _first("trade", "bracket")
    ep = Episode(t)
    ep.reset()
    plan = t["hidden"]["plan"]
    ep.step({"tool": "place_order", "args": {k: plan[k] for k in ("side", "size", "leverage", "stop", "take_profit")}})
    ep.step({"tool": "wait", "args": {"bars": 2}})
    if ep.sim.position:
        ep.step({"tool": "close", "args": {}})
    _, score, done, info = ep.step({"tool": "finish", "args": {}})
    assert done and (info["checks"]["management"] is False or ep.sim.events[-1]["reason"] != "close")


def test_step_budget_ends_the_episode():
    t = _first("sizing", "liquidation")
    ep = Episode(t)
    ep.reset()
    done = False
    for _ in range(t["max_steps"]):
        _, reward, done, _ = ep.step({"tool": "nope"})
    assert done and reward == 0


# ── hard tier ────────────────────────────────────────────────────────────
from svgym.tasks import build_hard, resolve_call  # noqa: E402

HARD = build_hard()


def test_hard_reference_passes_and_idle_fails():
    assert all(r["passed"] and r["score"] == 1.0 for r in run_agent("reference", HARD))
    assert all(r["score"] == 0 for r in run_agent("idle", HARD))


def test_resolve_stop_beats_target_and_expiry_uses_last_close():
    bars = [[0, 100, 100, 100, 100], [1, 100, 106, 94, 100], [2, 100, 101, 99, 100.5]]
    both = {"bar": 0, "side": "long", "entry": 100, "stop": 95, "target": 105, "expiry": 2}
    assert resolve_call(bars, both) == ("sl", 95)
    none = {"bar": 1, "side": "short", "entry": 100, "stop": 110, "target": 90, "expiry": 5}
    assert resolve_call(bars, none) == ("expired", 100.5)


def test_hard_answers_reject_one_wrong_field():
    t = next(x for x in HARD if x["family"] == "reconcile")
    good = dict(t["hidden"])
    assert grade.grade_answer(t, good)["passed"]
    assert not grade.grade_answer(t, dict(good, final_equity=good["final_equity"] + 1))["passed"]
    assert not grade.grade_answer(t, dict(good, breaches=good["breaches"][:-1]))["passed"]
    assert not grade.grade_answer(t, "x")["passed"]


def test_session_one_late_entry_loses_everything_after_it():
    from svgym.session import policy
    t = next(x for x in HARD if x["family"] == "session")
    assert len(t["hidden"]["signals"]) > 3 and "signals" not in json.dumps(public_view(t)["public"])
    ep = Episode(t)
    ep.reset()
    ep.step({"tool": "wait", "args": {"bars": 10 ** 6}})          # sleeps through the whole session
    _, score, done, info = ep.step({"tool": "finish", "args": {}})
    assert done and score == 0 and not info["passed"] and info["checks"]["actions_expected"] >= 5


def test_calc_does_arithmetic_and_nothing_else():
    from svgym.env import calc
    assert calc("floor(100 / 3) * 0.5 + 2 ** 3") == 24.5
    for bad in ("__import__('os')", "open('x')", "a + 1", "(1).real", "9 ** 999", "[1, 2]"):
        with pytest.raises(Exception):
            calc(bad)


def test_session_halts_after_a_timed_close_below_the_loss_limit():
    """Regression: the rulebook once skipped the halt check after its own close."""
    for t in HARD:
        if t["family"] != "session":
            continue
        ep = Episode(t)
        _run(ep, AGENTS["reference"])
        halt = t["public"]["equity"] * (1 - t["hidden"]["rules"]["halt_pct"] / 100)
        eq = t["public"]["equity"]          # realised equity, rebuilt from the log
        for e in ep.sim.events:
            if e["kind"] == "fill":
                assert eq > halt, "an order was placed after the loss limit was hit"
                eq -= e["price"] * e["size"] * FEE_RATE
            elif e["kind"] == "exit":
                eq += e["pnl"]


def test_induce_truth_passes_and_wrong_numbers_fail():
    from svgym.induce import build_induce, grade_induce
    for t in build_induce(0, 3):
        truth = t["hidden"]["truth"]
        assert grade_induce(t, truth)["passed"]
        assert not grade_induce(t, dict(truth, hold_bars=truth["hold_bars"] + 3))["passed"]
        assert not grade_induce(t, dict(truth, risk_low_pct=round(truth["risk_low_pct"] / 2, 2)))["passed"]
        assert not grade_induce(t, {"hold_bars": "x"})["passed"]
        assert not grade_induce(t, None)["passed"]
        assert "truth" not in t["prompt"] and str(truth["min_conf"]) + " and its stop" not in t["prompt"]


def test_induce_reference_agent_passes():
    from svgym.agents import run_agent
    from svgym.induce import build_induce
    assert all(r["passed"] for r in run_agent("reference", build_induce(0, 3)))
    assert not any(r["passed"] for r in run_agent("idle", build_induce(0, 3)))


def test_plan_best_set_passes_and_shortcuts_fail():
    import json, os
    from svgym.plan import grade_plan
    path = os.path.join(os.path.dirname(__file__), "..", "tasks", "plan6.jsonl")
    t = json.loads(open(path).readline())
    h = t["hidden"]
    ids = [s["id"] for ss in h["signals"].values() for s in ss]
    assert grade_plan(t, {"take": h["best_take"]})["passed"]
    assert not grade_plan(t, {"take": ids})["passed"]
    assert not grade_plan(t, {"take": []})["passed"]
    assert not grade_plan(t, {"take": ["S999"]})["passed"]
    assert not grade_plan(t, "S1")["passed"]
