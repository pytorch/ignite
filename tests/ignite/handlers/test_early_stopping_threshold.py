from ignite.engine import Engine, Events
from ignite.handlers import EarlyStopping
import pytest

def run_case(mode, scores):
    idx = iter(scores)
    engine = Engine(lambda e, b: next(idx))
    es = EarlyStopping(
        patience=2,
        score_function=lambda e: e.state.output,
        trainer=engine,
        mode=mode,
        threshold=0.1,
        threshold_mode="rel",
    )
    counters = []

    @engine.on(Events.EPOCH_COMPLETED)
    def step(e):
        es(e)
        counters.append(es.counter)

    engine.run([0], max_epochs=len(scores))
    return counters


def test_max_negative_relative_threshold():
    result = run_case("max", [-10, -10.5, -11])
    assert result == [0, 1, 2]


def test_min_negative_relative_threshold():
    result = run_case("min", [-10, -9.5, -9])
    assert result == [0, 1, 2]


print("max negative:", run_case("max", [-10.0, -10.5, -11.0]))
print("min negative:", run_case("min", [-10.0, -9.5, -9.0]))
print("max positive control:", run_case("max", [10.0, 9.5, 9.0]))