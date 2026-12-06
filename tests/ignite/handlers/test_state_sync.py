import pytest

from ignite.engine import Engine, Events
from ignite.handlers.state_sync import StateSyncHandler


def test_state_sync_default_attributes_on_evaluator_start():
    trainer = Engine(lambda engine, batch: batch)
    evaluator = Engine(lambda engine, batch: batch)

    trainer.state.epoch = 3
    trainer.state.iteration = 150

    handler = StateSyncHandler(trainer)
    handler.attach(evaluator, Events.STARTED)

    evaluator.run([1, 2], max_epochs=1)

    assert evaluator.state.epoch == 3
    assert evaluator.state.iteration == 150


def test_state_sync_with_prefix_and_custom_attributes():
    trainer = Engine(lambda engine, batch: batch)
    evaluator = Engine(lambda engine, batch: batch)

    trainer.state.epoch = 5
    trainer.state.iteration = 420
    trainer.state.custom_lr = 0.001

    handler = StateSyncHandler(
        trainer,
        attributes=("epoch", "custom_lr"),
        prefix="trainer_",
    )
    evaluator.add_event_handler(Events.STARTED, handler)

    evaluator.run([1], max_epochs=1)

    assert evaluator.state.trainer_epoch == 5
    assert evaluator.state.trainer_custom_lr == 0.001
    assert not hasattr(evaluator.state, "trainer_iteration")


def test_state_sync_explicit_target_engine():
    trainer = Engine(lambda engine, batch: batch)
    secondary = Engine(lambda engine, batch: batch)
    trigger_engine = Engine(lambda engine, batch: batch)

    trainer.state.epoch = 7
    handler = StateSyncHandler(trainer, attributes=("epoch",), target_engine=secondary)
    handler.attach(trigger_engine, Events.STARTED)

    trigger_engine.run([1], max_epochs=1)

    assert secondary.state.epoch == 7


def test_state_sync_invalid_args():
    trainer = Engine(lambda engine, batch: batch)

    with pytest.raises(TypeError):
        StateSyncHandler("not_an_engine")

    with pytest.raises(ValueError):
        StateSyncHandler(trainer, attributes=[])

    with pytest.raises(TypeError):
        StateSyncHandler(trainer, attributes="epoch")
