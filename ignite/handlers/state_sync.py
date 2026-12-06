from typing import Iterable, Optional, Sequence, Union

from ignite.engine import Engine, Events


class StateSyncHandler:
    def __init__(
        self,
        source_engine: Engine,
        attributes: Optional[Sequence[str]] = None,
        prefix: str = "",
        target_engine: Optional[Engine] = None,
    ) -> None:
        if not isinstance(source_engine, Engine):
            raise TypeError(f"Argument source_engine should be an Engine, got {type(source_engine)}.")

        if target_engine is not None and not isinstance(target_engine, Engine):
            raise TypeError(
                f"Argument target_engine should be an Engine or None, got {type(target_engine)}."
            )

        if not isinstance(prefix, str):
            raise TypeError(f"Argument prefix should be a str, got {type(prefix)}.")

        if attributes is None:
            attrs: Iterable[str] = ("epoch", "iteration")
        else:
            if isinstance(attributes, (str, bytes)) or not isinstance(attributes, Iterable):
                raise TypeError(
                    "Argument attributes must be a non-string iterable of attribute names."
                )
            attrs = list(attributes)
            if len(attrs) == 0:
                raise ValueError("Argument attributes must not be empty.")
            for attr in attrs:
                if not isinstance(attr, str) or not attr:
                    raise ValueError(f"Each attribute name must be a non-empty str, got {attr!r}.")

        self.source_engine = source_engine
        self.attributes = tuple(attrs)
        self.prefix = prefix
        self.target_engine = target_engine

    def __call__(self, engine: Optional[Engine] = None) -> None:
        dest_engine = self.target_engine or engine
        if dest_engine is None:
            raise ValueError("Target engine must be provided either on initialization or when called.")

        for attr in self.attributes:
            if hasattr(self.source_engine.state, attr):
                value = getattr(self.source_engine.state, attr)
                setattr(dest_engine.state, f"{self.prefix}{attr}", value)

    def attach(
        self,
        engine: Engine,
        event: Union[str, Events] = Events.STARTED,
    ) -> None:
        if not isinstance(engine, Engine):
            raise TypeError(f"Argument engine should be an Engine, got {type(engine)}.")
        engine.add_event_handler(event, self)
