from .base import ScheduledItem, Scheduler, SchedulerOutput
from .adaptive import AdaptiveScheduler
from .chunked import ChunkedPrefillScheduler
from .continuous import ContinuousBatchScheduler
from .static import DynamicBatchScheduler, StaticBatchScheduler

REGISTRY = {
    "static": StaticBatchScheduler,
    "dynamic": DynamicBatchScheduler,
    "continuous": ContinuousBatchScheduler,
    "chunked": ChunkedPrefillScheduler,
    "adaptive": AdaptiveScheduler,
}


def make_scheduler(name: str, kv, **kwargs) -> Scheduler:
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown scheduler {name!r}; choose from {sorted(REGISTRY)}")
    return cls(kv, **kwargs)


__all__ = ["Scheduler", "SchedulerOutput", "ScheduledItem", "REGISTRY", "make_scheduler"]
