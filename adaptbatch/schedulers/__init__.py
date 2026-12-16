from .base import ScheduledItem, Scheduler, SchedulerOutput
from .adaptive import AdaptiveScheduler
from .chunked import ChunkedPrefillScheduler
from .continuous import ContinuousBatchScheduler
from .harp import HARPBatchScheduler
from .rl_policy import BoundedRLScheduler
from .static import DynamicBatchScheduler, StaticBatchScheduler

REGISTRY = {
    "static": StaticBatchScheduler,
    "dynamic": DynamicBatchScheduler,
    "continuous": ContinuousBatchScheduler,
    "chunked": ChunkedPrefillScheduler,
    "adaptive": AdaptiveScheduler,
    "harp": HARPBatchScheduler,
    "rl": BoundedRLScheduler,
}


def make_scheduler(name: str, kv, **kwargs) -> Scheduler:
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown scheduler {name!r}; choose from {sorted(REGISTRY)}")
    return cls(kv, **kwargs)


__all__ = [
    "Scheduler",
    "SchedulerOutput",
    "ScheduledItem",
    "REGISTRY",
    "make_scheduler",
    "HARPBatchScheduler",
    "BoundedRLScheduler",
]
