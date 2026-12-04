from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Generator, Protocol


class FSDP2PreReduceCollector(Protocol):
    def on_fsdp2_pre_reduce(self, fsdp_params: list[Any], unsharded_grads: list[Any]) -> None: ...


_PATCHED = False
_ACTIVE_COLLECTOR: FSDP2PreReduceCollector | None = None
_ORIGINAL_FOREACH_REDUCE = None


def install_fsdp2_pre_reduce_patch() -> None:
    global _PATCHED, _ORIGINAL_FOREACH_REDUCE
    if _PATCHED:
        return

    from torch.distributed.fsdp._fully_shard import _fsdp_collectives, _fsdp_param_group

    original = _fsdp_collectives.foreach_reduce

    def wrapped_foreach_reduce(fsdp_params, unsharded_grads, *args, **kwargs):
        collector = _ACTIVE_COLLECTOR
        if collector is not None and unsharded_grads:
            collector.on_fsdp2_pre_reduce(fsdp_params=fsdp_params, unsharded_grads=unsharded_grads)
        return original(fsdp_params, unsharded_grads, *args, **kwargs)

    _fsdp_collectives.foreach_reduce = wrapped_foreach_reduce
    _fsdp_param_group.foreach_reduce = wrapped_foreach_reduce
    _ORIGINAL_FOREACH_REDUCE = original
    _PATCHED = True


@contextmanager
def activate_fsdp2_pre_reduce_collector(
    collector: FSDP2PreReduceCollector | None,
) -> Generator[None, None, None]:
    global _ACTIVE_COLLECTOR
    previous = _ACTIVE_COLLECTOR
    _ACTIVE_COLLECTOR = collector
    try:
        yield
    finally:
        _ACTIVE_COLLECTOR = previous
