"""Keep device tensors alive for the duration of a forward pass.

The caching allocator reuses a block as soon as the Python tensor holding it is
freed, but kernels run asynchronously: a tensor freed in the middle of a forward
can have its block handed to a new tensor while the kernel that writes the old
one is still queued, so the new tensor gets garbage (observed as 1e35 values,
NaN, and results that change on every repeat of the same forward). Nothing in
Python can tell which producer is still in flight, so the robust fix is to not
free anything for the length of a step: every op output is registered with
`Guard` and the list is drained only at `flush()`, which waits for the device
first.

Flush often, not once per step. On the 43-layer DSV4 a decode step with no
flush cost 13.5 s against 2.7 s when draining every layer; the per-layer wall
time ramped 79 ms -> 677 ms down the stack, i.e. the allocator's cost grows
with the live set. The window only has to cover the ops still in flight, so a
few layers is enough: `dsv4_sgl` drains every 4.
"""
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class _RetainAll(TorchDispatchMode):
    def __init__(self, guard):
        super().__init__()
        self._guard = guard

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self._guard._take(out)
        return out


class Guard:
    """Context manager; also usable as `with Guard() as g: ... g.flush()`."""

    def __init__(self):
        self._keep = []
        self._mode = None

    def _take(self, obj):
        if isinstance(obj, torch.Tensor):
            if obj.device.type != "cpu":
                self._keep.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                self._take(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                self._take(item)

    def flush(self):
        # The device must have finished with the region before it goes back to
        # the allocator; freeing before the wait is what corrupts the next step.
        torch.tpu.synchronize()
        self._keep.clear()

    def __enter__(self):
        self._mode = _RetainAll(self)
        self._mode.__enter__()
        return self

    def __exit__(self, *exc):
        self.flush()
        self._mode.__exit__(*exc)
        return False
