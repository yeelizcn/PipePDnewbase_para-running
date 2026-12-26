"""vLLM 0.11.0 eager FlashAttention: enqueue notification before attention.

The cache operation is asynchronous. The callback must record an event on the
same CUDA stream; it must not interpret the Python return as GPU completion.
"""
from contextvars import ContextVar
from functools import wraps


def install_kv_write_hook(backend, callback):
    if getattr(backend, "_pd_write_hook", False):
        raise RuntimeError("KV write hook already installed in this worker")
    original_forward = backend.FlashAttentionImpl.forward
    original_write = backend.reshape_and_cache_flash
    active = ContextVar("pd_flash_layer", default=None)

    @wraps(original_forward)
    def forward(impl, layer, *args, **kwargs):
        token = active.set(layer)
        try:
            return original_forward(impl, layer, *args, **kwargs)
        finally:
            active.reset(token)

    @wraps(original_write)
    def write(*args, **kwargs):
        result = original_write(*args, **kwargs)
        layer = active.get()
        if layer is not None:
            callback(layer.layer_name)
        return result

    backend.reshape_and_cache_flash = write
    backend.FlashAttentionImpl.forward = forward
    backend._pd_write_hook = True
