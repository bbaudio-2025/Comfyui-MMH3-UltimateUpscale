"""
Optional torch.compile of the Steppe networks: the per band functions of the transformer blocks (window attention,
temporal convolution, feed forward) are compiled, the Python loops over bands and chunks stay eager. About 20%
faster on large outputs after a warm-up of a few seconds per new band shape (first run, new resolutions). Needs a
working torch.compile backend (Triton); if compilation fails, the network falls back to eager mode with a warning.

    from steppe import compile_network, load_upscaler

    upscaler = load_upscaler("steppe_flux_2_200M_1step.safetensors")
    upscaler.model.to("cuda")
    compile_network(upscaler.model)
"""

import logging
import weakref
from typing import Callable

import torch
import torch.nn as nn

logger = logging.getLogger("steppe")

# per band methods of the transformer blocks of every network (FLUX.2 / translator, Wan 2.1, H3 video)
COMPILED_METHODS = (
    "_attention", "_spatial_attention", "_temporal_mixing", "_feed_forward", "_spatiotemporal_attention",
)


class CompileState:
    """
    Shared by all compiled functions of one network: a failure anywhere switches the whole network to eager mode.
    """

    def __init__(self) -> None:
        self.enabled = True


class CompiledMethod:
    """
    A block method compiled by torch.compile, with eager fallback when compilation fails. The compiled bound method
    (it holds the block) is owned by the network, which the blocks never reference; the block holds only weak
    references. A block attribute holding it directly would make a reference cycle that keeps the weights in memory
    after the network is dropped, until the cyclic garbage collector runs.
    """

    def __init__(self, function: Callable, compiled: Callable, owner: nn.Module, state: CompileState) -> None:
        self.eager = function
        self.compiled = weakref.ref(compiled)
        self.owner = weakref.ref(owner)
        self.state = state

    def __call__(self, *args, **kwargs):
        if self.state.enabled:
            try:
                return self.compiled()(*args, **kwargs)
            except torch.OutOfMemoryError:
                raise
            except Exception as error:  # missing Triton / compiler, unsupported platform
                self.state.enabled = False
                logger.warning("Steppe: torch.compile failed, running without it (%s: %s)", type(error).__name__, error)
        return self.eager(self.owner(), *args, **kwargs)


def is_compiled(model: nn.Module) -> bool:
    return getattr(model, "_steppe_compile_state", None) is not None


def compile_network(model: nn.Module) -> nn.Module:
    """
    Compiles the per band functions of the transformer blocks of a Steppe upscaler or translator network in place
    (idempotent). Weights and results are unchanged up to floating point rounding.

    returns:
        model
    """
    if is_compiled(model):
        return model
    state = CompileState()
    compiled_methods = []  # owned by the network, see CompiledMethod
    for block in model.blocks:
        for name in COMPILED_METHODS:
            function = getattr(type(block), name, None)
            if function is None:
                continue
            # one compiled function per block: compiling the bound method lets torch.compile inline the block
            compiled = torch.compile(getattr(block, name), dynamic=None)
            compiled_methods.append(compiled)
            setattr(block, name, CompiledMethod(function, compiled, block, state))
    model._steppe_compiled_methods = compiled_methods
    model._steppe_compile_state = state
    return model


__all__ = ["compile_network", "is_compiled"]
