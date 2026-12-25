import vsl_core as _vsl_core

from .adapter import StrandsAdapter
from .integration import VSLGateDenied, VSLGateError, VSLToolGate, tool_arguments

__version__ = "0.1.0"

# require_bool, the check behind Invariant rules, arrived in vsl-core 0.6.0.
_MIN_VSL_CORE = (0, 6, 0)
_found = tuple(int(part) for part in _vsl_core.__version__.split(".")[:3])
if _found < _MIN_VSL_CORE:
    raise ImportError(
        f"vsl-strands {__version__} needs vsl-core >= 0.6.0, found {_vsl_core.__version__}. "
        "Upgrade: pip install --upgrade super-semantics-vsl"
    )

__all__ = [
    "StrandsAdapter",
    "VSLGateDenied",
    "VSLGateError",
    "VSLToolGate",
    "tool_arguments",
]
