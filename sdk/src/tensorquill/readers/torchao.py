"""Read represented tensor values and recognize prepared linear layers without importing the optional library."""

import sys
from functools import partial
from threading import Lock
from types import ModuleType


def _prepared_linear_type():
    """A prepared linear layer calls a child on its weight. Only the layer returns the activation."""
    api = sys.modules.get("torchao.quantization.qat")
    if type(api) is ModuleType:
        return vars(api).get("FakeQuantizedLinear")
    return None


_dispatch_lock = Lock()
_dispatch = None


def _prepared_linear_hook(hook):
    """Inline the hook in a traced forward. If the quantizer itself breaks the graph, run the
    standalone hook eagerly so a new output width cannot recompile it. Only the dispatcher,
    shared by all layers, goes into the compiler registry. Each module keeps its own hook."""
    global _dispatch
    with _dispatch_lock:
        if _dispatch is None:
            import torch

            def call(fn, module, args, output):
                return fn(module, args, output)

            eager = torch.compiler.disable(call)
            torch.compiler.substitute_in_graph(eager)(call)
            _dispatch = eager
    return partial(_dispatch, hook)


def _loaded(module, name):
    api = sys.modules.get("torchao." + module)
    if type(api) is ModuleType:
        return vars(api).get(name)
    return None


class _TorchAOTensors:
    name = "torchao"

    def matches(self, tensor_type):
        return any(tensor_type is kind for kind in (
            _loaded("float8.float8_training_tensor", "Float8TrainingTensor"),
            _loaded("float8.fsdp_utils", "WeightWithDynamicFloat8CastTensor"),
            _loaded("prototype.mx_formats.mx_tensor", "MXTensor"),
        ))

    def to_plain_float(self, tensor):
        """CPU eager only. Validate scales before dequantization, including all axis or block scales."""
        import torch

        package = sys.modules.get("torchao")
        version = vars(package).get("__version__") if type(package) is ModuleType else None
        if type(version) is not str or version.split("+")[0] not in ("0.18.0", "0.19.0"):
            return None
        if tensor.device.type != "cpu" or tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return None

        def dense(t):
            return type(t) is torch.Tensor and t.device == tensor.device and t.layout == torch.strided and not t.is_nested

        fp8 = (torch.float8_e4m3fn, torch.float8_e5m2)
        if type(tensor) is _loaded("float8.fsdp_utils", "WeightWithDynamicFloat8CastTensor"):
            data = tensor._tensor
            if dense(data) and data.dtype == tensor.dtype:
                return data.detach()
        elif type(tensor) is _loaded("float8.float8_training_tensor", "Float8TrainingTensor"):
            data, scale = tensor._data, tensor._scale
            if (not dense(data) or data.dtype not in fp8 or data.shape != tensor.shape
                    or not dense(scale) or scale.dtype != torch.float32 or tensor._orig_dtype != tensor.dtype):
                return None
            axis = tensor._axiswise_dim
            if axis is None:
                if scale.shape not in ((), (1,)):
                    return None
            elif axis not in (0, -1) or not data.ndim or scale.shape != (
                    (1, *data.shape[1:]) if axis == 0 else (*data.shape[:-1], 1)):
                return None
            if not (scale.isfinite() & (scale > 0)).all():
                return None
            if version.split("+")[0] == "0.18.0":
                return tensor.to_original_precision().detach()
            return tensor.to_original_precision(allow_in_graph=True).detach()
        elif type(tensor) is _loaded("prototype.mx_formats.mx_tensor", "MXTensor"):
            data, scale = tensor.qdata, tensor.scale
            if (not dense(data) or not dense(scale) or tensor.is_swizzled_scales or tensor.block_size != 32
                    or scale.dtype != torch.float8_e8m0fnu or not data.is_contiguous() or not scale.is_contiguous()
                    or tensor.ndim < 2 or tensor.shape[-1] % 32 or scale.numel() * 32 != tensor.numel()):
                return None
            if tensor.elem_dtype == torch.float4_e2m1fn_x2:
                if data.dtype != torch.uint8 or data.numel() * 2 != tensor.numel():
                    return None
            elif tensor.elem_dtype not in fp8 or data.dtype != tensor.elem_dtype:
                return None
            if (scale.view(torch.uint8) == 255).any():
                return None
            return tensor.dequantize(output_dtype=torch.float32).detach()
        return None


TORCHAO_TENSORS = _TorchAOTensors()
