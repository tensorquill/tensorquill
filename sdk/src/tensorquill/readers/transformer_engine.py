"""Recognize loaded Transformer Engine tensors without importing CUDA extensions."""

import sys
from types import ModuleType


class _TransformerEngineTensors:
    name = "transformer_engine"

    def matches(self, tensor_type):
        for module, name in (
            ("quantized_tensor", "QuantizedTensor"),
            ("tensor.float8_tensor", "Float8Tensor"),
            ("tensor.float8_blockwise_tensor", "Float8BlockwiseQTensor"),
            ("tensor.mxfp8_tensor", "MXFP8Tensor"),
            ("tensor.mxfp4_tensor", "MXFP4Tensor"),
            ("tensor.nvfp4_tensor", "NVFP4Tensor"),
            ("tensor.hybrid_tensor", "HybridQuantizedTensor"),
            ("tensor.grouped_tensor", "GroupedTensor"),
        ):
            api = sys.modules.get("transformer_engine.pytorch." + module)
            if type(api) is ModuleType and tensor_type is vars(api).get(name):
                return True
        return False

    def to_plain_float(self, tensor):
        """No device and layout combination has qualified for capture yet."""
        return None


TE_TENSORS = _TransformerEngineTensors()
