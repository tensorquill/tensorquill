"""Recognise TorchData iterator positions in checkpoint state."""


class TorchDataCheckpointReader:
    """Identify a StatefulDataLoader by the presence of either iterator counter."""

    name = "torchdata"
    _iterator_fields = ("_num_yielded", "_sampler_iter_yielded")

    @staticmethod
    def data_state(value):
        if any(key in value for key in TorchDataCheckpointReader._iterator_fields):
            return True
        return None
