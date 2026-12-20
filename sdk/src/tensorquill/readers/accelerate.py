"""Checkpoint files written by Accelerate save_state."""

from collections.abc import Mapping

from .huggingface import _common_file


class AccelerateCheckpointReader:
    """A loader or sampler file is conditional in Accelerate's checkpoint folders."""

    name = "accelerate"
    _weak_model = True
    _load_only = True

    @staticmethod
    def file_component(filename):
        lower = filename.lower()
        if lower.startswith("random_states"):
            return "rng"
        if lower.startswith(("sampler", "dl_state_dict")):
            return "data"
        return _common_file(lower)

    @staticmethod
    def layout(manifest, *, read_json):
        components = manifest.get("components")
        rng = components.get("rng") if isinstance(components, Mapping) else None
        files = rng.get("files") if isinstance(rng, Mapping) else None
        if isinstance(files, list) and any(isinstance(f, str) and f.lower().startswith("random_states") for f in files):
            return {"data_optional": True}
        return None
