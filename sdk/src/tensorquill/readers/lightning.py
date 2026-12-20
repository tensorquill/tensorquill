"""Evidence carried by a Lightning checkpoint mapping."""


from collections.abc import Mapping


class LightningCheckpointReader:
    """Recognize loop progress, including nested state recorded by older captures."""

    name = "lightning"

    @staticmethod
    def data_key(key):
        return True if "loops" in key.rsplit(".", 1)[-1].lower() else None

    @staticmethod
    def layout(manifest, *, read_json):
        other = manifest.get("other")
        if not isinstance(other, list) or "pytorch-lightning_version" not in other:
            return None
        facts = {"rng_optional": True}
        counters = manifest.get("counters")
        step = counters.get("global_step") if isinstance(counters, Mapping) else None
        if type(step) is int and 0 <= step < 2**63:
            facts["steps_completed"] = step
        return facts
