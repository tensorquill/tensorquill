"""Exact module boundaries for the TorchTitan router and dispatcher layouts."""

ID_SLOTS = ((3, 1),)

ROUTERS = {
    "torchtitan.models.common.moe.moe.TokenChoiceTopKRouter",
    "torchtitan.models.common.moe.moe.RoundRobinTokenChoiceTopKRouter",
    "torchtitan.models.common.moe.moe.QuantileBalancedTopKRouter",
    "torchtitan.models.deepseek_v3.moe.DeepSeekV3Router",
    "torchtitan.models.deepseek_v4.moe.DeepSeekV4Router",
}

DISPATCHERS = {
    "torchtitan.models.common.moe.token_dispatcher.LocalTokenDispatcher",
    "torchtitan.models.common.moe.token_dispatcher.HybridEPTokenDispatcher",
}
