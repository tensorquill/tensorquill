"""A declared physical stack and the complete readings of one optimizer update."""


def case():
    blocks = []
    layers, norms = {}, {}
    for index in range(36):
        name = f"blocks.{index}"
        parameter = f"{name}.weight"
        blocks.append(dict(index=index, layer=name, trainable=[parameter], frozen=[]))
        layers[name] = dict(mean=0., std=1., abs_max=2., zero_frac=0.)
        norms[parameter] = "inf" if index < 18 else 1.
    row = dict(schema_version=1, run_id="boundary", rank=0, attempt=2, step=42, ts=42.,
               layers=layers, grad_norm="inf", grad_norms=norms, step_skipped=False)
    layout = dict(v=1, kind="sequential", scope="full", attempt=2, blocks=blocks)
    return row, dict(run_id="boundary", config={"tensorquill_gradient_layout": layout})
