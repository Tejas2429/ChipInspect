"""Conservative recovery of a regressed fine-tune, selected on validation only."""


def recover_state(baseline, fine_tuned, mode):
    if baseline.keys() != fine_tuned.keys():
        raise ValueError("Checkpoint architectures differ")
    if mode not in {"restore_bn", "restore_backbone_bn", "blend_quarter"}:
        raise ValueError("Unknown recovery operation")
    result = {}
    for key, original in baseline.items():
        updated = fine_tuned[key]
        if original.shape != updated.shape or original.dtype != updated.dtype:
            raise ValueError(f"Incompatible checkpoint tensor: {key}")
        normalization = key.endswith(("running_mean", "running_var", "num_batches_tracked"))
        backbone = key.startswith("model.") and int(key.split(".")[1]) < 10
        if mode == "blend_quarter":
            value = original * 0.75 + updated * 0.25 if original.is_floating_point() else original
        elif normalization and (mode == "restore_bn" or backbone):
            value = original
        else:
            value = updated
        result[key] = value.clone()
    return result
