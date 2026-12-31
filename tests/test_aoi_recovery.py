import json
from pathlib import Path

import pytest

from scripts.train import bias_warmup_rate


def test_low_lr_adamw_does_not_get_default_bias_spike():
    assert bias_warmup_rate("AdamW", 0.00015) <= 0.00015
    assert bias_warmup_rate("AdamW", 0.2) == 0.1
    assert bias_warmup_rate("SGD", 0.001) == 0.1
    assert bias_warmup_rate("AdamW", 0.00015, 0) == 0
    for rate in [-1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            bias_warmup_rate("AdamW", 0.00015, rate)
    with pytest.raises(ValueError):
        bias_warmup_rate("AdamW", 0)


def test_recovery_preserves_weights_for_bn_ablation_and_integer_buffers():
    torch = pytest.importorskip("torch")
    from core.checkpoint_recovery import recover_state

    original = {
        "model.5.conv.weight": torch.tensor([2.0]),
        "model.5.bn.running_mean": torch.tensor([1.0]),
        "model.15.bn.running_var": torch.tensor([4.0]),
        "model.5.bn.num_batches_tracked": torch.tensor(8),
    }
    fine = {
        "model.5.conv.weight": torch.tensor([6.0]),
        "model.5.bn.running_mean": torch.tensor([3.0]),
        "model.15.bn.running_var": torch.tensor([8.0]),
        "model.5.bn.num_batches_tracked": torch.tensor(18),
    }
    recovered = recover_state(original, fine, "restore_bn")
    assert torch.equal(recovered["model.5.conv.weight"], fine["model.5.conv.weight"])
    assert recovered["model.15.bn.running_var"].item() == 4
    assert recovered["model.5.bn.num_batches_tracked"].item() == 8
    backbone = recover_state(original, fine, "restore_backbone_bn")
    assert backbone["model.5.bn.running_mean"].item() == 1
    assert backbone["model.15.bn.running_var"].item() == 8
    blend = recover_state(original, fine, "blend_quarter")
    assert blend["model.5.conv.weight"].item() == 3
    assert blend["model.5.bn.num_batches_tracked"].item() == 8
    blend["model.5.conv.weight"].zero_()
    assert original["model.5.conv.weight"].item() == 2
    with pytest.raises(ValueError, match="architectures"):
        recover_state(original, {}, "restore_bn")
    with pytest.raises(ValueError, match="operation"):
        recover_state(original, fine, "unknown")


def test_recovery_fresh_groups_exclude_all_previous_experiments():
    path = Path("data/aoi_recovery/manifest.json")
    if not path.exists():
        pytest.skip("Local research data absent")
    manifest = json.loads(path.read_text())
    final = {r["group"] for r in manifest["splits"]["test"]}
    for prior in manifest["protocol"]["prior_manifest_sha256"]:
        old = json.loads(Path(prior).read_text())
        assert not final & {r["group"] for rows in old["splits"].values() for r in rows}
    source = json.loads(Path("data/external/dspcbsd/manifest.json").read_text())
    assert not final & {r["group"] for rows in source["selected"].values() for r in rows}
    clean = Path(manifest["clean_manifest"])
    if clean.exists():
        new = json.loads(clean.read_text())["splits"]["test"]
        old = json.loads(Path("data/external/visa_clean/manifest.json").read_text())
        old_rows = [r for rows in old["splits"].values() for r in rows]
        assert not {r["id"] for r in new} & {r["id"] for r in old_rows}
        assert not {r["sha256"] for r in new} & {r["sha256"] for r in old_rows}
        assert len(new) == 100 and all(r["is_clean"] and not r["truth"] for r in new)


def test_refreshed_verifier_replays_original_training_without_holdout_groups():
    path = Path("data/aoi_recovery/verifier-training-manifest.json")
    if not path.exists():
        pytest.skip("Local verifier training data absent")
    rows = json.loads(path.read_text())["train"]
    original = json.loads(Path("data/aoi/manifest.json").read_text())["splits"]["train"]
    assert {r["sha256"] for r in original} <= {r["sha256"] for r in rows}
    assert len(rows) == len({r["sha256"] for r in rows})
    groups = {r["group"] for r in rows}
    for name in ["aoi", "aoi_recall_v2", "aoi_verifier_v3", "aoi_next_batch", "aoi_recovery"]:
        splits = json.loads((Path("data") / name / "manifest.json").read_text())["splits"]
        assert not groups & {r["group"] for s in ["val", "test"] for r in splits[s]}


def test_second_final_round_excludes_all_prior_groups_and_normal_images():
    path = Path("data/aoi_conservative/manifest.json")
    if not path.exists():
        pytest.skip("Second round research data absent")
    manifest = json.loads(path.read_text())
    groups = {r["group"] for r in manifest["splits"]["test"]}
    for prior in manifest["prior_manifest_sha256"]:
        old = json.loads(Path(prior).read_text())
        assert not groups & {r["group"] for rs in old["splits"].values() for r in rs}
    new = json.loads(Path(manifest["clean_manifest"]).read_text())["splits"]["test"]
    for earlier in ["visa_clean", "visa_recovery"]:
        old = json.loads(Path(f"data/external/{earlier}/manifest.json").read_text())
        rows = [r for rs in old["splits"].values() for r in rs]
        assert not {r["sha256"] for r in new} & {r["sha256"] for r in rows}
        assert not {r["id"] for r in new} & {r["id"] for r in rows}


@pytest.mark.parametrize("accepted,validation", [(False, False), (False, True), (True, False)])
def test_installation_refuses_failed_comparisons_before_any_file_mutation(monkeypatch, accepted, validation):
    from scripts import publish_aoi_recovery

    monkeypatch.setattr(
        publish_aoi_recovery,
        "read",
        lambda p: {"accepted": accepted} if "comparison" in p else {"validation_gain": validation},
    )
    monkeypatch.setattr(
        publish_aoi_recovery.shutil,
        "copytree",
        lambda *a, **kw: pytest.fail("Rejected bundle must not be copied"),
    )
    with pytest.raises(ValueError, match="keep current"):
        publish_aoi_recovery.main()
