import numpy as np
import pytest


def test_patch_bank_fit_predict_save_load_and_tamper(tmp_path):
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models")
    from core.anomaly import PatchBank
    from core.inference import ModelUnavailable

    torch.manual_seed(42)
    # Random encoder for offline plumbing test only; no claim of real anomaly quality.
    resnet = models.resnet18(weights=None)
    backbone = torch.nn.Sequential(
        resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1, resnet.layer2
    )
    model = PatchBank(backbone)
    rng = np.random.default_rng(42)
    images = [rng.integers(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(5)]
    model.fit(images[:3], images[3:], max_patches=128)
    before = model.predict(images[0])
    assert np.isfinite(before[0]) and before[1].shape == (28, 28)
    model.save(tmp_path)
    loaded = PatchBank.load(tmp_path)
    after = loaded.predict(images[0])
    assert after[0] == pytest.approx(before[0], abs=1e-5)
    assert np.allclose(after[1], before[1], atol=1e-5)
    (tmp_path / "bank.npy").write_bytes(b"damaged")
    with pytest.raises(ModelUnavailable, match="checksum"):
        PatchBank.load(tmp_path)
