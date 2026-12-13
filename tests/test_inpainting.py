import numpy as np
import pytest
import torch
import torch.nn as nn

from src.inpainting import get_inpainter
from src.inpainting.conv_unet import ConvUNet
from src.inpainting.losses import InpaintingLoss
from src.inpainting.pconv import PartialConv2d, PConvUNet
from src.inpainting.wrapper import TorchInpainter


def _sample(h=256, w=256, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[h // 4: h // 2, w // 3: w // 2] = 1
    mask[10:13, :] = 1  # ince çizik
    return img, mask


def test_partialconv_equals_conv_on_full_mask():
    torch.manual_seed(0)
    pc = PartialConv2d(4, 6, 3, padding=0)
    conv = nn.Conv2d(4, 6, 3, padding=0)
    conv.load_state_dict(pc.state_dict())
    x = torch.randn(2, 4, 16, 16)
    out, new_mask = pc(x, torch.ones(2, 1, 16, 16))
    assert torch.allclose(out, conv(x), atol=1e-5)
    assert torch.all(new_mask == 1)


def test_partialconv_mask_update():
    pc = PartialConv2d(1, 1, 3, padding=1, bias=False)
    mask = torch.zeros(1, 1, 9, 9)
    mask[0, 0, 4, 4] = 1  # tek geçerli piksel
    _, new_mask = pc(torch.randn(1, 1, 9, 9), mask)
    expected = torch.zeros(1, 1, 9, 9)
    expected[0, 0, 3:6, 3:6] = 1  # 3x3 komşuluk geçerli hale gelir
    assert torch.equal(new_mask, expected)


def test_partialconv_ignores_hole_values():
    torch.manual_seed(0)
    pc = PartialConv2d(3, 8, 3, padding=1)
    mask = torch.ones(1, 1, 16, 16)
    mask[..., 4:10, 4:10] = 0
    x1 = torch.randn(1, 3, 16, 16)
    x2 = x1.clone()
    x2[..., 4:10, 4:10] = 1000.0  # delikteki değerler sonucu etkilememeli
    assert torch.allclose(pc(x1, mask)[0], pc(x2, mask)[0])


@pytest.mark.parametrize("cls", [PConvUNet, ConvUNet])
def test_unet_output_shape(cls):
    model = cls(base_channels=8)
    out = model(torch.rand(2, 3, 256, 256), torch.ones(2, 1, 256, 256))
    assert out.shape == (2, 3, 256, 256)


def test_pconv_unet_hole_content_does_not_leak():
    torch.manual_seed(0)
    model = PConvUNet(base_channels=8).eval()
    img, mask = _sample()
    valid = torch.from_numpy(1 - mask)[None, None].float()
    x1 = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
    x2 = x1.clone()
    x2[:, :, torch.from_numpy(mask).bool()] = 0.5
    with torch.no_grad():
        assert torch.allclose(model(x1, valid), model(x2, valid), atol=1e-5)


@pytest.mark.parametrize("name", ["telea", "ns"])
def test_classical_keeps_valid_pixels(name):
    img, mask = _sample()
    out = get_inpainter(name)(img, mask)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out[mask == 0], img[mask == 0])
    assert not np.array_equal(out[mask == 1], img[mask == 1])


def test_classical_empty_mask_returns_input():
    img, _ = _sample()
    assert np.array_equal(get_inpainter("telea")(img, np.zeros(img.shape[:2], np.uint8)), img)


@pytest.mark.parametrize("hw", [(256, 256), (300, 410)])
def test_torch_wrapper_composite_and_padding(hw):
    img, mask = _sample(*hw)
    inp = TorchInpainter("pconv", model=PConvUNet(base_channels=8), device="cpu")
    out = inp(img, mask)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out[mask == 0], img[mask == 0])


def test_loss_runs_and_backprops():
    torch.manual_seed(0)
    model = PConvUNet(base_channels=8)
    crit = InpaintingLoss(pretrained_vgg=False)
    gt = torch.rand(2, 3, 128, 128)
    valid = torch.ones(2, 1, 128, 128)
    valid[..., 30:70, 40:90] = 0
    loss, parts = crit(model(gt * valid, valid), gt, valid)
    loss.backward()
    assert torch.isfinite(loss)
    assert set(parts) == {"valid", "hole", "perceptual", "style", "tv", "total"}
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        get_inpainter("foo")


def test_budget_schedule():
    from src.inpainting.train import budget_schedule
    # Bütçe yok → plan aynen
    assert budget_schedule(40, 8, 0, 0, 0.0, None) == (40, 8)
    assert budget_schedule(40, 8, 5, 5, 250.0, None) == (40, 8)
    # 13 dk bütçe, epoch 50 s → 15 epoch sığar, ince ayar 8·15/40 = 3
    assert budget_schedule(40, 8, 1, 1, 50.0, 13 * 60) == (15, 3)
    # Bütçe bol → planlanandan fazla olmaz
    assert budget_schedule(40, 8, 1, 1, 10.0, 3600) == (40, 8)
    # Bütçe aşıldı → tamamlanan epoch'ta durur, ince ayar en az 1 ama epoch sayısından az
    eff, ft = budget_schedule(40, 8, 3, 3, 900.0, 600)
    assert eff == 3 and 1 <= ft <= 2
    # Resume: bu çalıştırmada 2 epoch 100 s, toplam 10 epoch bitmiş → 10 + (600-100)//50 = 20
    assert budget_schedule(40, 8, 10, 2, 100.0, 600) == (20, 4)
    # İnce ayar planlanmamışsa 0
    assert budget_schedule(40, 0, 1, 1, 50.0, 600)[1] == 0
