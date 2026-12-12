import numpy as np
import torch

from src.segmentation.losses import CEDiceLoss, soft_dice
from src.segmentation.metrics import ConfusionMatrix, dice, iou
from src.segmentation.predict import predict_mask
from src.segmentation.unet import UNet


def test_unet_output_shape():
    model = UNet(n_classes=5, base=8).eval()
    with torch.no_grad():
        out = model(torch.rand(2, 3, 64, 96))
    assert out.shape == (2, 5, 64, 96)


def test_predict_mask_shapes_and_padding():
    model = UNet(n_classes=5, base=8).eval()
    img = np.random.default_rng(0).integers(0, 256, (50, 70, 3), dtype=np.uint8)  # 16'nın katı değil
    binary, cls = predict_mask(model, img)
    assert binary.shape == (50, 70) and cls.shape == (50, 70)
    assert binary.dtype == np.uint8 and set(np.unique(binary)) <= {0, 1}
    assert np.array_equal(binary, (cls > 0).astype(np.uint8))


def test_dice_iou_edge_cases():
    empty = np.zeros((8, 8), np.uint8)
    full = np.ones((8, 8), np.uint8)
    assert dice(empty, empty) == 1.0 and iou(empty, empty) == 1.0   # boş-boş tanımlı
    assert dice(full, full) == 1.0 and iou(full, full) == 1.0       # mükemmel tahmin
    assert dice(full, empty) == 0.0 and iou(full, empty) == 0.0
    half = full.copy(); half[:4] = 0
    assert abs(dice(half, full) - 2 * 32 / (32 + 64)) < 1e-9


def test_confusion_matrix_perfect_and_binary():
    y = torch.tensor([[0, 1, 2, 3, 4, 0]])
    cm = ConfusionMatrix(5)
    cm.update(y, y)
    m = cm.compute()
    assert m["dice_macro"] == 1.0 and m["dice_binary"] == 1.0
    # Tür karışsa da hasar bulunduysa binary Dice 1
    cm = ConfusionMatrix(5)
    cm.update(torch.tensor([[0, 2, 1, 4, 3, 0]]), y)
    m = cm.compute()
    assert m["dice_binary"] == 1.0 and m["dice_macro"] == 0.0


def test_loss_perfect_logits_low_and_wrong_high():
    y = torch.randint(0, 5, (2, 16, 16))
    good = torch.nn.functional.one_hot(y, 5).permute(0, 3, 1, 2).float() * 20
    bad = torch.nn.functional.one_hot((y + 1) % 5, 5).permute(0, 3, 1, 2).float() * 20
    loss = CEDiceLoss([1.0, 8.0, 5.2, 5.2, 4.8])
    assert loss(good, y)["loss"] < 0.01
    assert loss(bad, y)["loss"] > 5
    assert abs(soft_dice(good, y).item() - 1) < 1e-3
