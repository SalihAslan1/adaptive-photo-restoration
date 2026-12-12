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


def test_dilate_mask_grows_and_keeps_original():
    from src.segmentation.predict import dilate_mask
    m = np.zeros((32, 32), np.uint8)
    m[16, 16] = 1
    d = dilate_mask(m, 3)
    assert d[16, 16] == 1 and d.sum() > 20 and d[16, 19] == 1 and d[16, 21] == 0
    assert np.array_equal(dilate_mask(m, 0), m)


def test_predict_split_writes_masks(tmp_path):
    import csv
    import json
    from src.segmentation.evaluate import predict_split
    from src.utils.io import read_mask, write_image, write_mask
    rng = np.random.default_rng(0)
    split_dir = tmp_path / "test"
    rows = []
    for i, sev in enumerate(["low", "high"]):
        sid = f"08{i:02d}_v00"
        img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        cm = np.zeros((64, 64), np.uint8); cm[10:20, 10:30] = 2
        write_image(split_dir / sid / "clean.png", img)
        write_image(split_dir / sid / "damaged.png", img)
        write_mask(split_dir / sid / "mask.png", cm)
        (split_dir / sid / "meta.json").write_text(json.dumps({"severity": sev}))
        rows.append({"sample_id": sid, "source_id": f"08{i:02d}", "variant": 0, "severity": sev,
                     "types": "tear", "area_ratio": 0.05, "aged": 0})
    with open(split_dir / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    model = UNet(n_classes=5, base=8).eval()
    df, metrics = predict_split(model, tmp_path, "test", seed=7, batch_size=2, num_workers=0)
    assert len(df) == 2 and set(metrics) == {"all", "low", "medium", "high"}
    for sid in df.sample_id:
        pm = read_mask(split_dir / sid / "pred_mask_seed7.png")
        pc = read_mask(split_dir / sid / "pred_class_seed7.png")
        assert pm.shape == (64, 64) and set(np.unique(pm)) <= {0, 1}
        assert np.array_equal(pm, (pc > 0).astype(np.uint8))
