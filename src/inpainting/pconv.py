"""Partial Convolution U-Net [Liu ve ark., ECCV 2018], hız için inceltilmiş sürüm.

Maske kuralı:
    Dışarıdan gelen maske her zaman "1 = hasarlı" olur (src/README.md).
    Bu dosyanın İÇİNDE maske tersine çevrilir: 1 = geçerli piksel, 0 = delik.
    Ağın forward(img, valid) fonksiyonu doğrudan "valid" maskesini alır.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialConv2d(nn.Conv2d):
    """Kısmi evrişim katmanı.

    x' = W^T (X ⊙ M) * sum(1)/sum(M) + b,   sum(M) > 0 ise
         0                               ,   aksi halde
    m' = 1[sum(M) > 0]

    Maske tek kanallı (B,1,H,W) ya da girdiyle aynı kanal sayısında (B,C,H,W) olabilir.
    Çıktı maskesi her zaman tek kanallıdır (B,1,H',W'); tüm çıktı kanallarında aynıdır.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        k = self.kernel_size
        self.register_buffer("_ones", torch.ones(1, self.in_channels, k[0], k[1]), persistent=False)
        self._window = float(self.in_channels * k[0] * k[1])

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if mask.shape[1] == 1 and x.shape[1] != 1:
            mask = mask.expand(-1, x.shape[1], -1, -1)
        # Maske toplamı AMP altında da float32 hesaplanır (bf16, 256'dan büyük tam sayıları kesin tutamaz)
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            msum = F.conv2d(mask.float(), self._ones.float(), None, self.stride, self.padding, self.dilation)
            new_mask = (msum > 0).float()
            ratio = self._window / msum.clamp(min=1.0) * new_mask
        mask = mask.to(x.dtype)
        raw = F.conv2d(x * mask, self.weight, None, self.stride, self.padding, self.dilation, self.groups)
        out = raw * ratio.to(raw.dtype)
        new_mask = new_mask.to(raw.dtype)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1) * new_mask
        return out, new_mask


class _MaskedConv2d(nn.Conv2d):
    """Normal evrişim; maskeyi yok sayar (ablasyon için aynı arayüz)."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = super().forward(x)
        return out, torch.ones_like(out[:, :1])


class _Block(nn.Module):
    def __init__(self, cin, cout, k, stride, bn, act, partial):
        super().__init__()
        conv_cls = PartialConv2d if partial else _MaskedConv2d
        self.conv = conv_cls(cin, cout, k, stride=stride, padding=k // 2, bias=not bn)
        self.bn = nn.BatchNorm2d(cout) if bn else nn.Identity()
        self.act = {"relu": nn.ReLU(inplace=True), "leaky": nn.LeakyReLU(0.2, inplace=True),
                    None: nn.Identity()}[act]

    def forward(self, x, mask):
        x, mask = self.conv(x, mask)
        return self.act(self.bn(x)), mask


class InpaintUNet(nn.Module):
    """7 seviyeli U-Net. partial=True → PConv U-Net, partial=False → normal Conv U-Net.

    Encoder kanalları (base=32): 32→64→128→256→256→256→256, stride 2,
    çekirdekler 7, 5, 5, 3, 3, 3, 3. Decoder: nearest upsample + skip concat + 3x3 evrişim, LeakyReLU(0.2).
    Girdi boyutu 128'in katı olmalı (2^7). Çıkarım sırasında sarmalayıcı dolgu yapar.
    """

    N_LEVELS = 7

    def __init__(self, base_channels: int = 32, partial: bool = True, in_channels: int = 3):
        super().__init__()
        b = base_channels
        enc_ch = [b, 2 * b, 4 * b, 8 * b, 8 * b, 8 * b, 8 * b]
        kernels = [7, 5, 5, 3, 3, 3, 3]
        self.partial = partial
        self.in_channels = in_channels

        self.enc = nn.ModuleList()
        cin = in_channels
        for i, (c, k) in enumerate(zip(enc_ch, kernels)):
            self.enc.append(_Block(cin, c, k, 2, bn=(i > 0), act="relu", partial=partial))
            cin = c

        # decoder: seviye i için girdi = upsample(üstteki çıktı) ⊕ encoder skip(i-1)
        skip_ch = [in_channels] + enc_ch[:-1]          # level 0 = girdi görüntüsü
        dec_out = skip_ch[:]                           # her seviyede skip ile aynı kanal sayısına iner
        dec_out[0] = 3                                 # son katman RGB
        self.dec = nn.ModuleList()
        prev = enc_ch[-1]
        for i in reversed(range(self.N_LEVELS)):
            last = i == 0
            self.dec.append(_Block(prev + skip_ch[i], dec_out[i], 3, 1,
                                   bn=not last, act=None if last else "leaky", partial=partial))
            prev = dec_out[i]

    def forward(self, img: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """img: B x C x H x W (0–1), valid: B x 1 x H x W (1 = geçerli). Döner: B x 3 x H x W (ham çıktı)."""
        feats, masks = [img], [valid]
        h, m = img, valid
        for blk in self.enc:
            h, m = blk(h, m)
            feats.append(h)
            masks.append(m)
        h, m = feats.pop(), masks.pop()
        for blk in self.dec:
            skip, skip_m = feats.pop(), masks.pop()
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            m = F.interpolate(m, scale_factor=2, mode="nearest")
            hm = torch.cat([m.expand(-1, h.shape[1], -1, -1),
                            skip_m.expand(-1, skip.shape[1], -1, -1)], 1)
            h, m = blk(torch.cat([h, skip], 1), hm)
        return h

    def freeze_encoder_bn(self) -> None:
        """Liu ve ark.'nın ince ayar adımı: encoder BN istatistiklerini ve parametrelerini dondurur."""
        for blk in self.enc:
            if isinstance(blk.bn, nn.BatchNorm2d):
                blk.bn.eval()
                for p in blk.bn.parameters():
                    p.requires_grad_(False)


class PConvUNet(InpaintUNet):
    def __init__(self, base_channels: int = 32):
        super().__init__(base_channels=base_channels, partial=True, in_channels=3)

    def forward(self, img, valid):
        return super().forward(img, valid)


def hole_to_valid(hole_mask: torch.Tensor) -> torch.Tensor:
    """Dış sözleşme (1 = hasarlı) → PConv içi (1 = geçerli). Dönüşüm yalnızca bu pakette yapılır."""
    return 1.0 - hole_mask
