"""Apply the RealESRGAN_x4plus RRDBNet to each view and retain game alpha."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from orbit import frame_path

WEIGHTS_SHA256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"


class DenseBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(1, 5):
            setattr(self, f"conv{i}", nn.Conv2d(64 + 32 * (i - 1), 32, 3, 1, 1))
        self.conv5 = nn.Conv2d(192, 64, 3, 1, 1)

    def forward(self, x):
        features = [x]
        for i in range(1, 5):
            layer = getattr(self, f"conv{i}")
            features.append(F.leaky_relu(layer(torch.cat(features, 1)), 0.2))
        return x + 0.2 * self.conv5(torch.cat(features, 1))


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = DenseBlock(), DenseBlock(), DenseBlock()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class ESRGAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)
        self.body = nn.Sequential(*(RRDB() for _ in range(23)))
        self.conv_body = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, x):
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        for layer in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(layer(F.interpolate(x, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), 0.2))


def load_upscaler(weights: Path):
    with weights.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Expected the original RealESRGAN_x4plus.pth checkpoint.")
    model = ESRGAN()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["params_ema"])
    return model.eval().to("cuda")


@torch.inference_mode()
def upscale_views(weights: Path, source: Path, output: Path, count: int, *, model=None):
    if model is None:
        model = load_upscaler(weights)
    output.mkdir()
    for i in range(count):
        with Image.open(frame_path(source, i)) as image:
            rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None]
            tensor = rgb.to("cuda", torch.float32) / 255
            result = model(tensor).clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0)
            upscaled = Image.fromarray(result.cpu().numpy())
            upscaled.putalpha(image.getchannel("A").resize(upscaled.size, Image.Resampling.BILINEAR))
            upscaled.save(frame_path(output, i))
