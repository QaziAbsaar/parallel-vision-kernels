"""Create test images (shapes + gradients + noise).

samples/test_512.png, test_2048.png, test_4096.png   single-image tests
samples/batch/img_01.jpg ... img_24.jpg              batch test: every third image is large
"""
import os

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "samples")


def make(w, h, rng):
    y, x = np.mgrid[0:h, 0:w]
    x, y = x / w, y / h
    base = np.stack([255 * x, 255 * y, 255 * (1 - x) * y], axis=-1)
    img = Image.fromarray((base + rng.normal(0, 12, base.shape)).clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(25):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        s = int(rng.integers(min(w, h) // 20, min(w, h) // 5))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        (d.ellipse if rng.random() < 0.5 else d.rectangle)([x0, y0, x0 + s, y0 + s], fill=color)
    return img


rng = np.random.default_rng(7)
os.makedirs(os.path.join(OUT, "batch"), exist_ok=True)

for n in (512, 2048, 4096):
    make(n, n, rng).save(os.path.join(OUT, f"test_{n}.png"))
    print(f"samples/test_{n}.png")

# Every third image is large. With a fixed split over 3 workers, worker 1 gets
# all the large ones, which shows why handing out work as workers finish helps.
for i in range(24):
    if i % 3 == 0:
        w, h = int(rng.integers(1800, 2200)), int(rng.integers(1400, 1700))
    else:
        w, h = int(rng.integers(360, 640)), int(rng.integers(280, 480))
    make(w, h, rng).save(os.path.join(OUT, "batch", f"img_{i + 1:02d}.jpg"), quality=90)
print("samples/batch/img_01.jpg ... img_24.jpg")
