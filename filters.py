"""Image filters used by both the serial and the MPI version.

All maths is done with integers, so every version gives exactly the same
output. Images are numpy uint8 arrays: (h, w, 3) for colour, (h, w) for gray.
"""
import numpy as np

GAUSS_5x5 = np.array([[1, 4, 7, 4, 1],
                      [4, 16, 26, 16, 4],
                      [7, 26, 41, 26, 7],
                      [4, 16, 26, 16, 4],
                      [1, 4, 7, 4, 1]], dtype=np.int32)      # sum = 273

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.int32)
SOBEL_Y = SOBEL_X.T

STRIP = 8   # rows per strip inside a convolution (see _convolve)

# How many rows above/below a block each filter needs (its "halo")
HALO = {"gray": 0, "blur": 2, "sobel": 1}

# Filter name -> list of steps
PIPELINES = {
    "gray": ["gray"],
    "blur": ["blur"],
    "sobel": ["gray", "sobel"],
    "pipeline": ["gray", "blur", "sobel"],
}


def gray(img):
    if img.ndim == 2:
        return img
    r = img[..., 0].astype(np.int32)
    g = img[..., 1].astype(np.int32)
    b = img[..., 2].astype(np.int32)
    return ((77 * r + 150 * g + 29 * b) >> 8).astype(np.uint8)   # 0.299R + 0.587G + 0.114B


def _convolve(ext, kernel, out_rows):
    """ext already has k extra rows on top and bottom. Columns are padded here.

    Returns out_rows rows. Border pixels are handled by copying the edge pixel
    (clamp), the same as np.pad(mode="edge") on the whole image.
    """
    k = kernel.shape[0] // 2
    pad = [(0, 0), (k, k)] + [(0, 0)] * (ext.ndim - 2)
    w = ext.shape[1]
    acc = np.empty((out_rows, w) + ext.shape[2:], dtype=np.int32)
    # Work in strips of 8 rows so the data stays in the CPU cache. Without this,
    # every process streams whole arrays through RAM and 4 processes end up
    # fighting over memory bandwidth instead of running in parallel.
    for s in range(0, out_rows, STRIP):
        n = min(STRIP, out_rows - s)
        p = np.pad(ext[s:s + n + 2 * k].astype(np.int32), pad, mode="edge")
        a = acc[s:s + n]
        a[:] = 0
        for i in range(kernel.shape[0]):
            for j in range(kernel.shape[1]):
                if kernel[i, j]:
                    a += kernel[i, j] * p[i:i + n, j:j + w]
    return acc


def blur(ext, out_rows):
    acc = _convolve(ext, GAUSS_5x5, out_rows)
    return ((acc + 136) // 273).astype(np.uint8)          # +136 = round to nearest


def sobel(ext, out_rows):
    gx = _convolve(ext, SOBEL_X, out_rows)
    gy = _convolve(ext, SOBEL_Y, out_rows)
    return np.minimum(np.abs(gx) + np.abs(gy), 255).astype(np.uint8)


def apply_step(step, ext, out_rows):
    if step == "gray":
        return gray(ext)
    if step == "blur":
        return blur(ext, out_rows)
    if step == "sobel":
        return sobel(ext, out_rows)
    raise ValueError(f"unknown step {step}")


def serial(img, name):
    """Reference version: whole image on one process."""
    for step in PIPELINES[name]:
        k = HALO[step]
        ext = np.pad(img, [(k, k)] + [(0, 0)] * (img.ndim - 1), mode="edge") if k else img
        img = apply_step(step, ext, img.shape[0])
    return img
