"""Plot helpers for layer-head heatmaps."""

from pathlib import Path

import numpy as np


def plot_layer_head_heatmap(matrix, output_path: str, title: str, colorbar_label: str, vmin=None, vmax=None):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(matrix, dtype=float)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        _plot_with_pillow(values, output, title, colorbar_label, vmin, vmax)
        return

    figure, axis = plt.subplots(figsize=(12, 6))
    image = axis.imshow(values, aspect="auto", origin="lower", interpolation="nearest", vmin=vmin, vmax=vmax)
    axis.set_xlabel("Layer")
    axis.set_ylabel("Head")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label=colorbar_label)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _plot_with_pillow(values, output, title, colorbar_label, vmin, vmax):
    from PIL import Image, ImageDraw

    if values.ndim != 2 or values.size == 0:
        raise ValueError("heatmap matrix must be a non-empty 2D array")
    lower = float(np.nanmin(values) if vmin is None else vmin)
    upper = float(np.nanmax(values) if vmax is None else vmax)
    if upper <= lower:
        upper = lower + 1e-6
    normalized = np.clip((values - lower) / (upper - lower), 0.0, 1.0)

    cell = 18
    left = 54
    top = 42
    bottom = 34
    width = left + values.shape[1] * cell + 12
    height = top + values.shape[0] * cell + bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for head in range(values.shape[0]):
        for layer in range(values.shape[1]):
            value = float(normalized[head, layer])
            color = (int(255 * value), int(80 * (1.0 - abs(2 * value - 1))), int(255 * (1.0 - value)))
            x0 = left + layer * cell
            y0 = top + (values.shape[0] - head - 1) * cell
            draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), fill=color)
    draw.text((6, 8), title, fill="black")
    draw.text((left, height - 22), "Layer", fill="black")
    draw.text((4, top), "Head", fill="black")
    draw.text((left + 80, height - 22), f"{colorbar_label}: {lower:.3g} .. {upper:.3g}", fill="black")
    image.save(output)


def matrix_from_layer_rows(layer_rows, field: str):
    layers = sorted(int(layer) for layer in layer_rows)
    if not layers:
        return []
    heads = max(len(layer_rows[layer]) for layer in layers)
    matrix = np.zeros((heads, max(layers) + 1), dtype=float)
    for layer in layers:
        for row in layer_rows[layer]:
            matrix[int(row["head"]), int(layer)] = float(row[field])
    return matrix
