# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Time RF-DETR Small predictors with the same weights, batch size one and synthetic 16:9 input.

Run with RF-DETR 1.13.2, e.g. python benchmarks/benchmark_rf_resize.py --edge 3008 --device cuda
No checkpoint or network needed. Measures predict() including postprocessing, excluding file I/O and canvas creation.
"""
import argparse
import time
from importlib.metadata import version

import numpy as np
from PIL import Image
import rfdetr
import torch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", type=int, default=512)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    edge = args.edge
    if edge < 64 or edge % 32 or min(args.runs, args.warmup) < 1:
        parser.error("Use a multiple of 32 >= 64 and positive run and warmup counts.")
    torch.manual_seed(42)
    cuda = args.device == "cuda"
    print("RF-DETR", version("rfdetr"), "torch", torch.__version__,
          torch.cuda.get_device_name() if cuda else f"CPU ({torch.get_num_threads()} threads)")
    source = rfdetr.RFDETRSmall(pretrain_weights=None, resolution=edge, device=args.device, num_classes=2)
    height = edge * 9 // 16
    pixels = Image.fromarray(np.random.default_rng(42).integers(0, 256, (height, edge, 3), dtype=np.uint8))

    def canvas(h):
        image = Image.new("RGB", (edge, h), (124, 116, 104))
        image.paste(pixels, (0, (h - height) // 2))
        return image

    square = canvas(edge)
    rectangle = canvas((height + 31) // 32 * 32)
    cases = [
        ("square source fp32", source, square),
        ("square fixed fp32", source.inference(compile=False, dtype=torch.float32), square),
        ("rectangular source fp32", source, rectangle),
    ]
    if cuda:
        cases.append(("square fixed fp16", source.inference(compile=False, dtype=torch.float16), square))
        cases.append(("rectangular autocast fp16", source, rectangle))
    times = {key: [] for key, _, _ in cases}
    for i in range(-args.warmup, args.runs):
        # Rotate order to spread thermal drift across all cases.
        shift = i % len(cases)
        for key, predictor, image in cases[shift:] + cases[:shift]:
            if cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=key == "rectangular autocast fp16"):
                predictor.predict(image, shape=image.size[::-1], threshold=.25, include_source_image=False)
            if cuda:
                torch.cuda.synchronize()
            if i >= 0:
                times[key].append((time.perf_counter() - start) * 1000)
    for key, _, image in cases:
        median, p95 = np.percentile(times[key], [50, 95])
        print(f"{key:25} {image.width}x{image.height}  median {median:.2f} ms  p95 {p95:.2f} ms")
    def latency(index):
        return np.median(times[cases[index][0]])
    print(f"Fixed-shape speedup at equal precision: {latency(0) / latency(1):.3f}x")
    print(f"Rectangular speedup vs fixed framework default: {latency(3 if cuda else 1) / latency(4 if cuda else 2):.3f}x")


if __name__ == "__main__":
    main()
