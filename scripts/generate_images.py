"""Generates synthetic grayscale PGM test images.

Usage: python3 scripts/generate_images.py [count] [size] [output_dir]
"""
import os
import sys

import cv2
import numpy as np


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "data/input"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(1)
    for i in range(count):
        img = np.zeros((size, size), np.uint8)
        for _ in range(30):
            center = tuple(int(x) for x in rng.integers(0, size, 2))
            radius = int(rng.integers(20, 150))
            shade = int(rng.integers(80, 255))
            cv2.circle(img, center, radius, shade, -1)
        cv2.imwrite(os.path.join(out_dir, "img_%03d.pgm" % i), img)
    print("Created %d images of %dx%d in %s" % (count, size, size, out_dir))


if __name__ == "__main__":
    main()
