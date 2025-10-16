#!/usr/bin/env python3
"""Generate a small 24-bit BMP image for testing the Gaussian blur pipeline."""

from __future__ import annotations

import argparse
import pathlib
import struct


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        type=pathlib.Path,
        help="Path to the BMP file to create",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=16,
        help="Image width in pixels (default: 16)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=16,
        help="Image height in pixels (default: 16)",
    )
    return parser


def write_bmp(path: pathlib.Path, width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive integers")

    row_stride = ((width * 3 + 3) // 4) * 4
    padding = row_stride - width * 3
    pixel_array_size = row_stride * height
    header_size = 14 + 40
    file_size = header_size + pixel_array_size

    with path.open("wb") as fh:
        fh.write(b"BM")
        fh.write(struct.pack("<IHHI", file_size, 0, 0, header_size))
        fh.write(
            struct.pack(
                "<IiiHHIIiiII",
                40,  # DIB header size
                width,
                height,
                1,  # planes
                24,  # bits per pixel
                0,  # compression (BI_RGB)
                pixel_array_size,
                2835,  # horizontal resolution (72 DPI)
                2835,  # vertical resolution (72 DPI)
                0,  # colors in palette
                0,  # important colors
            )
        )

        for y in range(height):
            row_bytes = bytearray()
            for x in range(width):
                red = (x * 17) % 256
                green = (y * 23) % 256
                blue = ((x + y) * 11) % 256
                row_bytes.extend((blue, green, red))
            row_bytes.extend(b"\x00" * padding)
            fh.write(row_bytes)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    write_bmp(args.output, args.width, args.height)


if __name__ == "__main__":
    main()
