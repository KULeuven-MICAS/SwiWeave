#!/usr/bin/env python3
"""Stripe the CVA6 binary over the sixteen 64-bit SRAM banks in hemaia_moe."""

import argparse
from pathlib import Path

BANKS = 16
WORD_BYTES = 8
ROW_BYTES = BANKS * WORD_BYTES
L3_BYTES = 32 * 1024 * 1024


def bin2preload(input_file, output_dir):
    data = Path(input_file).read_bytes()
    if not data:
        raise ValueError(f"{input_file} is empty")
    if len(data) > L3_BYTES - 4:
        raise ValueError("Host image overlaps the exit status word")
    data += bytes(-len(data) % ROW_BYTES)

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for bank in range(BANKS):
        with (directory / f"bank_{bank}.hex").open("w", encoding="ascii") as output:
            for offset in range(bank * WORD_BYTES, len(data), ROW_BYTES):
                word = int.from_bytes(data[offset:offset + WORD_BYTES], "little")
                output.write(f"{word:016X}\n")
            # The host writes its exit status in the last 32 bits of L3.
            if bank == BANKS - 1 and len(data) < L3_BYTES:
                output.write(f"@{L3_BYTES // ROW_BYTES - 1:X}\n0000000000000000\n")
    print(f"Staged {len(data) // ROW_BYTES} words per bank in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    bin2preload(args.binary, args.directory)
