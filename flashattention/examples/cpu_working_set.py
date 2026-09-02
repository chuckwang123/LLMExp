"""Logical byte budgets, NOT measured RAM use, cache traffic, or performance.

Assumes one dense self-attention head, Q/K/V dimension d, separate score and
weight tiles, and one active query/key tile pair. All objects use itemsize.
No large arrays are allocated. Production kernels can have mixed dtypes,
in-place buffers, packing buffers, and multiple parallel workspaces.
"""

import operator


def estimate_bytes(n=4096, d=128, br=64, bc=64, itemsize=4):
    sizes = []
    for value in (n, d, br, bc, itemsize):
        if isinstance(value, bool):
            raise ValueError("Dimensions and itemsize must be positive integers")
        try:
            value = operator.index(value)
        except TypeError as exc:
            raise ValueError("Dimensions and itemsize must be positive integers") from exc
        if value <= 0:
            raise ValueError("Dimensions and itemsize must be positive integers")
        sizes.append(value)
    n, d, br, bc, itemsize = sizes
    br, bc = min(br, n), min(bc, n)
    tile = {
        "Q tile": br * d * itemsize,
        "K tile": bc * d * itemsize,
        "V tile": bc * d * itemsize,
        "Output accumulator": br * d * itemsize,
        "Score tile": br * bc * itemsize,
        "Weight tile": br * bc * itemsize,
    }
    return {
        "full_S": n * n * itemsize,
        "full_S_and_P": 2 * n * n * itemsize,
        "full_QKVO": 4 * n * d * itemsize,
        "tile_objects": tile,
        "tile_total": sum(tile.values()),
        "tile_m_l": 2 * br * itemsize,
    }


def main():
    print("Logical byte estimates only; NOT measured cache/RAM use or speed.")
    print("N=4096, d=128, Br=Bc=64; one head, one active tile pair.")
    for name, itemsize in (("FP32", 4), ("FP64", 8)):
        sizes = estimate_bytes(itemsize=itemsize)
        print(f"\n{name} ({itemsize} bytes per element)")
        for key in ("full_S", "full_S_and_P", "full_QKVO"):
            print(f"  {key:22s}: {sizes[key] / 2**20:g} MiB")
        for key, value in sizes["tile_objects"].items():
            print(f"  {key:22s}: {value / 2**10:g} KiB")
        print(f"  {'Tile subtotal':22s}: {sizes['tile_total'] / 2**10:g} KiB")
        print(f"  {'Extra m + l':22s}: {sizes['tile_m_l']} bytes")
    print("\nGlobal S/P and a local tile are DIFFERENT accounting scopes.")
    print("No claim that the tile fits L1 or equals actual process peak memory.")


if __name__ == "__main__":
    main()
