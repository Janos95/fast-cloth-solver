#!/usr/bin/env python3
"""Builds a finer T-shirt mesh from a NeDO manipulation asset by 1-to-4 midpoint subdivision.

Usage: subdivide_shirt.py <in.nedo> <out.nedo>
    manipulation_2k.nedo (2000 verts, 3897 tris) -> 7899 verts, 15588 tris ("8k")

Asset format (little-endian, optionally gzip-compressed):
    u32 magic 'NDMN', u32 version (1), u32 vertexCount, u32 triCount,
    f32 positions[vertexCount * 3], u16 indices[triCount * 3]
Midpoint subdivision keeps the original shape and triangle quality; each new vertex is the midpoint
of an original edge (shared between the two triangles on that edge).
"""
import gzip
import struct
import sys
from array import array

MAGIC = 0x4E4D444E  # bytes "NDMN"


def read_asset(path):
    data = open(path, "rb").read()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    magic, version, nv, nf = struct.unpack_from("<4I", data, 0)
    if magic != MAGIC or version != 1:
        raise ValueError(f"{path}: not a v1 manipulation asset")
    pos = array("f")
    pos.frombytes(data[16:16 + nv * 12])
    idx = array("H")
    idx.frombytes(data[16 + nv * 12:16 + nv * 12 + nf * 6])
    if sys.byteorder != "little":
        pos.byteswap()
        idx.byteswap()
    return list(pos), list(idx)


def subdivide(pos, idx):
    pos = list(pos)
    midpoint = {}

    def mid(a, b):
        key = (a, b) if a < b else (b, a)
        m = midpoint.get(key)
        if m is None:
            m = len(pos) // 3
            midpoint[key] = m
            pos.extend((pos[3 * a + k] + pos[3 * b + k]) * 0.5 for k in range(3))
        return m

    out = []
    for t in range(0, len(idx), 3):
        a, b, c = idx[t], idx[t + 1], idx[t + 2]
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        # Same winding as the parent triangle
        out += [a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]
    return pos, out


def write_asset(path, pos, idx):
    nv, nf = len(pos) // 3, len(idx) // 3
    if nv > 0xFFFF:
        raise ValueError(f"{nv} vertices exceed the asset's 16-bit indices")
    p, i = array("f", pos), array("H", idx)
    if sys.byteorder != "little":
        p.byteswap()
        i.byteswap()
    blob = struct.pack("<4I", MAGIC, 1, nv, nf) + p.tobytes() + i.tobytes()
    with open(path, "wb") as f:
        f.write(gzip.compress(blob, mtime=0))
    return nv, nf


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    nv, nf = write_asset(sys.argv[2], *subdivide(*read_asset(sys.argv[1])))
    print(f"Wrote {sys.argv[2]}: {nv} verts, {nf} tris")
