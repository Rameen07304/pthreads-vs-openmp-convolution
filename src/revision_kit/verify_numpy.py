"""verify_numpy.py - independent check of the C++ filter (reviewer comment R9).

Re-implements the 5x5 Gaussian filter (weights sum 273, clamped borders, integer division)
in NumPy, filters K randomly chosen images, and compares the CRC32 of each result with the
CRC32 that the C++ sequential program wrote with --crc.

usage: python3 kit/verify_numpy.py data/images.bin results/kit/crc/seq_crc.csv [K] [seed]
"""
import struct, sys, zlib
import numpy as np

KER = np.array([[1, 4, 7, 4, 1], [4, 16, 26, 16, 4], [7, 26, 41, 26, 7],
                [4, 16, 26, 16, 4], [1, 4, 7, 4, 1]], dtype=np.int64)

def filt(img):
    p = np.pad(img.astype(np.int64), 2, mode="edge")        # clamp: reuse the nearest edge pixel
    h, w = img.shape
    acc = np.zeros((h, w), dtype=np.int64)
    for ky in range(5):
        for kx in range(5):
            acc += KER[ky, kx] * p[ky:ky + h, kx:kx + w]
    return (acc // 273).astype(np.uint8)                     # same integer division as the C++ code

def main():
    data, crc_file = sys.argv[1], sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2026
    with open(data, "rb") as f:
        magic = f.read(4); n, w, h = struct.unpack("<3i", f.read(12))
        assert magic == b"IMG1", "not an images.bin file"
    ref = {}
    for line in open(crc_file).read().split("\n")[1:]:
        if line: i, c = line.split(","); ref[int(i)] = int(c)
    idx = sorted(np.random.default_rng(seed).choice(len(ref), size=min(k, len(ref)), replace=False).tolist())
    mm = np.memmap(data, dtype=np.uint8, mode="r", offset=16, shape=(n, h, w))
    bad = 0
    for i in idx:
        c = zlib.crc32(filt(np.asarray(mm[i])).tobytes())
        ok = c == ref[i]; bad += not ok
        print(f"image {i:6d}  numpy crc {c:10d}  C++ crc {ref[i]:10d}  {'OK' if ok else 'MISMATCH'}")
    print(f"\n{len(idx) - bad}/{len(idx)} images identical to the C++ sequential output")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
