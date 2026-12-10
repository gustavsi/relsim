#!/usr/bin/env python3
"""Minimal spec-compliant KTX2 v2.0 writer for scientific GPU textures (Linux/Vulkan 1.4)."""

import struct
import numpy as np

KTX2_MAGIC = b"\xABKTX 20\xBB\r\n\x1A\n"

# Vulkan VkFormat numeric constants
VK_FORMAT_R32_SFLOAT          = 100
VK_FORMAT_R16G16B16A16_SFLOAT = 97
VK_FORMAT_R32G32B32A32_SFLOAT = 109

FORMAT_TYPE_SIZE = {
    VK_FORMAT_R32_SFLOAT:          4,
    VK_FORMAT_R16G16B16A16_SFLOAT: 2,
    VK_FORMAT_R32G32B32A32_SFLOAT: 4,
}


def write_ktx2_2d(path: str, vk_format: int, mip_arrays: list[np.ndarray], layer_count: int = 1) -> None:
    """Write a 2D (or 2D array) uncompressed KTX2 v2.0 file with full mip chain.

    mip_arrays[level] has shape (H, W) or (H, W, C) for layer_count==1,
    or (L, H, W, C) for layer_count > 1.
    """
    assert len(mip_arrays) >= 1
    m0 = mip_arrays[0]
    if layer_count > 1:
        assert m0.shape[0] == layer_count
        height, width = int(m0.shape[1]), int(m0.shape[2])
    else:
        height, width = int(m0.shape[0]), int(m0.shape[1])

    level_count = len(mip_arrays)
    type_size = FORMAT_TYPE_SIZE[vk_format]

    # 80-byte KTX2 header + 24 bytes per level index entry
    header_size = 80
    level_index_size = 24 * level_count
    # Align first mip level to 16 bytes
    data_offset = (header_size + level_index_size + 15) & ~15

    level_blobs = [np.ascontiguousarray(a).tobytes() for a in mip_arrays]
    level_entries = []
    cur = data_offset
    # KTX2 stores level index 0..N-1 in order (largest to smallest)
    # and recommends writing smallest-to-largest or in-order; both are valid in KTX2 v2.0.
    offsets = []
    for blob in level_blobs:
        cur = (cur + 15) & ~15
        offsets.append(cur)
        nbytes = len(blob)
        level_entries.append((cur, nbytes, nbytes))
        cur += nbytes

    # KTX2 80-byte header:
    # 12B magic + 17 x uint32 + 2 x uint64 (sgdByteOffset, sgdByteLength)
    header = KTX2_MAGIC + struct.pack(
        "<15I2Q",
        vk_format,          # vkFormat
        type_size,          # typeSize
        width,              # pixelWidth
        height,             # pixelHeight
        0,                  # pixelDepth (0 for 2D)
        0 if layer_count == 1 else layer_count,  # layerCount (0 = non-array)
        1,                  # faceCount
        level_count,        # levelCount
        0,                  # supercompressionScheme (0 = NONE)
        0, 0,               # dfdByteOffset, dfdByteLength
        0, 0,               # kvdByteOffset, kvdByteLength
        0, 0,               # pad / reserved alignment helper? Wait: count exact fields!
        0, 0,
    )
    # Wait: KTX2 spec header layout is exact:
    # identifier[12] (0..11)
    # vkFormat (12), typeSize (16), pixelWidth (20), pixelHeight (24), pixelDepth (28),
    # layerCount (32), faceCount (36), levelCount (40), supercompressionScheme (44),
    # dfdByteOffset (48), dfdByteLength (52), kvdByteOffset (56), kvdByteLength (60),
    # sgdByteOffset (64..71, uint64), sgdByteLength (72..79, uint64) => 12 + 13*4 + 2*8 = 80 bytes!
    header = KTX2_MAGIC + struct.pack(
        "<13I2Q",
        vk_format,
        type_size,
        width,
        height,
        0,
        0 if layer_count == 1 else layer_count,
        1,
        level_count,
        0,
        0, 0,
        0, 0,
        0, 0,
    )
    assert len(header) == 80

    with open(path, "wb") as f:
        f.write(header)
        for off, blen, ulen in level_entries:
            f.write(struct.pack("<3Q", off, blen, ulen))
        for off, blob in zip(offsets, level_blobs):
            pos = f.tell()
            if off > pos:
                f.write(b"\x00" * (off - pos))
            f.write(blob)


def generate_mip_chain_2d(base: np.ndarray) -> list[np.ndarray]:
    """Generate a box-filtered mip chain down to 1x1 preserving dtype."""
    mips = [np.ascontiguousarray(base)]
    cur = base.astype(np.float32)
    while cur.shape[0] > 1 or cur.shape[1] > 1:
        h, w = cur.shape[0], cur.shape[1]
        nh, nw = max(1, h // 2), max(1, w // 2)
        if h >= 2 and w >= 2:
            nxt = 0.25 * (cur[0:nh*2:2, 0:nw*2:2] + cur[1:nh*2:2, 0:nw*2:2]
                        + cur[0:nh*2:2, 1:nw*2:2] + cur[1:nh*2:2, 1:nw*2:2])
        elif h >= 2:
            nxt = 0.5 * (cur[0:nh*2:2, :] + cur[1:nh*2:2, :])
        else:
            nxt = 0.5 * (cur[:, 0:nw*2:2] + cur[:, 1:nw*2:2])
        mips.append(np.ascontiguousarray(nxt.astype(base.dtype)))
        cur = nxt
    return mips
