DECODE = """
inline uint scale_byte(const device uint* descriptors, const device uint* payload, uint i) {
    const uint h = descriptors[i>>6u];
    const uint low = h & 255u;
    const uint addr = (h>>8u)<<2u;
    const uint k = i & 63u;
    if (low == 255u) {
        return (payload[addr + (k>>2u)] >> ((k & 3u)*8u)) & 255u;
    }
    return low + ((payload[addr + (k>>4u)] >> ((k & 15u)*2u)) & 3u);
}
"""

def validate(words, length):
    """Validate packed descriptors and exponents with bounded scratch, no unpacked bank."""
    import numpy as np
    if length <= 0 or length % 64 or words.ndim != 1 or words.dtype != np.dtype('<u4'):
        raise ValueError("Bad P64 shape")
    count = length // 64
    if not count < words.size <= 17 * count:
        raise ValueError("Invalid scale length")
    payload = words[count:].view(np.uint8)
    cursor = 0
    for i in range(0, count, 32768):
        h = words[i:min(i + 32768, count)]
        base = h & 255
        starts = h >> 8
        raw = base == 255
        ends = starts + np.where(raw, np.uint32(4), np.uint32(1))
        cursor_end = int(ends[-1])
        if starts[0] != cursor or not np.array_equal(ends[:-1], starts[1:]) or cursor_end * 16 > payload.size:
            raise ValueError("Scale descriptor has invalid payload boundaries")
        cursor = cursor_end
        if raw.any():
            offsets = starts[raw, None] * 16 + np.arange(64, dtype=np.uint32)
            if np.any(payload[offsets] == 255):
                raise ValueError("Invalid raw exponent")
        # Only bases 252..254 can overflow. Compare before any narrowing.
        suspect = (base >= 252) & ~raw
        if suspect.any():
            offsets = starts[suspect, None] * 16 + np.arange(16, dtype=np.uint32)
            packed = payload[offsets]
            for shift in (0, 2, 4, 6):
                if np.any(base[suspect, None] + ((packed >> shift) & 3) > 254):
                    raise ValueError("Invalid packed exponent")
    if cursor * 16 != payload.size:
        raise ValueError("Invalid scale payload length")
