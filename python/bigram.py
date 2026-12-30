"""BigramLM, dense transition counts with add-one smoothing."""
import math
from struct import Struct
from zlib import crc32

_WORD = Struct("<I")
_MAX = (1 << 32) - 1
MAX_MODEL = 12 + 4 * 512 * 512


def _check(value, maximum):
    if type(value) is not int:
        raise TypeError("expected an integer")
    if value < 0 or value > maximum:
        raise ValueError("integer out of range")


class Model:
    def __init__(self, vocab: int):
        _check(vocab, 512)
        if vocab < 2:
            raise ValueError("vocabulary too small")
        self._vocab = vocab
        self._rows = [[0] * vocab for _ in range(vocab)]
        self._totals = [0] * vocab

    @property
    def vocab(self):
        return self._vocab

    def observe(self, src: int, dst: int) -> None:
        _check(src, self._vocab - 1)
        _check(dst, self._vocab - 1)
        total = self._totals[src] + 1
        if total > _MAX - self._vocab:
            raise OverflowError("row full")
        self._rows[src][dst] += 1
        self._totals[src] = total

    def loss(self, src: int, dst: int) -> float:
        _check(src, self._vocab - 1)
        _check(dst, self._vocab - 1)
        return math.log((self._totals[src] + self._vocab) / (self._rows[src][dst] + 1))

    def greedy(self, src: int) -> int:
        _check(src, self._vocab - 1)
        row = self._rows[src]
        return row.index(max(row))

    def sample(self, src: int, state: int) -> tuple[int, int]:
        """Return the next ID and updated 32-bit generator state."""
        _check(src, self._vocab - 1)
        _check(state, _MAX)
        state = (1664525 * state + 1013904223) & _MAX
        target = (state * (self._totals[src] + self._vocab)) >> 32
        for token, count in enumerate(self._rows[src]):
            if target <= count:
                return token, state
            target -= count + 1
        raise RuntimeError("inconsistent counts")

    def dump(self) -> bytes:
        raw = bytearray(b"BGM1")
        raw.extend(_WORD.pack(self._vocab))
        for row in self._rows:
            for count in row:
                raw.extend(_WORD.pack(count))
        raw.extend(_WORD.pack(crc32(raw)))
        return bytes(raw)

    @classmethod
    def load(cls, raw: bytes) -> "Model":
        if not isinstance(raw, bytes):
            raise TypeError("expected bytes")
        if len(raw) < 12 or raw[:4] != b"BGM1":
            raise ValueError("invalid header")
        size, = _WORD.unpack_from(raw, 4)
        if not (2 <= size <= 512 and len(raw) == 12 + 4 * size * size):
            raise ValueError("invalid vocabulary or length")
        checksum, = _WORD.unpack_from(raw, len(raw) - 4)
        if crc32(memoryview(raw)[:-4]) != checksum:
            raise ValueError("invalid checksum")
        model = cls(size)
        for i in range(size):
            start = 8 + 4 * i * size
            row = [item[0] for item in _WORD.iter_unpack(raw[start:start + 4 * size])]
            total = sum(row)
            if total > _MAX - size:
                raise ValueError("row overflow")
            model._rows[i] = row
            model._totals[i] = total
        return model
