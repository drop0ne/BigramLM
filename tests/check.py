"""Golden BGM1 format, interoperable restoration and analytical loss checks."""
from pathlib import Path
import math
from random import Random
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from bigram import Model

PROGRAMS = {"C": [ROOT / "build" / "lm-c"], "C++": [ROOT / "build" / "lm-cpp"],
            "Python": [sys.executable, ROOT / "python" / "lm_cli.py"]}
RUNS = 0


def wire(v, counts):
    data = b"BGM1" + struct.pack("<I", v) + struct.pack(f"<{len(counts)}I", *counts)
    return data + struct.pack("<I", zlib.crc32(data))


def draw(rows, token, steps, seed):
    ids = []
    for _ in range(steps):
        seed = (seed * 1664525 + 1013904223) % (2**32)
        row = rows[token]
        weight = sum(row) + len(row)
        target = (weight * seed) // (2**32)
        token = next(i for i in range(len(row)) if sum(row[:i + 1]) + i + 1 > target)
        ids.append(str(token))
    return (" ".join(ids) + "\n").encode()


class Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model checkpoint.bgm"

    def cli(self, name, *args, data=b"", expected=0):
        global RUNS
        RUNS += 1
        p = subprocess.run(PROGRAMS[name] + list(map(str, args)), input=data,
                           capture_output=True, timeout=25)
        self.assertEqual(p.returncode, expected, (name, args, p.stderr[:180]))
        if expected:
            self.assertTrue(p.stderr)
            self.assertFalse(p.stdout)
        else:
            self.assertFalse(p.stderr)
        return p.stdout

    def test_canonical_and_cross_language(self):
        docs = b"0 1\t2\n\n0 1 3\r\n2\n"
        extra = b"0 3 1\n2\v2\f1"
        rows = [[0, 2, 0, 0], [0, 0, 1, 1], [0] * 4, [0] * 4]
        expected = wire(4, sum(rows, []))
        # Three transitions. LF contributes no edge.
        target = -(math.log(3/6) + math.log(2/6) + math.log(1/4)) / 3
        for trainer in PROGRAMS:
            original = self.cli(trainer, "train", 4, data=docs)
            self.assertEqual(original, expected)
            self.path.write_bytes(original)
            full = self.cli(trainer, "train", 4, data=docs + extra)
            for reader in PROGRAMS:
                self.assertEqual(self.cli(reader, "resume", self.path, data=extra), full)
                self.assertEqual(self.cli(reader, "greedy", self.path, 1), b"2\n")
                answer = self.cli(reader, "evaluate", self.path, data=b"0 1 2\n2 0")
                self.assertAlmostEqual(float(answer), target, places=14)
                self.assertEqual(self.cli(reader, "generate", self.path, 0, 128, 42),
                                 draw(rows, 0, 128, 42))

    def test_seeded_and_blocks(self):
        rng = Random(7346)
        documents = [[rng.randrange(19) for _ in range(8)] for _ in range(6123)]
        corpus = b"".join((" ".join(map(str, d)) + "\n").encode() for d in documents)
        self.assertGreater(len(corpus), 65536)
        rows = [[0] * 19 for _ in range(19)]
        for doc in documents:
            for a, b in zip(doc, doc[1:]):
                rows[a][b] += 1
        raw = wire(19, sum(rows, []))
        self.path.write_bytes(raw)
        for name in PROGRAMS:
            self.assertEqual(self.cli(name, "train", 19, data=corpus), raw)
            self.assertEqual(self.cli(name, "generate", self.path, 18, 97, 4294967295),
                             draw(rows, 18, 97, 4294967295))
            self.assertEqual(self.cli(name, "generate", self.path, 18, 0, 0), b"\n")

    def test_limits_and_failures(self):
        for name in PROGRAMS:
            empty = self.cli(name, "train", 512)
            self.assertEqual(len(empty), 1048588)
            self.path.write_bytes(empty)
            self.assertAlmostEqual(float(self.cli(name, "evaluate", self.path,
                                                  data=b"511 511")), math.log(512))
            self.assertEqual(self.cli(name, "greedy", self.path, 511), b"0\n")
            for bad in [b"", b"0\n1", b"0 512", b"01 1", b"0 1\n\x00", b"-1", b"0.1"]:
                self.cli(name, "evaluate", self.path, expected=2, data=bad)
            for args in [("train", 1), ("train", 513), ("train", "02"), ("no", 1),
                         ("greedy", self.path, 512), ("generate", self.path, 0, 65537, 0),
                         ("generate", self.path, 0, 10, 4294967296)]:
                self.cli(name, *args, expected=2)
            self.cli(name, "train", 4, data=b"0 1 2\xff", expected=2)
            self.cli(name, "resume", self.path, data=b"1 0\n513", expected=2)
            self.cli(name, "resume", str(self.path) + ".missing", expected=1)
            full = wire(2, [2**32 - 3, 0, 0, 0])
            self.path.write_bytes(full)
            self.cli(name, "resume", self.path, data=b"0 0", expected=2)
            self.assertEqual(self.cli(name, "resume", self.path), full)
            for invalid in [full[:-1], full + b"!", b"BGX1" + full[4:], b"",
                            wire(2, [2**32 - 3, 1, 0, 0]), wire(513, []),
                            full[:8] + b"\x00" + full[9:], empty + b"x"]:
                self.path.write_bytes(invalid)
                self.cli(name, "resume", self.path, expected=2)

    def test_import(self):
        m = Model(4)
        m.observe(0, 2)
        self.assertEqual(Model.load(m.dump()).greedy(0), 2)
        self.assertAlmostEqual(m.loss(0, 2), math.log(2.5))
        with self.assertRaises(ValueError):
            m.observe(0, -1)
        with self.assertRaises(TypeError):
            m.sample(1, True)
        limited = Model.load(wire(2, [2**32 - 3, 0, 0, 0]))
        before = limited.dump()
        with self.assertRaises(OverflowError):
            limited.observe(0, 1)
        self.assertEqual(before, limited.dump())


def bench():
    data = b"0 1 2 3 4 5 6 7 8 9\n" * 50000
    for label, command in PROGRAMS.items():
        times = []
        for _ in range(3):
            start = time.perf_counter()
            raw = subprocess.check_output(command + ["train", "32"], input=data, timeout=45)
            times.append(time.perf_counter() - start)
            Model.load(raw)
        elapsed = statistics.median(times)
        print(f"{label} {elapsed:.4f}s {450000/elapsed:.0f} transitions/s")


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        bench()
    else:
        runner = unittest.main(verbosity=2, exit=False)
        print(f"CLI checks {RUNS}")
        sys.exit(not runner.result.wasSuccessful())
