"""Read the paired Chokepoint v1 files without loading every decision into RAM."""
import argparse
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct

ROW = struct.Struct("<50f")
SPLITS = ("train", "validation", "test")
MASK_BITS = (18, 18, 9)


def bits(word, count):
    if not word.is_integer() or not 0 <= word < 1 << count:
        raise ValueError("Invalid packed mask")
    return tuple((int(word) >> i) & 1 for i in range(count))


class Dataset:
    """Use as a context manager. Only obs and its availability masks are inputs."""

    def __init__(self, prefix):
        self.meta = json.loads(Path(str(prefix) + ".meta.json").read_text(encoding="utf-8"))
        self._check_layout()
        with open(str(prefix) + ".bin", "rb") as f:
            if f.seek(0, 2) != self.meta["rows"] * ROW.size:
                raise ValueError("Dataset size mismatch")
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if hashlib.sha256(self.data).hexdigest() != self.meta["sha256"]:
            self.data.close()
            raise ValueError("Dataset digest mismatch")

    def _check_layout(self):
        m = self.meta
        if (m["format"] != "chokepoint.dataset" or m["version"] != 1 or m["dtype"] != "float32-le"
                or m["history"] != 4 or m["hz"] != 16 or len(m["observations"]) != 36
                or len(m["actions"]) != 9 or m["columns"] != m["observations"] + m["actions"]
                + ["obsMaskLo", "obsMaskHi", "actionMask", "dt", "context"]
                or len(m["contexts"]) != len(m["trainContextWeights"])
                or any(not math.isfinite(w) or w < 0 for w in m["trainContextWeights"])):
            raise ValueError("Unsupported dataset layout")
        counts = dict.fromkeys(SPLITS, 0)
        offset = 0
        for seg in m["segments"]:
            key = seg["matchId"].encode("utf-8")
            bucket = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % 100
            split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
            if (seg["start"] != offset or not isinstance(seg["rows"], int) or seg["rows"] < 1
                    or seg["split"] != split or (seg["mirrored"] and split != "train")):
                raise ValueError("Invalid segment or match split")
            count = seg["rows"] * (2 if seg["mirrored"] else 1)
            counts[split] += count
            offset += count
        if not offset or offset != m["rows"] or counts != m["splits"]:
            raise ValueError("Dataset counts mismatch")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.data.close()

    def samples(self, split=None):
        """Stream decisions in file order. Each actor, gap and reflection starts fresh."""
        if split is not None and split not in SPLITS:
            raise ValueError("Unknown split")
        for index, seg in enumerate(self.meta["segments"]):
            if split is not None and seg["split"] != split:
                continue
            yield from self.segment_samples(index)
            if seg["mirrored"]:
                yield from self.segment_samples(index, mirrored=True)

    def segment_samples(self, index, mirrored=False):
        """Stream one manifest block, starting with an empty observation history."""
        seg = self.meta["segments"][index]
        if mirrored and not seg["mirrored"]:
            raise ValueError("Segment has no mirrored block")
        obs, mask = (0.0,) * 144, (0,) * 144
        first = seg["start"] + (seg["rows"] if mirrored else 0)
        duration = 0
        for i in range(seg["rows"]):
            row = ROW.unpack_from(self.data, (first + i) * ROW.size)
            if (not all(map(math.isfinite, row)) or any(abs(v) > 1 for v in row[:36])
                    or any(v not in (-1, 0, 1) for v in row[36:38])
                    or any(v not in (0, 1) for v in row[38:43])
                    or not 0 < row[48] <= 1/16 or not row[49].is_integer()
                    or not 0 <= row[49] < len(self.meta["contexts"])):
                raise ValueError("Invalid decision at row " + str(first + i))
            lo, hi, action_mask = (bits(word, n) for word, n in zip(row[45:48], MASK_BITS))
            obs = obs[36:] + row[:36]
            mask = mask[36:] + lo + hi
            context = int(row[49])
            weight = self.meta["trainContextWeights"][context] if seg["split"] == "train" else 1
            yield {"obs": obs, "feature_mask": mask, "history_mask": tuple(int(i >= j) for j in (3, 2, 1, 0)),
                   "act": row[36:45], "action_mask": action_mask, "weight": weight if any(action_mask) else 0,
                   "segment": index, "row": i, "mirrored": mirrored, "split": seg["split"],
                   "t": seg["t"] + i/16, "dt": row[48], "context": self.meta["contexts"][context]}
            duration += row[48]
        if not math.isclose(duration, seg["duration"], abs_tol=1e-6):
            raise ValueError("Segment duration mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check dataset layout, digest and decision values")
    parser.add_argument("prefix", help="Path without the .bin or .meta.json suffix")
    with Dataset(parser.parse_args().prefix) as dataset:
        print(json.dumps({"rows": sum(1 for _ in dataset.samples()), "splits": dataset.meta["splits"]}))
