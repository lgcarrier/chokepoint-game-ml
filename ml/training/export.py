"""Export a Chokepoint checkpoint to the browser's little-endian FP32 format."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import torch

from .model import SPEC, decode
from .trainer import load_checkpoint

FORMAT = "chokepoint.browser-policy.v1"


def _pack(model):
    # Each dense layer uses a contiguous [output, input] matrix followed by
    # its bias vector. Offsets in the manifest count floats, not bytes.
    payload = bytearray()
    layers = []
    for layer in model:
        if isinstance(layer, torch.nn.ReLU):
            continue
        if not isinstance(layer, torch.nn.Linear):
            raise ValueError("Unsupported policy layer")
        start = len(payload) // 4
        payload.extend(layer.weight.detach().numpy().astype("<f4", copy=False).tobytes())
        bias = len(payload) // 4
        payload.extend(layer.bias.detach().numpy().astype("<f4", copy=False).tobytes())
        layers.append(dict(input=layer.in_features, output=layer.out_features,
                           weights=start, bias=bias))
    return payload, layers


def _inputs():
    """Nine synthetic seats covering partial history, travel and visible contacts."""
    values = torch.zeros(9, 4, 36)
    mask = torch.zeros_like(values)
    for seat in range(9):
        side = -1 if seat % 2 else 1
        for t in range(max(0, 3-seat), 4):
            x, m = values[seat, t], mask[seat, t]
            m[:28] = 1
            x[0] = .5 if seat < 4 else .125
            x[1] = side * t / 8
            x[3] = 1
            x[4] = int(seat == 8)
            x[5] = 1 - seat / 16
            x[6] = .75
            x[10] = 1
            x[11 + seat % 3] = 1
            x[15:17] = torch.tensor([1, .25])
            x[18:27] = 1
            x[18 if side < 0 else 26] = .125
            if seat >= 3 and t > 0:
                m[28:34] = 1
                x[27] = 1
                x[28] = side * (4-t) * (seat-3) / 128
                x[29] = -side / 128
                x[30] = seat / 32
                x[31] = -side / 4
                x[32] = .125
            if seat == 7:
                m[34:] = 1
                x[34] = .75
    return torch.cat((values.flatten(1), mask.flatten(1)), dim=1)


@torch.no_grad()
def reference(model, digest):
    inputs = _inputs()
    logits = model(inputs)
    actions = decode(logits)
    return dict(sha256=digest, rows=[
        dict(input=x.tolist(), logits=y.tolist(), actions=a.tolist())
        for x, y, a in zip(inputs, logits, actions)
    ])


def _json(data):
    return (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode()


def export(checkpoint, out, fixture=None, force=False):
    """Write weights and optional parity vectors before publishing the manifest."""
    binary = Path(str(out) + ".bin")
    manifest = Path(str(out) + ".json")
    targets = [binary, manifest]
    if fixture is not None:
        targets.append(Path(fixture))
    if len({p.resolve() for p in targets + [Path(checkpoint)]}) != len(targets) + 1:
        raise ValueError("Checkpoint, weights, manifest and fixture must be distinct files")
    for path in targets:
        if path.is_dir():
            raise IsADirectoryError(str(path))
        if not force and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"{path} exists. Use a fresh prefix or pass --force to replace it.")

    source = Path(checkpoint).read_bytes()
    model, saved = load_checkpoint(io.BytesIO(source))
    if type(saved.get("epoch")) is not int or saved["epoch"] < 1:
        raise ValueError("Expected a positive checkpoint epoch")
    if any(v.dtype != torch.float32 for v in saved["state"].values()):
        raise ValueError("Expected FP32 checkpoint weights")
    model.eval()
    payload, layers = _pack(model)
    digest = hashlib.sha256(payload).hexdigest()
    meta = dict(format=FORMAT, spec=SPEC, sha256=digest, bytes=len(payload),
                epoch=saved["epoch"], source=saved["source"],
                checkpointSha256=hashlib.sha256(source).hexdigest(), layers=layers)
    files = [(binary, payload)]
    if fixture is not None:
        files.append((Path(fixture), _json(reference(model, digest))))
    files.append((manifest, _json(meta)))

    for path, content in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        if force:
            # Never truncate an active asset in place. A stale manifest and a
            # new binary fail the browser checksum during a rolling replacement.
            with TemporaryDirectory(dir=path.parent) as folder:
                tmp = Path(folder) / path.name
                tmp.write_bytes(content)
                tmp.replace(path)
        else:
            with path.open("xb") as f:
                f.write(content)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output prefix without .bin or .json")
    parser.add_argument("--fixture", type=Path, help="Optional synthetic PyTorch reference vectors for tests")
    parser.add_argument("--force", action="store_true", help="Replace existing exports")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        meta = export(args.checkpoint, args.out, args.fixture, args.force)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: meta[k] for k in ("format", "bytes", "epoch", "sha256")}))


if __name__ == "__main__":
    main()
