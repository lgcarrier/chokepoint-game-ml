"""Local supervised training, checkpoint selection and held-out evaluation."""
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from .data import load_data
from .metrics import evaluate, training_counts
from .model import SPEC, Policy, class_weights, encode, loss

FORMAT = "chokepoint.policy.v1"
SOURCES = {"bots": ("native", "model"), "native": ("native",), "model": ("model",), "human": ("human",)}


def select_device(request):
    available = torch.backends.mps.is_available()
    if request == "mps" and not available:
        raise ValueError("MPS is unavailable to this Python process. Use --device cpu or run with Metal access.")
    if request == "auto":
        request = "mps" if available else "cpu"
    return torch.device(request)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


def save_checkpoint(path, model, **metadata):
    # Store portable FP32 tensors and plain metadata. No device-specific optimizer
    # state or pickled model objects are required for inference or fine-tuning.
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save(dict(format=FORMAT, spec=SPEC, state=state, **metadata), tmp)
    tmp.replace(path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(checkpoint, dict) or checkpoint.get("format") != FORMAT
            or checkpoint.get("spec") != SPEC or checkpoint.get("source") not in SOURCES):
        raise ValueError("Incompatible policy checkpoint or feature/label schema")
    model = Policy()
    model.load_state_dict(checkpoint["state"], strict=True)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Checkpoint contains non-finite parameters")
    return model, checkpoint


def _independent(data, matches, scenarios):
    if set(data.summary["matches"]).intersection(matches):
        raise ValueError("A held-out match overlaps training or model selection")
    if set(data.summary["scenarios"]).intersection(scenarios):
        raise ValueError("A held-out scenario overlaps training or model selection")


def _epoch(model, optimizer, data, eligible, labels, classes, batch_size, device, rng):
    model.train()
    rng.shuffle(eligible)
    total = torch.zeros((), device=device)
    for start in range(0, len(eligible), batch_size):
        indices = eligible[start:start + batch_size]
        x = torch.from_numpy(data.inputs(indices)).to(device)
        target = labels[torch.from_numpy(indices)].to(device)
        mask = torch.from_numpy(data.valid[indices]).to(device)
        weights = torch.from_numpy(data.weights[indices]).to(device)
        optimizer.zero_grad(set_to_none=True)
        value = loss(model(x), target, mask, weights, classes)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=False)
        optimizer.step()
        total += value.detach() * len(indices)
    # Synchronize once per epoch instead of forcing the GPU to finish each batch.
    mean = total.item() / len(eligible)
    if not math.isfinite(mean) or not all(torch.isfinite(p.detach().cpu()).all() for p in model.parameters()):
        raise ValueError("Training diverged. Last completed checkpoints were preserved.")
    return mean


def train(args, device):
    started = perf_counter()
    folder = Path(args.out)
    if folder.exists():
        raise ValueError("Output already exists. Choose a fresh --out directory.")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    parent = None
    trained, train_scenarios = set(), set()
    validated, validation_scenarios = set(), set()
    post_plant = getattr(args, "post_plant", None) is not None
    checkpoint = args.post_plant if post_plant else args.fine_tune
    if checkpoint is not None:
        source = "native" if post_plant else "human"
        if args.source not in (None, source):
            option = "--post-plant" if post_plant else "--fine-tune"
            raise ValueError(f"{option} accepts {source} demonstrations only")
        if post_plant:
            for prefix in args.prefixes:
                meta = json.loads(Path(str(prefix) + ".meta.json").read_text(encoding="utf-8"))
                if meta.get("postPlant") is not True:
                    raise ValueError(f"--post-plant requires a post-plant dataset for every prefix: {prefix}")
        model, previous = load_checkpoint(checkpoint)
        trained.update(previous["trainMatches"])
        train_scenarios.update(previous.get("trainScenarios", ()))
        validated.update(previous.get("validationMatches", ()))
        validation_scenarios.update(previous.get("validationScenarios", ()))
        parent = {"checkpoint": str(checkpoint), "sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()}
        default_lr = 3e-4 if post_plant else 1e-4
    else:
        model = Policy()
        source = args.source or "bots"
        default_lr = 1e-3
    lr = args.lr if args.lr is not None else default_lr
    print(f"Loading {source} decisions for {device} training", file=sys.stderr)
    data = load_data(args.prefixes, "train", SOURCES[source], mirror=args.mirror,
                     priority_dir=getattr(args, "priority_dir", None))
    eligible = np.flatnonzero(data.weights)
    if not len(eligible):
        raise ValueError(f"No eligible {source} training decisions. Check the selected sources and match splits.")
    _independent(data, validated, validation_scenarios)
    trained.update(data.summary["matches"])
    train_scenarios.update(data.summary["scenarios"])
    val = load_data(args.prefixes, "validation", SOURCES[source], mirror=False)
    _independent(val, trained, train_scenarios)
    validated.update(val.summary["matches"])
    validation_scenarios.update(val.summary["scenarios"])
    validate = bool(val.summary["eligible"])
    if not validate:
        print("No usable validation split. Saving the last epoch without early stopping.", file=sys.stderr)

    labels = encode(torch.from_numpy(data.actions))
    valid = torch.from_numpy(data.valid)
    counts = training_counts(labels, valid)
    classes = class_weights(labels, valid).to(device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, foreach=False)
    params = sum(p.numel() for p in model.parameters())
    config = dict(source=source, device=str(device), torch=str(torch.__version__), numpy=np.__version__,
                  epochs=args.epochs, lr=lr, batchSize=args.batch_size, seed=args.seed,
                  patience=args.patience, mirror=args.mirror, parent=parent,
                  parameters=params, parameterBytes=params*4, spec=SPEC)
    if post_plant:
        config["postPlant"] = True
    folder.mkdir(parents=True)
    write_json(folder/"config.json", config)
    write_json(folder/"data.json", {"train": data.summary, "validation": val.summary, "classCounts": counts})
    baseline = evaluate(val, args.batch_size, device, counts=counts) if validate else None
    best_epoch = 0
    best = None
    history = []
    for epoch in range(1, args.epochs+1):
        before = perf_counter()
        train_loss = _epoch(model, optimizer, data, eligible, labels, classes, args.batch_size, device, rng)
        metrics = evaluate(val, args.batch_size, device, model=model) if validate else None
        score = metrics["loss"] if validate else None
        row = dict(epoch=epoch, trainWeightedLoss=train_loss, validationLoss=score, seconds=perf_counter()-before)
        history.append(row)
        print(json.dumps(row, allow_nan=False), file=sys.stderr)
        metadata = dict(epoch=epoch, source=source, trainMatches=sorted(trained), classCounts=counts,
                        trainScenarios=sorted(train_scenarios), validationMatches=sorted(validated),
                        validationScenarios=sorted(validation_scenarios), validationLoss=score, parent=parent)
        if post_plant:
            metadata["postPlant"] = True
        save_checkpoint(folder/"last.pt", model, **metadata)
        if not validate or best is None or score < best["loss"]:
            best_epoch, best = epoch, metrics
            save_checkpoint(folder/"best.pt", model, **metadata)
        if validate and args.patience and epoch-best_epoch >= args.patience:
            break
    summary = dict(device=str(device), source=source, trainRows=len(data), eligible=len(eligible),
                   validationRows=len(val), validationMatches=len(val.summary["matches"]),
                   selection="validation_loss" if validate else "last_epoch", bestEpoch=best_epoch,
                   epochs=len(history), bestValidationLoss=best["loss"] if best else None,
                   checkpoint=str(folder/"best.pt"), seconds=perf_counter()-started)
    write_json(folder/"report.json", dict(summary, history=history, validation=best, baseline=baseline))
    return summary


def score(args, device):
    model, checkpoint = load_checkpoint(args.checkpoint)
    source = args.source or checkpoint["source"]
    data = load_data(args.prefixes, args.split, SOURCES[source], mirror=False)
    _independent(data, checkpoint["trainMatches"], checkpoint.get("trainScenarios", ()))
    if args.split == "test":
        _independent(data, checkpoint.get("validationMatches", ()), checkpoint.get("validationScenarios", ()))
    if not data.summary["eligible"]:
        raise ValueError(f"No eligible {source} decisions in the {args.split} split")
    metrics = evaluate(data, args.batch_size, device, model=model.to(device))
    baseline = evaluate(data, args.batch_size, device, counts=checkpoint["classCounts"])
    result = dict(checkpoint=args.checkpoint, epoch=checkpoint["epoch"], source=source, device=str(device),
                  data=data.summary, metrics=metrics, baseline=baseline)
    if args.out:
        write_json(args.out, result)
    return result
