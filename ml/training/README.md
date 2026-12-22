# Training Chokepoint bots

The offline PyTorch trainer learns movement, aiming and button presses from recorded decisions. Once you have [decision datasets](../dataset/README.md), you can train, evaluate and export without a game checkout, a running server or network access.

## Train and evaluate

Run these commands from the repository root with Python 3.9 or later. Use a separate environment for the dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r ml/training/requirements.txt
```

Supply dataset prefixes without the `.bin` or `.meta.json` extension. The following example assumes a converted dataset named `data/frimas` with matches in all three splits. You can add more prefixes, including community map datasets, to both commands. Choose a fresh output directory for each run.

```sh
python3 -B -m ml.training train data/frimas --out runs/frimas --epochs 12
python3 -B -m ml.training evaluate data/frimas --checkpoint runs/frimas/best.pt \
  --split test --out runs/frimas/test.json
```

- The default source `bots` includes both `native` and `model` actions. Use `--source native`, `--source model` or `--source human` to restrict training. Evaluation defaults to the checkpoint’s source.
- Device selection uses Apple MPS when available and CPU otherwise. Use `--device cpu` for a CPU run or `--device mps` to require Metal.
- The trainer keeps the first overlapping clip for each actor and round. It mirrors training rows unless you pass `--no-mirror`. It never mirrors validation or test rows.
- The trainer separates matches by ID. For automated simulations, it also guards against reusing the same map, variant, mode and seed across splits, including through fine-tuning. Community map versions are distinguished by package hash.
- `best.pt` is selected by validation loss. `last.pt` always stores the latest completed epoch. If the data has no usable validation examples, the trainer saves the last epoch as both files and disables early stopping. Evaluation fails if the requested split has no eligible examples. Collect additional matches with new seeds in that case.

## Read the results

`config.json` records the device, model and optimizer settings. `data.json` lists input fingerprints, match IDs, row counts by map and source, and discarded overlaps. `report.json` shows epoch history, validation results and a baseline that predicts the label frequencies learned from the training split. Reserve the test split for the final comparison.

Each decision uses four consecutive frames at 16 Hz. The 288 inputs are 144 observed values followed by 144 availability flags. The trainer resets history at clip boundaries, masks invalid actions and balances rare contexts and labels during training. Evaluation reports unweighted loss over valid labels, per-action accuracy, button precision and recall, and aim error in degrees. A lower imitation loss alone cannot establish how often the policy wins matches.

## Fine-tune a checkpoint

Use `--fine-tune runs/frimas/best.pt` with a new training directory and a dataset containing human decisions. For scripted demonstrations after a bomb plant, convert eligible defusal recordings with `--post-plant`, then train with `--post-plant runs/frimas/best.pt`. These two options are mutually exclusive. Both retain the parent checkpoint fingerprint and split history.

## Reuse a saved priority selection

The optional `--priority-dir` flag restores per-row weights from an archived selection. For example, if you have the private V3-B archive and all the dataset prefixes listed in its `fit.txt`, run the following from the repository root.

```sh
selection=ml/data/v3-b
set --
while IFS= read -r prefix
do
  set -- "$@" "$prefix"
done < "$selection/fit.txt"
python3 -B -m ml.training train "$@" --source model --priority-dir "$selection" \
  --batch-size 2048 --seed 713 --epochs 12 --out runs/weighted
```

The first prefix must be `selected` in that directory. Additional prefixes can contain only held-out rows. The trainer verifies both dataset and `priority.u8` checksums against `selection.json`, then checks counts, clip order and eligibility. It requires every selected training clip exactly once, with mirroring enabled. Byte values 4, 5 and 8 multiply the corresponding original and reflected rows by 1, 1.25 and 2. The trainer records the totals in `data.json` under `train.selectionWeights`. Validation and test scores never use these multipliers.

## Export for the browser

```sh
python3 -B -m ml.training.export --checkpoint runs/frimas/best.pt \
  --out runs/frimas/policy --fixture runs/frimas/parity.json
```

The exporter writes `policy.bin` with little-endian FP32 weights, then `policy.json` with the architecture, layer offsets and checksums. The optional fixture contains nine synthetic inputs with reference logits and decoded actions. The export omits map names, match IDs, recordings and local paths. Keep the checkpoint and run metadata for evaluation or fine-tuning. Exporting to this folder leaves the game’s installed policy unchanged.
