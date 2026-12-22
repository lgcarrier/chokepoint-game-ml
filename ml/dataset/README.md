# Chokepoint decision datasets

## Record and convert

In Chokepoint, open **Options → Recordings**. Enable **Record my rounds for bot training**, **Record bot decisions**, or both. Play Bomb Defusal, Hostage Rescue or VIP Escort. Finish the round or leave through the pause menu, then use **View recordings → Export**. The browser saves each archive locally.

Save the exports under `data/raw/` in this repository. Use a new output prefix for each conversion. The same command accepts recordings from official maps, installed community maps and automated matches.

```sh
npm run dataset:convert -- --out data/session data/raw/*.json.gz
python3 -B ml/dataset/dataset.py data/session
```

Conversion uses Node.js. The Python checker uses only the standard library. Both run offline without the game or the original recording machine. The converter accepts JSON and gzip files up to 480 MiB each, measured both before and after decompression.

- `data/session.bin` contains little-endian float32 decisions. Each row has 36 observations, 9 actions, 2 observation masks, 1 action mask, elapsed time and a context index.
- `data/session.meta.json` describes the schema and each segment. It retains the map ID, mode, seed, match, round, player, team and control source. When present, it also records the variant, map name, package version and hash, model hashes, and self-play settings. Keep the original recordings for playback.
- Private packages can generate private recordings and metadata. Keep these under ignored directories, including the training and evaluation outputs.

Use `--allow-partial` to include frames committed before an interrupted save. By default, the converter accepts only finalized archives. A round finalized on exit may have ended before a winner was known. The converter rejects repeated copies of the same player in a match and round.

## Model inputs and splits

The converter samples the last available observation at each 16 Hz decision and collects actions over the following interval. The trainer stacks four observations and their availability masks into 288 inputs. Gaps, deaths and controller changes restart the history. Metadata such as player IDs, map names, model hashes and future outcomes remains outside the model inputs.

A match ID determines the split for every player and round. The first four bytes of its SHA-256 digest, interpreted as an unsigned big-endian integer modulo 100, select training (0–79), validation (80–89) or test (90–99). Small collections may have empty splits. Use separate matches for validation and testing. The optional `--mirror` flag materializes reflected copies of training segments only. The trainer can create those reflections on demand.

To inspect a dataset from Python, pass its prefix without a file extension.

```python
from ml.dataset.dataset import Dataset

with Dataset("data/session") as dataset:
    print(dataset.meta["splits"])
    for row in dataset.samples("train"):
        print(row["t"], row["context"], row["action_mask"])
        break
```

## Optional filtering

Start with the unfiltered dataset for a pilot. The filter ranks active 3–5 second windows of bot play, balancing movement, combat and objective events across controllers, maps, variants, package hashes and weapon groups. It passes human segments and held-out matches through unchanged.

```sh
npm run ml:filter -- data/session --out data/selected --seconds 4 --keep 0.25 --keep-short-model
python3 -B ml/dataset/dataset.py data/selected
```

The assigned policy can yield to scripts during a fight. The converter records the actual control source for each segment (`native`, `model` or `human`). Many model interventions last less than three seconds. The default filter discards them even with `--keep 1`. Use `--keep-short-model` to retain short model windows with at least one trainable action outside the ranked quota. Check `preservedShortModel` in the resulting `.report.json`.

For a specialist dataset, `--post-plant` on the conversion command restricts labels to grounded, visible contacts after a bomb plant. This requires uninterrupted fixed-step bot recordings at 32, 60 or 64 Hz. It skips rounds without a plant and retains masked history before the first eligible decision.

## Check the game contract

The bundled snapshots cover the observation encoder, weapon categories and magazine capacities, and human recording validation. To check them against a trusted game source checkout, run the following command from the ML repository root.

```sh
node ml/dataset/sync.cjs --check ../chokepoint-game
```

When intentionally updating the contract, rerun without `--check`, review the changed snapshots and run `npm test`. Check the training and export schemas before using a new observation layout.
