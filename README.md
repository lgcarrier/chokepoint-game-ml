# Chokepoint Game ML

Train Chokepoint’s 5v5 bots from recorded matches, evaluate them on unseen matches and export a policy for the browser. The model learns movement, aim and button presses by imitating recorded actions at 16 Hz. Chokepoint’s tactical scripts still handle navigation, target selection and objectives.

**Frimas is the pilot map.** The same commands accept other official team maps and community `.cpmap` files. The offline pipeline needs only this repository and your recordings or converted datasets. Automated play and browser verification also need a built copy of the official game.

## Set up

Use Node.js 22 or later, Python 3.9 or later and a compatible PyTorch build. The browser runner uses headless Google Chrome by default. Set `CHROME_CHANNEL=chromium` to use Playwright’s Chromium after installing it with `npx playwright install chromium`.

```sh
npm ci
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r ml/training/requirements.txt
npm test
```

For browser runs, build the official game with `npm --prefix ../chokepoint-game run build` if needed. The runner starts its own loopback server and a temporary browser profile. To use another build, set `CHOKEPOINT_GAME` to the game repository or its `dist/` directory, or pass `--game PATH`.

## Run Frimas from start to finish

```sh
npm run ml:pilot -- --map Frimas --variant defusal --out ml/runs/frimas
```

The pilot records ten bots playing three independently seeded rounds. It uses one match for training, one for validation and one for testing. It trains for three epochs on CPU, selects the checkpoint with the lowest validation loss and evaluates it on the test match. Finally it loads the exported weights in a fresh browser, plays another round and compares nine browser predictions with PyTorch reference vectors.

Each run requires a **new output directory**. A pilot verifies that the pipeline works. Assess playing strength across more matches, seeds, sides and maps before replacing a released model.

| File under the run directory | Contents |
|---|---|
| `plan.json`, `collection.json` | Resolved map, seeds, splits, game build, model identity and round outcomes |
| `rounds/` | Gzip recordings and per-match reports |
| `all.bin`, `all.meta.json` | Unfiltered decisions for the [dataset reader](ml/dataset/README.md) |
| `train/best.pt`, `train/last.pt` | Selected and last PyTorch checkpoints |
| `train/report.json`, `test.json` | Training history, validation metrics and held-out scores against a constant baseline |
| `export/policy.bin`, `export/policy.json` | FP32 weights and the browser manifest |
| `export/vectors.json`, `pilot.json` | Reference inputs and outputs, browser comparison, and commands applied in play |

The runner tests the candidate in an isolated browser session. It pins the candidate’s checksum in that session and uses the game’s normal integrity and schema checks. It leaves the official model, builds, installed maps and personal browser settings untouched.

## Choose a map

```sh
npm run ml:maps
npm run ml:maps -- --package ../chokepoint-game/examples/kiln-gardens.cpmap
npm run ml:pilot -- --package ../chokepoint-game/examples/kiln-gardens.cpmap \
  --variant hostage --out ml/runs/courtyard
```

Use an official map ID or its English or French name. Frimas has the internal ID `frontenac`. For community maps pass a local `.cpmap` path. The game validates and installs the package through its normal importer. Imported maps keep their own variant IDs, versions and file hashes. A package with multiple team variants defaults to the first one unless you supply `--variant`.

Only Bomb Defusal, Hostage Rescue and VIP Escort participate in this pipeline. The runner excludes solo and practice variants even when they reuse a team map. Private packages can stay in their own collection. You only need the path to the individual file.

## Train on more than one map

Collect each map separately. These examples use the currently installed game policy and the underlying tactical scripts. For scripted demonstrations use `--policy scripted`. To collect with an exported candidate, supply `--model ml/runs/frimas/export/policy`.

```sh
npm run ml:selfplay -- --map Frimas --matches 10 --rounds 2 --out ml/runs/alpine
npm run ml:selfplay -- --package ../chokepoint-game/examples/kiln-gardens.cpmap \
  --variant hostage --matches 10 --rounds 2 --out ml/runs/gardens
```

Pass both dataset prefixes to the [offline trainer](ml/training/README.md). Once collected, you can move just the paired dataset files to another machine. These commands run without Chrome, game files or a network connection.

```sh
npm run ml:train -- ml/runs/alpine/all ml/runs/gardens/all \
  --epochs 12 --device auto --out ml/runs/combined/train
npm run ml:evaluate -- ml/runs/alpine/all ml/runs/gardens/all \
  --checkpoint ml/runs/combined/train/best.pt --split test --out ml/runs/combined/test.json
npm run ml:export -- --checkpoint ml/runs/combined/train/best.pt \
  --out ml/runs/combined/export/policy --fixture ml/runs/combined/export/vectors.json
```

The [self-play guide](ml/selfplay/README.md) covers seed selection, recording controls and browser checks. To include your own play, follow the [recording and conversion guide](ml/dataset/README.md) and the [fine-tuning instructions](ml/training/README.md#fine-tune-a-checkpoint).

## Project credits

This project trains bots for [Chokepoint](https://github.com/lgcarrier/chokepoint-game). Its [dataset tools](ml/dataset/sync.cjs) use the game’s weapon data, observation encoder and recording validator. Chokepoint began as an adaptation of [Saltline](https://claude.ai/artifact/BGY1SztrAYcJQHSsnHHGmp), a browser FPS demo by Felix Rieseberg created with Claude Fable 5.2. See the [game’s third-party notices](https://github.com/lgcarrier/chokepoint-game/blob/main/THIRD_PARTY_NOTICES.md#saltline) for details about the original demo and other components.

## Private files and license

Keep recordings and datasets in `ml/data/` and experiments in `ml/runs/`. Both directories are ignored by Git, as are map packages and checkpoints. Keep backups of any inputs needed for reproducibility. Reports can identify private maps. Check the source material’s permissions before sharing any results.

Copyright © 2026 Louis-Guillaume Carrier-Bédard. All rights reserved. See [LICENSE](LICENSE).
