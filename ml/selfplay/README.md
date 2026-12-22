# Self-play with the official engine

The collector runs a local static build in headless Chrome. It uses Chokepoint’s spectator clock to advance ten bots at 60 simulation ticks per second. The game records observations, actions and events. The [converter](../dataset/README.md) builds 16 Hz decisions from those recordings. Training uses behavioral cloning.

## Run a collection

Run commands from the repository root. These examples assume the official game is built in `../chokepoint-game/dist/`. Use a fresh output directory each time.

```sh
npm run ml:selfplay -- --map Frimas --variant vip --matches 3 --out ml/runs/escort
npm run ml:selfplay -- --package ../chokepoint-game/examples/kiln-gardens.cpmap \
  --variant defusal --matches 3 --policy scripted --out ml/runs/community
```

The runner resolves official names and IDs from the build’s registry. It imports a local package through `ChokepointMods.install` in an isolated profile. The game checks structure, size and content before starting a round. A package stays outside the official build and the ML working tree.

| Option | Meaning |
|---|---|
| `--game PATH` | Game directory or static build. Overrides `CHOKEPOINT_GAME`. |
| `--map NAME`, `--package FILE` | Choose one source. With neither supplied, use Frimas. |
| `--variant ID` | Choose a team variant listed by `npm run ml:maps`. Add `-- --package FILE` to list variants in an installed package. |
| `--matches N` | Number of independently seeded games. Defaults to 3. |
| `--rounds N` | Play the first 1 to 15 rounds per seed. Defaults to 1. |
| `--seed N` | First seed to consider. Defaults to 18. |
| `--policy ml`, `--policy scripted` | Choose the controller for all ten seats. ML is the default. A failed model load or fallback stops the run. |
| `--model PREFIX` | Load a local export from `PREFIX.json` and `PREFIX.bin` in place of the bundled policy for this browser session. |
| `--bots tactical`, `--bots classic` | Select the underlying bot scripts. Defaults to tactical. |
| `--capture-only` | Keep archives and match reports. Skip conversion. |

A match ends for collection after the requested number of rounds. Check `rounds/` for recordings and winners. If a run stops after some matches, you can still convert completed archives with `npm run dataset:convert -- --out data/recovered ml/runs/escort/rounds/*.json.gz`.

## Match splits

The runner assigns a stable match ID using the map hash or official ID, variant, objective and seed. All players and rounds from that match share one split. Changing the bot policy alone preserves the assignment. The game supplies a new file hash when a package changes. Keep closely related map revisions together when designing generalization tests.

With at least three matches, the scheduler advances from the requested seed until it has enough whole matches in each split. It reserves 10% rounded down, with at least one match each, for validation and testing. It uses the rest for training. With one or two matches it uses the exact consecutive seeds, so some splits may be empty. Check `plan.json` for the actual seeds and assignments. Reuse a seed to repeat a scenario. Choose seeds beyond the last planned one to collect new data.

The recordings distinguish the assigned model from the controller that actually acted. For example, a bot can follow a scripted route, use ML to aim and then return to scripted objective handling. `predictions` counts network decisions. `applied` counts simulation ticks on which a bot accepted a model command. Neither count measures kills or wins.

## Check map support

```sh
npm run test:maps
npm run test:maps -- ../chokepoint-game/examples/*.cpmap
```

Without file arguments the check covers all official team variants. With package paths it tests those files instead. It launches a short live session for each variant, checks that the model runs, and converts a sample from all ten seats in temporary storage. Packages without team missions are reported separately. Use [the full pilot](../../README.md#run-frimas-from-start-to-finish) to check completed rounds, training, held-out evaluation and the exported model.
