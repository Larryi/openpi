# Pi0.5 with a LeRobot v3 robot adapter

Use `pi05_lerobot_v3` with a local LeRobot v3 dataset. Start with
[so101_adapter.json](so101_adapter.json) and set the fields to match your dataset's `meta/info.json`.

- `cameras` maps one to three Pi0.5 RGB slots (`base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb`) to
  dataset keys. Unused slots are masked.
- `state_names` and `action_names` are the ordered feature names of `observation.state` and `action`.
  The vectors may have different lengths, up to the model's configured width (32 by default).
- `robot_type` optionally validates the dataset's robot type.
- `delta_actions` optionally maps an absolute action component to its corresponding state component. Those
  components use `action - state` at training time and add the observation state back at inference.
  Unlisted components retain the dataset representation. Use this only when the referenced components use
  the same units and coordinate frame. Rotation composition, IK and controller-specific conversions
  belong in custom transforms or the deployment client.

From the repository root, set paths for your dataset, tokenizer and base params. Compute normalization,
then train with the same adapter and repo ID:

```bash
DATASET_ROOT=/absolute/path/to/lerobot_v3_dataset
DATASET_ID=my_robot_dataset
ADAPTER=examples/lerobot_v3/so101_adapter.json
TOKENIZER=/absolute/path/to/tokenizer.model
BASE_PARAMS=/absolute/path/to/pi05_base/params

.venv/bin/python scripts/compute_norm_stats.py \
  --config-name pi05_lerobot_v3 --repo-id "$DATASET_ID" \
  --dataset-root "$DATASET_ROOT" --adapter-path "$ADAPTER" --tokenizer-path "$TOKENIZER"

.venv/bin/python scripts/train.py pi05_lerobot_v3 --exp-name my_robot \
  --data.repo-id "$DATASET_ID" --data.root "$DATASET_ROOT" \
  --data.adapter-path "$ADAPTER" --data.tokenizer-path "$TOKENIZER" \
  --weight-loader.params-path "$BASE_PARAMS"
```

Normalization assets are keyed by the dataset/asset ID and adapter contents. Use distinct dataset or
asset IDs when training on different data with the same adapter. A saved checkpoint step contains
the model configuration, adapter and normalization assets:

```bash
.venv/bin/python scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config pi05_lerobot_v3 --policy.dir /absolute/path/to/checkpoint/step \
  --policy.tokenizer-path "$TOKENIZER"
```

The client sends one observation with the camera keys from the adapter, a one-dimensional
`observation.state` in the declared order and a `prompt` string. The policy returns
`actions` with shape `[action_horizon, len(action_names)]` in dataset units and order.
Server metadata includes the adapter and action horizon. Hardware I/O remains in the deployment
client. Weighted dataset mixtures share one adapter and FPS.

### Selecting state dimensions from multiple columns

Set `state_sources` to the full name order of each raw observation vector. The
adapter assembles `state_names` in the order listed, and the loader checks each
source's metadata before training. For example, a task can read right-arm and
left-arm world TCPs followed by selected left-hand joints, while discarding
unneeded right-hand joints. Omitting `state_sources` reads `observation.state`
directly, as in the original adapters.

Use a separate adapter and normalization assets for each state/action contract.
Serving inputs must provide the same raw observation columns as training. A
dataset that already materializes the desired vector as `observation.state` can
use the simpler adapter without `state_sources`.
