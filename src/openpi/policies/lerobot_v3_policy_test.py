import json

import numpy as np
import pytest

from openpi import transforms
from openpi.policies import lerobot_v3_policy


def test_adapter_roundtrip_with_different_state_and_action_layouts():
    spec = lerobot_v3_policy.AdapterSpec.from_json(
        json.dumps(
            {
                "cameras": {"right_wrist_0_rgb": "wrist"},
                "state_names": ["joint_b", "joint_a", "extra"],
                "action_names": ["joint_a_target", "gripper"],
                "delta_actions": {"joint_a_target": "joint_a"},
            }
        )
    )
    group = spec.transforms()
    action = np.array([[6.0, 0.8], [7.0, 0.9]], dtype=np.float32)
    converted = transforms.compose(group.inputs)(
        {
            "observation.state": [2, 5, 9],
            "wrist": np.ones((3, 8, 10), dtype=np.float32),
            "action": action,
            "task": "pick",
        }
    )
    assert converted["image"]["right_wrist_0_rgb"].shape == (8, 10, 3)
    assert not converted["image_mask"]["base_0_rgb"]
    assert converted["prompt"] == "pick"
    np.testing.assert_array_equal(converted["actions"][:, 0], [1.0, 2.0])
    padded = transforms.PadStatesAndActions(32)(converted)
    restored = transforms.compose(group.outputs)(padded)
    np.testing.assert_array_equal(restored["actions"], action)
    assert spec.asset_id("test") == lerobot_v3_policy.AdapterSpec.from_json(spec.to_json()).asset_id("test")


def test_adapter_rejects_unknown_delta_reference():
    with pytest.raises(ValueError, match="delta_actions"):
        lerobot_v3_policy.AdapterSpec.from_json(
            '{"cameras":{"base_0_rgb":"front"},"state_names":["x"],'
            '"action_names":["target"],"delta_actions":{"target":"unknown"}}'
        )


def test_adapter_selects_state_names_from_multiple_raw_columns():
    spec = lerobot_v3_policy.AdapterSpec.from_json(
        json.dumps(
            {
                "cameras": {"base_0_rgb": "front"},
                "state_sources": {
                    "observation.state": ["left_finger", "right_finger"],
                    "observation.tcp_world": ["left_x", "right_x"],
                },
                "state_names": ["right_x", "left_x", "left_finger"],
                "action_names": ["left_x_target"],
            }
        )
    )
    inputs = transforms.compose(spec.transforms().inputs)
    sample = {
        "observation.state": [0.4, 1.6],
        "observation.tcp_world": [2.0, 3.0],
        "front": np.ones((8, 10, 3), dtype=np.uint8),
        "action": [[4.0], [5.0]],
    }
    result = inputs(sample)
    np.testing.assert_allclose(result["state"], [3.0, 2.0, 0.4])
    np.testing.assert_array_equal(result["actions"], sample["action"])
    assert lerobot_v3_policy.AdapterSpec.from_json(spec.to_json()).asset_id("test") == spec.asset_id("test")
    with pytest.raises(ValueError, match="Missing state observation"):
        inputs({key: value for key, value in sample.items() if key != "observation.tcp_world"})
