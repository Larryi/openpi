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
