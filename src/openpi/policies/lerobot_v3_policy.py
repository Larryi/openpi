"""Configurable observation and action transforms for LeRobot v3."""

import dataclasses
import hashlib
import json

import numpy as np

from openpi import transforms
from openpi.models import model

MANIFEST_FILENAME = "lerobot_v3_policy.json"


def _names(names, label):
    if not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{label} must be a nonempty list of feature names")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} must contain unique names")
    return tuple(names)


@dataclasses.dataclass(frozen=True)
class AdapterSpec:
    """Names follow dataset vector order. Cameras map model slots to raw observation keys."""

    cameras: dict[str, str]
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    robot_type: str | None = None
    delta_actions: dict[str, str] = dataclasses.field(default_factory=dict)
    # Full raw column orders. state_names selects and orders the model's state.
    state_sources: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_json(cls, payload: str) -> "AdapterSpec":
        data = json.loads(payload)
        for key in ("state_names", "action_names"):
            data[key] = _names(data.get(key), key)
        sources = data.get("state_sources", {})
        if not isinstance(sources, dict) or any(not key or not key.startswith("observation.") for key in sources):
            raise ValueError("state_sources must map observation columns to their full raw feature names")
        data["state_sources"] = {key: _names(names, key) for key, names in sources.items()}
        flat_names = [name for names in data["state_sources"].values() for name in names]
        if sources and (len(flat_names) != len(set(flat_names)) or set(data["state_names"]) - set(flat_names)):
            raise ValueError("state_sources must identify every selected state name unambiguously")
        spec = cls(**data)
        if (
            not isinstance(spec.cameras, dict)
            or not spec.cameras
            or set(spec.cameras) - set(model.IMAGE_KEYS)
            or any(not isinstance(key, str) or not key for key in spec.cameras.values())
        ):
            raise ValueError(f"Map at least one camera using model slots {model.IMAGE_KEYS}")
        if (
            not isinstance(spec.delta_actions, dict)
            or set(spec.delta_actions) - set(spec.action_names)
            or any(not isinstance(name, str) or name not in spec.state_names for name in spec.delta_actions.values())
        ):
            raise ValueError("delta_actions must map action names to corresponding state names")
        return spec

    def to_json(self) -> str:
        payload = dataclasses.asdict(self)
        if not self.state_sources:
            # Keep existing adapters' normalization fingerprints and manifests.
            del payload["state_sources"]
        return json.dumps(payload, sort_keys=True)

    def state_vector(self, data: dict) -> np.ndarray:
        """Project named state columns for an individual observation or a batch."""
        if not self.state_sources:
            return np.asarray(data["observation.state"], dtype=np.float32)
        values_by_name = {}
        for feature, names in self.state_sources.items():
            if feature not in data:
                raise ValueError(f"Missing state observation {feature!r}")
            values = np.asarray(data[feature], dtype=np.float32)
            if values.ndim == 0 or values.shape[-1] != len(names):
                raise ValueError(f"Unexpected {feature} shape {values.shape}; expected {len(names)} values per frame")
            values_by_name.update((name, values[..., index]) for index, name in enumerate(names))
        return np.stack([values_by_name[name] for name in self.state_names], axis=-1)

    def asset_id(self, base_id: str) -> str:
        digest = hashlib.sha256(self.to_json().encode()).hexdigest()[:16]
        return f"{base_id}-{digest}"

    def transforms(self) -> transforms.Group:
        state_indices = tuple(self.state_names.index(name) for name in self.delta_actions.values())
        action_indices = tuple(self.action_names.index(name) for name in self.delta_actions)
        return transforms.Group(
            inputs=[Inputs(self), ActionOffsets(state_indices, action_indices, sign=-1)],
            outputs=[ActionOffsets(state_indices, action_indices, sign=1), Outputs(len(self.action_names))],
        )


def _rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected a single RGB frame, got {image.shape}")
    if image.shape[-1] != 3 and image.shape[0] == 3:
        image = np.moveaxis(image, 0, -1)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected three RGB channels, got {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all():
            raise ValueError("RGB frame contains non-finite values")
        image = np.clip(image * (255.0 if image.max() <= 1 else 1.0), 0, 255).astype(np.uint8)
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 or floating-point RGB frame, got {image.dtype}")
    return image


@dataclasses.dataclass(frozen=True)
class Inputs(transforms.DataTransformFn):
    spec: AdapterSpec

    def __call__(self, data: dict) -> dict:
        images = {slot: _rgb(data[key]) for slot, key in self.spec.cameras.items()}
        blank = np.zeros_like(next(iter(images.values())))
        state = self.spec.state_vector(data)
        if state.shape != (len(self.spec.state_names),):
            raise ValueError(f"Unexpected state shape {state.shape}; expected {len(self.spec.state_names)} values")
        result = {
            "state": state,
            "image": {slot: images.get(slot, blank) for slot in model.IMAGE_KEYS},
            "image_mask": {slot: np.bool_(slot in images) for slot in model.IMAGE_KEYS},
        }
        if "action" in data:
            actions = np.asarray(data["action"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != len(self.spec.action_names):
                raise ValueError(
                    f"Unexpected action chunk shape {actions.shape}; expected [T, {len(self.spec.action_names)}]"
                )
            result["actions"] = actions
        for key in ("prompt", "task"):
            if key in data:
                result["prompt"] = data[key]
                break
        return result


@dataclasses.dataclass(frozen=True)
class ActionOffsets(transforms.DataTransformFn):
    state_indices: tuple[int, ...]
    action_indices: tuple[int, ...]
    sign: int

    def __call__(self, data: dict) -> dict:
        if self.action_indices and "actions" in data:
            actions = np.array(data["actions"], copy=True)
            offset = np.asarray(data["state"])[..., list(self.state_indices)]
            actions[..., list(self.action_indices)] += self.sign * offset[..., None, :]
            return {**data, "actions": actions}
        return data


@dataclasses.dataclass(frozen=True)
class Outputs(transforms.DataTransformFn):
    action_dim: int

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., : self.action_dim]}
