"""Discover local OpenPI checkpoints and serve one over WebSocket."""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config

MANIFEST = Path("assets/lerobot_v3_policy.json")
DEFAULT_ROOT = Path("/data/checkpoints")
RTC_OPTIONS = (("inference_delay", int, 0), ("execution_horizon", int, 10), ("max_guidance_weight", float, 10.0))
TCP_COMPONENTS = {
    "x_m": "position X (m)",
    "y_m": "position Y (m)",
    "z_m": "position Z (m)",
    "qx": "orientation quaternion X",
    "qy": "orientation quaternion Y",
    "qz": "orientation quaternion Z",
    "qw": "orientation quaternion W",
}


def action_meaning(name: str, *, delta: bool) -> str:
    group, separator, component = name.partition(".tcp_world.")
    if separator and component in TCP_COMPONENTS:
        return f"{group.replace('_', ' ').capitalize()} TCP, world-frame {TCP_COMPONENTS[component]}"
    group, separator, joint = name.partition(".joint_target.")
    if separator:
        return f"{group.replace('_', ' ').capitalize()} target for {joint}"
    return "Joint/feature delta" if delta else "Action feature in dataset representation"


def checkpoint_format(path: Path) -> str | None:
    if (path / "model.safetensors").is_file():
        return "PyTorch"
    if (path / "params").is_dir() and (path / "_CHECKPOINT_METADATA").is_file():
        metadata = json.loads((path / "_CHECKPOINT_METADATA").read_text())
        if metadata.get("commit_timestamp_nsecs"):
            return "JAX"
    return None


def describe(path: Path, root: Path) -> dict:
    manifest_path = path / MANIFEST
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    adapter = manifest.get("adapter", {})
    relative = path.relative_to(root).parts if path.is_relative_to(root) else ()
    model = manifest.get("model", {})
    return {
        "checkpoint": str(path),
        "format": checkpoint_format(path),
        "config": "pi05_lerobot_v3" if manifest else relative[0] if len(relative) >= 3 else None,
        "experiment": path.parent.name,
        "step": int(path.name) if path.name.isdecimal() else None,
        "robot_type": adapter.get("robot_type"),
        "state_dim": len(adapter["state_names"]) if "state_names" in adapter else None,
        "action_dim": len(adapter["action_names"]) if "action_names" in adapter else None,
        "action_horizon": model.get("action_horizon"),
        "action_names": adapter.get("action_names", []),
        "delta_actions": adapter.get("delta_actions", {}),
        "camera_keys": list(adapter.get("cameras", {}).values()),
    }


def print_checkpoint(info: dict) -> None:
    fields = {
        "Checkpoint": info["checkpoint"],
        "Format": info["format"],
        "OpenPI config": info["config"],
        "Experiment": info["experiment"],
        "Step": info["step"],
        "Robot": info["robot_type"],
        "State dimensions": info["state_dim"],
        "Action dimensions": info["action_dim"],
        "Action chunk length": f"{info['action_horizon']} steps" if info["action_horizon"] is not None else None,
        "Cameras": ", ".join(info["camera_keys"]) or None,
    }
    width = max(map(len, fields))
    for label, value in fields.items():
        print(f"  {label:<{width}}  {value if value is not None else '—'}")

    print("  Action mapping (zero-based index in actions[t])")
    if not info["action_names"]:
        print("    Checkpoint does not declare named action channels.")
    for index, name in enumerate(info["action_names"]):
        delta = info["delta_actions"].get(name)
        meaning = action_meaning(name, delta=delta is not None)
        print(f"    [{index}] {name}  |  {meaning}")
        if delta is not None:
            print(f"        Trained relative to {delta}; server adds the state offset back.")


def discover_checkpoints(root: Path, checkpoint: Path | None = None) -> list[dict]:
    root = root.expanduser().resolve()
    if checkpoint is not None:
        candidates = [checkpoint.expanduser().resolve()]
    else:
        candidates = {
            p.parent for pattern in ("_CHECKPOINT_METADATA", "model.safetensors") for p in root.rglob(pattern)
        }
    checkpoints = [describe(p, root) for p in candidates if checkpoint_format(p)]
    checkpoints.sort(key=lambda item: (Path(item["checkpoint"]).stat().st_mtime_ns, item["checkpoint"]), reverse=True)
    return checkpoints


def websocket_address(host: str, port: int) -> str:
    host = f"[{host}]" if ":" in host else host
    return f"ws://{host}:{port}"


def rtc_option_valid(name: str, value: int | float, horizon: int | None) -> bool:
    if name == "max_guidance_weight":
        return 0 <= value < float("inf")
    return int(name == "execution_horizon") <= value and (horizon is None or value <= horizon)


async def serve(args, info: dict) -> None:
    tokenizer = args.tokenizer
    if tokenizer is None and info["config"] == "pi05_lerobot_v3":
        cached = Path("/data/base_ckpt/big_vision/paligemma_tokenizer.model")
        tokenizer = str(cached) if cached.is_file() else None
    policy = policy_config.create_trained_policy(
        config.get_config(info["config"]),
        info["checkpoint"],
        default_prompt=args.default_prompt,
        tokenizer_path=tokenizer,
    )
    rtc_defaults = {name: getattr(args, f"rtc_{name}") for name, _, _ in RTC_OPTIONS}
    server = WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy.metadata,
        rtc_defaults=rtc_defaults,
        warmup=policy.warmup,
    )
    logging.info("Binding WebSocket to %s", websocket_address(args.host, args.port))
    await server.run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--checkpoint", type=Path, help="Path to a checkpoint step directory.")
    parser.add_argument("--config", help="OpenPI training config, if it cannot be inferred from the checkpoint.")
    parser.add_argument("--tokenizer", help="Local PaliGemma tokenizer for a generic LeRobot v3 checkpoint.")
    parser.add_argument("--default-prompt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--list", action="store_true", help="List checkpoints without loading a model.")
    for name, value_type, default in RTC_OPTIONS:
        parser.add_argument(
            f"--rtc-{name.replace('_', '-')}",
            type=value_type,
            default=None,
            help=f"Default for RTC requests ({default}); clients may override it.",
        )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    checkpoints = discover_checkpoints(args.root, args.checkpoint)
    if args.list:
        print(f"Found {len(checkpoints)} completed checkpoint(s)\n")
        for index, info in enumerate(checkpoints, start=1):
            print(f"[{index}] {info['experiment']}")
            print_checkpoint(info)
            print()
        return
    if not checkpoints:
        parser.error("No completed checkpoint found. Check --root or supply a step directory with --checkpoint.")
    info = checkpoints[0]
    info["config"] = args.config or info["config"]
    if not info["config"]:
        parser.error("Cannot infer the OpenPI config. Supply --config.")
    for name, _, default in RTC_OPTIONS:
        option = f"rtc_{name}"
        horizon = info["action_horizon"]
        value = getattr(args, option)
        if value is None:
            value = min(default, horizon) if name == "execution_horizon" and horizon is not None else default
            setattr(args, option, value)
        if not rtc_option_valid(name, value, horizon):
            parser.error(f"Invalid RTC {name.replace('_', ' ')} for this checkpoint.")
    print("Loading OpenPI checkpoint", flush=True)
    print_checkpoint(info)
    print(flush=True)
    asyncio.run(serve(args, info))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
