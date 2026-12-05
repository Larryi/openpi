"""Choose a local OpenPI checkpoint and network binding interactively."""

import argparse
import asyncio
import ipaddress
import logging
from pathlib import Path
import socket

import psutil

from openpi.training import config
from scripts import serve_local_checkpoint as local


def choose_checkpoint(root: Path) -> dict:
    checkpoints = local.discover_checkpoints(root)
    for index, info in enumerate(checkpoints, start=1):
        print(f"\n[{index}] {info['experiment']}")
        local.print_checkpoint(info)
    if not checkpoints:
        print(f"No completed checkpoints under {root}.")
    print("\n[0] Enter a custom checkpoint directory")
    while True:
        choice = input("Checkpoint [0]: ").strip() or "0"
        if choice == "0":
            path = input("Checkpoint step directory: ").strip()
            if path and (matches := local.discover_checkpoints(root, Path(path))):
                return matches[0]
            print("Enter a directory containing a complete checkpoint.")
        elif choice.isdecimal() and 1 <= int(choice) <= len(checkpoints):
            return checkpoints[int(choice) - 1]
        else:
            print("Choose a checkpoint number.")


def choose_host() -> str:
    bindings = [("Loopback (this machine only)", "127.0.0.1"), ("All IPv4 interfaces", "0.0.0.0")]
    try:
        interfaces = psutil.net_if_addrs()
    except OSError:
        print("Network interface enumeration is unavailable. Choose a preset or enter an IP.")
        interfaces = {}
    for interface, addresses in sorted(interfaces.items()):
        for addr in addresses:
            if addr.family not in (socket.AF_INET, socket.AF_INET6):
                continue
            if not ipaddress.ip_address(addr.address).is_loopback:
                bindings.append((interface, addr.address))
    print("\nNetwork binding")
    for index, (label, address) in enumerate(bindings, start=1):
        print(f"[{index}] {label:<30} {address}")
    print("[0] Enter a custom bind IP")
    while True:
        choice = input("Bind address [1]: ").strip() or "1"
        if choice == "0":
            try:
                return str(ipaddress.ip_address(input("Local IPv4 or IPv6 address: ").strip()))
            except ValueError:
                print("Enter a valid local IP address.")
        elif choice.isdecimal() and 1 <= int(choice) <= len(bindings):
            return bindings[int(choice) - 1][1]
        else:
            print("Choose a binding number.")


def choose_port() -> int:
    while True:
        value = input("Port [8000]: ").strip() or "8000"
        if value.isdecimal() and 1 <= int(value) <= 65535:
            return int(value)
        print("Enter a port between 1 and 65535.")


def choose_rtc_defaults(args: argparse.Namespace, horizon: int | None) -> None:
    print("\nRTC request defaults (Enter accepts the shown value)")
    for name, value_type, configured_default in local.RTC_OPTIONS:
        default = configured_default
        if name == "execution_horizon" and horizon is not None:
            default = min(default, horizon)
        while True:
            entry = input(f"{name.replace('_', ' ').capitalize()} [{default}]: ").strip()
            try:
                value = value_type(entry) if entry else default
                if local.rtc_option_valid(name, value, horizon):
                    setattr(args, f"rtc_{name}", value)
                    break
            except ValueError:
                pass
            print("Enter a non-negative finite value within the action horizon for step counts; horizon starts at 1.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=local.DEFAULT_ROOT)
    parser.add_argument("--tokenizer", help="Local PaliGemma tokenizer for a generic LeRobot v3 checkpoint.")
    parser.add_argument("--default-prompt")
    args = parser.parse_args()
    try:
        info = choose_checkpoint(args.root)
        while not info["config"]:
            name = input("OpenPI training config: ").strip()
            try:
                config.get_config(name)
            except ValueError as exc:
                print(exc)
            else:
                info["config"] = name
        args.host = choose_host()
        args.port = choose_port()
        choose_rtc_defaults(args, info["action_horizon"])
        print("\nSelected checkpoint")
        local.print_checkpoint(info)
        print(f"\nWebSocket bind address  {local.websocket_address(args.host, args.port)}")
        if not ipaddress.ip_address(args.host).is_loopback:
            print("Remote clients with network access can call this service; OpenPI does not require authentication.")
        if input("Start server? [y/N]: ").strip().lower() in {"y", "yes"}:
            asyncio.run(local.serve(args, info))
    except (EOFError, KeyboardInterrupt):
        print("\nExited.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
