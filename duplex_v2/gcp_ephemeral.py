"""Ephemeral on-demand GCP GCE inference launcher, systemd bundle renderer, and auto-sleep watchdog."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys


_PREFIX_RE = re.compile(r"^[a-z][a-z0-9-]{1,24}$")
_PROFILES = {
    "split": ("a2-ultragpu-1g", "g2-standard-8"),
    "large-track-b": ("a3-highgpu-2g", "g2-standard-8"),
}
_HOURLY_USD = {
    ("split", True): 1.55,
    ("split", False): 4.55,
    ("large-track-b", True): 5.90,
    ("large-track-b", False): 18.20,
}


@dataclass(frozen=True)
class EphemeralGcpConfig:
    """Configuration for pre-baked, zero-idle-burn GCP inference VMs."""

    project: str = "aurium-duplex-live-20261024"
    region: str = "europe-west4"
    zone: str = "europe-west4-b"
    name_prefix: str = "duplex-live"
    profile: str = "split"
    spot: bool = True
    idle_timeout_minutes: int = 15
    startup_grace_minutes: int = 10
    s1_disk_gb: int = 200
    speech_disk_gb: int = 100
    milestone_bucket: str = "gs://aurium-duplex-live-20261024-milestones/duplex-v2"
    gateway_port: int = 8876
    enable_track_b_v5: bool = False
    enable_qwen4_s2: bool = False
    track_b_milestone: str = "track-b-v13"
    talker_bridge_milestone: str = "track-b-s3v5-promo"
    audio_router_milestone: str = "track-a-audio-router"

    def __post_init__(self):
        if not self.project or not isinstance(self.project, str):
            raise ValueError("Expected non-empty GCP project ID")
        if not self.zone.startswith(f"{self.region}-"):
            raise ValueError(f"Zone {self.zone!r} does not belong to region {self.region!r}")
        if not _PREFIX_RE.fullmatch(self.name_prefix):
            raise ValueError(f"Invalid VM name_prefix: {self.name_prefix!r}")
        if self.profile not in _PROFILES:
            raise ValueError(f"Unsupported profile {self.profile!r}; expected one of {sorted(_PROFILES)}")
        if type(self.idle_timeout_minutes) is not int or not 5 <= self.idle_timeout_minutes <= 240:
            raise ValueError("idle_timeout_minutes must be an integer between 5 and 240")
        if type(self.startup_grace_minutes) is not int or not 1 <= self.startup_grace_minutes <= 60:
            raise ValueError("startup_grace_minutes must be an integer between 1 and 60")
        if not self.milestone_bucket.startswith("gs://"):
            raise ValueError("milestone_bucket must be a gs:// URI")
        if type(self.gateway_port) is not int or not 1 <= self.gateway_port <= 65535:
            raise ValueError("gateway_port must be a valid TCP port")

    @property
    def s1_vm_name(self) -> str:
        return f"{self.name_prefix}-s1"

    @property
    def speech_vm_name(self) -> str:
        return f"{self.name_prefix}-speech"

    @property
    def s1_machine_type(self) -> str:
        return _PROFILES[self.profile][0]

    @property
    def speech_machine_type(self) -> str:
        return _PROFILES[self.profile][1]

    @property
    def estimated_hourly_usd(self) -> dict[str, float]:
        return {
            "active_hourly_usd": _HOURLY_USD[(self.profile, self.spot)],
            "idle_gpu_hourly_usd": 0.0,
        }


def create_vm_commands(config: EphemeralGcpConfig) -> dict[str, list[str]]:
    """Build gcloud commands to create pre-baked S1 and speech/gateway VMs."""
    def _base(name: str, machine_type: str, disk_gb: int, role: str, scopes: str) -> list[str]:
        cmd = [
            "gcloud",
            "compute",
            "instances",
            "create",
            name,
            "--quiet",
            f"--project={config.project}",
            f"--zone={config.zone}",
            f"--machine-type={machine_type}",
            f"--boot-disk-size={disk_gb}GB",
            "--boot-disk-type=pd-ssd",
            "--no-boot-disk-auto-delete",
            "--maintenance-policy=TERMINATE",
            f"--scopes={scopes}",
            f"--labels=app=duplex-live,mode=ephemeral,profile={config.profile},role={role}",
        ]
        if config.spot:
            cmd.extend([
                "--provisioning-model=SPOT",
                "--instance-termination-action=STOP",
            ])
        return cmd

    return {
        "s1": _base(
            config.s1_vm_name,
            config.s1_machine_type,
            config.s1_disk_gb,
            "s1",
            "https://www.googleapis.com/auth/devstorage.read_only",
        ),
        "speech": _base(
            config.speech_vm_name,
            config.speech_machine_type,
            config.speech_disk_gb,
            "speech-gateway",
            "https://www.googleapis.com/auth/compute,https://www.googleapis.com/auth/devstorage.read_only",
        ),
    }


def wake_commands(config: EphemeralGcpConfig) -> list[list[str]]:
    """Build the single gcloud command to wake both stopped inference VMs."""
    return [[
        "gcloud",
        "compute",
        "instances",
        "start",
        config.s1_vm_name,
        config.speech_vm_name,
        "--quiet",
        f"--project={config.project}",
        f"--zone={config.zone}",
    ]]


def sleep_commands(config: EphemeralGcpConfig) -> list[list[str]]:
    """Build the single gcloud command to stop both VMs to $0/hr GPU burn."""
    return [[
        "gcloud",
        "compute",
        "instances",
        "stop",
        config.s1_vm_name,
        config.speech_vm_name,
        "--quiet",
        f"--project={config.project}",
        f"--zone={config.zone}",
    ]]


def status_command(config: EphemeralGcpConfig) -> list[str]:
    """Build the read-only gcloud command to inspect ephemeral duplex-live VMs."""
    return [
        "gcloud",
        "compute",
        "instances",
        "list",
        "--quiet",
        f"--project={config.project}",
        "--filter=labels.app=duplex-live",
        "--format=json",
    ]


def evaluate_idle_watchdog(
    active_rooms: int,
    last_activity_s: float,
    boot_s: float,
    now_s: float,
    *,
    idle_timeout_s: float = 900.0,
    startup_grace_s: float = 600.0,
) -> tuple[bool, str]:
    """Decide whether an ephemeral inference host should auto-stop due to inactivity."""
    if type(active_rooms) is not int or active_rooms < 0:
        raise ValueError("active_rooms must be a non-negative integer")
    for name, val in (
        ("last_activity_s", last_activity_s),
        ("boot_s", boot_s),
        ("now_s", now_s),
        ("idle_timeout_s", idle_timeout_s),
        ("startup_grace_s", startup_grace_s),
    ):
        if type(val) not in (int, float) or not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if now_s < boot_s or now_s < last_activity_s:
        raise ValueError("now_s cannot precede boot_s or last_activity_s")
    if idle_timeout_s <= 0 or startup_grace_s < 0:
        raise ValueError("Timeouts must be positive")

    if active_rooms > 0:
        return False, "active_rooms"
    if (now_s - boot_s) < startup_grace_s:
        return False, "startup_grace"
    if (now_s - last_activity_s) < idle_timeout_s:
        return False, "recently_active"
    return True, "idle_timeout_exceeded"


def render_idle_watchdog_script(config: EphemeralGcpConfig) -> str:
    """Render a standalone Python 3 idle-shutdown watchdog polling GET /healthz."""
    idle_s = config.idle_timeout_minutes * 60
    grace_s = config.startup_grace_minutes * 60
    return f'''#!/usr/bin/env python3
"""Auto-sleep watchdog for ephemeral Duplex Live GCP inference VMs."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen

STATE_PATH = Path("/run/duplex-idle-watchdog.json")
HEALTHZ_URL = "http://127.0.0.1:{config.gateway_port}/healthz"
IDLE_TIMEOUT_S = {idle_s}
STARTUP_GRACE_S = {grace_s}
S1_VM = {config.s1_vm_name!r}
ZONE = {config.zone!r}


def read_uptime_s() -> float:
    raw = Path("/proc/uptime").read_text().split()[0]
    return float(raw)


def fetch_active_rooms() -> int:
    try:
        with urlopen(HEALTHZ_URL, timeout=3) as resp:
            payload = json.loads(resp.read().decode())
        rooms = payload.get("active_rooms", 0)
        return rooms if type(rooms) is int and rooms >= 0 else 0
    except Exception:
        return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    now_s = time.time()
    boot_s = now_s - read_uptime_s()
    state = {{"last_activity_s": now_s}}
    if STATE_PATH.is_file():
        try:
            loaded = json.loads(STATE_PATH.read_text())
            if isinstance(loaded.get("last_activity_s"), (int, float)):
                state["last_activity_s"] = min(float(loaded["last_activity_s"]), now_s)
        except Exception:
            pass

    active_rooms = fetch_active_rooms()
    if active_rooms > 0:
        state["last_activity_s"] = now_s
    STATE_PATH.write_text(json.dumps(state) + "\\n")

    idle_for = now_s - state["last_activity_s"]
    up_for = now_s - boot_s
    should_sleep = active_rooms == 0 and up_for >= STARTUP_GRACE_S and idle_for >= IDLE_TIMEOUT_S
    if not should_sleep:
        return 0

    if args.dry_run:
        print(f"DRY_RUN: would stop {{S1_VM}} and power off self (idle_for={{idle_for:.0f}}s)")
        return 0

    subprocess.run(
        ["gcloud", "compute", "instances", "stop", S1_VM, "--quiet", f"--zone={{ZONE}}"],
        check=False,
        timeout=60,
    )
    subprocess.run(["sudo", "/sbin/shutdown", "-h", "now"], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _render_systemd_units(config: EphemeralGcpConfig) -> dict[str, str]:
    watchdog_service = """[Unit]
Description=Duplex Live Ephemeral Idle Shutdown Watchdog
After=network-online.target duplex-gateway.service

[Service]
Type=oneshot
ExecStart=/usr/bin/python3 /usr/local/bin/duplex-idle-watchdog.py
"""
    watchdog_timer = """[Unit]
Description=Run Duplex Live Idle Shutdown Watchdog every 60s

[Timer]
OnBootSec=2min
OnUnitActiveSec=60s

[Install]
WantedBy=timers.target
"""
    gateway_flags = [
        f"--local-services --daemon --port {config.gateway_port}",
        "--model-turns --asr-partials",
        "--gemini-api-key-env GEMINI_API_KEY",
    ]
    if config.enable_track_b_v5:
        gateway_flags.extend([
            "--natural-persona --neural-vad",
            "--track-b-bundle /var/lib/duplex-live/milestone/track-b/best_stage2_duplex_lora.pt",
            "--track-b-encoder-path /var/lib/duplex-live/models/whisper-large-v3-turbo",
            "--track-b-thinker-path /var/lib/duplex-live/restored/export",
            "--track-b-talker-bridge /var/lib/duplex-live/milestone/talker/talker_bridge.pt",
            "--track-b-residual-tts-model /var/lib/duplex-live/models/Qwen3-TTS-12Hz-1.7B-Base",
            "--audio-router-head /var/lib/duplex-live/milestone/router/audio_router_head.json",
        ])
    if config.enable_qwen4_s2:
        gateway_flags.extend([
            "--s2-model-label Qwen4-35B-A3B-FP8",
            "--s2-served-model duplex-v2-qwen4-s2",
            "--s2-reasoning-effort low",
            "--s2-reasoning-budget 192",
        ])
    gateway_flags.append("--out /var/lib/duplex-live/gateway")
    gateway_exec = "/usr/bin/python3 -m duplex_v2.launch Mac-switch " + " ".join(gateway_flags)

    gateway_service = f"""[Unit]
Description=Duplex Live Gateway Daemon
After=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/duplex-live
Environment=PYTHONUNBUFFERED=1
ExecStart={gateway_exec}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""
    s1_extra = " --enable-prompt-embeds" if config.enable_track_b_v5 else ""
    s1_service = f"""[Unit]
Description=Duplex Live Foreground S1 vLLM Daemon
After=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/duplex-live
Environment=PYTHONUNBUFFERED=1
ExecStart=/usr/bin/python3 -m duplex_v2.launch C-foreground --local-services --daemon{s1_extra} --model /var/lib/duplex-live/restored/export --out /var/lib/duplex-live/s1
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""
    extra_restore = ""
    if config.enable_track_b_v5:
        extra_restore = f"""
mkdir -p "${{STAGE_DIR}}/track-b" "${{STAGE_DIR}}/talker" "${{STAGE_DIR}}/router"
gcloud storage cp "{config.milestone_bucket}/{config.track_b_milestone}/best_stage2_duplex_lora.pt" "${{STAGE_DIR}}/track-b/best_stage2_duplex_lora.pt"
gcloud storage cp "{config.milestone_bucket}/{config.talker_bridge_milestone}/talker_bridge.pt" "${{STAGE_DIR}}/talker/talker_bridge.pt"
gcloud storage cp "{config.milestone_bucket}/{config.audio_router_milestone}/audio_router_head.json" "${{STAGE_DIR}}/router/audio_router_head.json"
"""
    restore_script = f"""#!/usr/bin/env bash
set -euo pipefail
MILESTONE_NAME="${{1:?Usage: restore-milestone.sh <milestone-folder> <base-snapshot-dir>}}"
BASE_DIR="${{2:?Usage: restore-milestone.sh <milestone-folder> <base-snapshot-dir>}}"
STAGE_DIR="/var/lib/duplex-live/milestone"
RESTORE_DIR="/var/lib/duplex-live/restored"

mkdir -p "${{STAGE_DIR}}"
gcloud storage cp -r "{config.milestone_bucket}/${{MILESTONE_NAME}}/*" "${{STAGE_DIR}}/"
python3 -m duplex_v2.adapter_milestone restore "${{STAGE_DIR}}" "${{BASE_DIR}}" "${{RESTORE_DIR}}"{extra_restore}"""
    units = {
        "duplex-idle-watchdog.service": watchdog_service,
        "duplex-idle-watchdog.timer": watchdog_timer,
        "duplex-gateway.service": gateway_service,
        "duplex-s1.service": s1_service,
        "restore-milestone.sh": restore_script,
    }
    if config.enable_qwen4_s2:
        units["duplex-s2-qwen4.service"] = """[Unit]
Description=Duplex Live Async S2 Qwen4-35B-A3B-FP8 Worker Daemon
After=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/duplex-live
Environment=PYTHONUNBUFFERED=1
Environment=CUDA_VISIBLE_DEVICES=1
ExecStart=/usr/local/bin/vllm serve /var/lib/duplex-live/models/Qwen4-35B-A3B-FP8 --host 127.0.0.1 --port 18126 --served-model-name duplex-v2-qwen4-s2 --reasoning-parser qwen3 --max-model-len 16384 --gpu-memory-utilization 0.85
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""
    return units


def render_bundle(config: EphemeralGcpConfig, out_dir: Path) -> dict:
    """Write the complete ephemeral GCP deployment bundle and SHA-256 manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {
        "duplex-idle-watchdog.py": render_idle_watchdog_script(config),
        **_render_systemd_units(config),
        "commands.json": json.dumps(
            {
                "project": config.project,
                "region": config.region,
                "zone": config.zone,
                "profile": config.profile,
                "spot": config.spot,
                "estimated_hourly_usd": config.estimated_hourly_usd,
                "create": create_vm_commands(config),
                "wake": wake_commands(config),
                "sleep": sleep_commands(config),
                "status": status_command(config),
            },
            indent=2,
        )
        + "\n",
    }

    digests = {}
    for name, content in files.items():
        path = out_dir / name
        path.write_text(content)
        if name.endswith((".py", ".sh")):
            path.chmod(0o755)
        digests[name] = sha256(path.read_bytes()).hexdigest()

    manifest = {
        "schema": "duplex-v2-gcp-ephemeral-bundle-v1",
        "project": config.project,
        "zone": config.zone,
        "profile": config.profile,
        "spot": config.spot,
        "idle_timeout_minutes": config.idle_timeout_minutes,
        "files": digests,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _build_config(args) -> EphemeralGcpConfig:
    return EphemeralGcpConfig(
        project=args.project,
        region=args.region,
        zone=args.zone,
        name_prefix=args.name_prefix,
        profile=args.profile,
        spot=not args.on_demand,
        idle_timeout_minutes=args.idle_minutes,
        enable_track_b_v5=args.enable_track_b_v5,
        enable_qwen4_s2=args.enable_qwen4_s2,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "render", "wake", "sleep", "status"))
    parser.add_argument("--project", default="aurium-duplex-live-20261024")
    parser.add_argument("--region", default="europe-west4")
    parser.add_argument("--zone", default="europe-west4-b")
    parser.add_argument("--name-prefix", default="duplex-live")
    parser.add_argument("--profile", default="split", choices=sorted(_PROFILES))
    parser.add_argument("--on-demand", action="store_true")
    parser.add_argument("--idle-minutes", type=int, default=15)
    parser.add_argument("--enable-track-b-v5", action="store_true")
    parser.add_argument("--enable-qwen4-s2", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    config = _build_config(args)
    if args.action == "plan":
        print(
            json.dumps(
                {
                    "config": {
                        "project": config.project,
                        "region": config.region,
                        "zone": config.zone,
                        "profile": config.profile,
                        "spot": config.spot,
                        "idle_timeout_minutes": config.idle_timeout_minutes,
                        "s1_vm": config.s1_vm_name,
                        "speech_vm": config.speech_vm_name,
                    },
                    "estimated_hourly_usd": config.estimated_hourly_usd,
                    "create": create_vm_commands(config),
                    "wake": wake_commands(config),
                    "sleep": sleep_commands(config),
                    "status": status_command(config),
                },
                indent=2,
            )
        )
        return 0
    if args.action == "render":
        if not args.out:
            parser.error("render requires --out <directory>")
        print(json.dumps(render_bundle(config, args.out), indent=2))
        return 0

    cmds = (
        wake_commands(config)
        if args.action == "wake"
        else sleep_commands(config)
        if args.action == "sleep"
        else [status_command(config)]
    )
    for cmd in cmds:
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
