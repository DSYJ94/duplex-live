import asyncio
from hashlib import sha256
import json

import aiohttp
from aiohttp import web
import pytest


def test_ephemeral_gcp_config_validation_and_commands():
    from duplex_v2.gcp_ephemeral import (
        EphemeralGcpConfig,
        create_vm_commands,
        sleep_commands,
        status_command,
        wake_commands,
    )

    with pytest.raises(ValueError, match="does not belong to region"):
        EphemeralGcpConfig(region="europe-west2", zone="europe-west4-b")
    with pytest.raises(ValueError, match="Unsupported profile"):
        EphemeralGcpConfig(profile="invalid")
    with pytest.raises(ValueError, match="idle_timeout_minutes"):
        EphemeralGcpConfig(idle_timeout_minutes=2)

    spot_cfg = EphemeralGcpConfig(region="europe-west4", zone="europe-west4-b", profile="split", spot=True)
    cmds = create_vm_commands(spot_cfg)
    assert "--machine-type=a2-ultragpu-1g" in cmds["s1"]
    assert "--machine-type=g2-standard-8" in cmds["speech"]
    assert "--provisioning-model=SPOT" in cmds["s1"]
    assert "--instance-termination-action=STOP" in cmds["s1"]
    assert "--no-boot-disk-auto-delete" in cmds["s1"]
    assert spot_cfg.estimated_hourly_usd["idle_gpu_hourly_usd"] == 0.0

    od_cfg = EphemeralGcpConfig(region="europe-west2", zone="europe-west2-a", profile="large-track-b", spot=False)
    od_cmds = create_vm_commands(od_cfg)
    assert "--machine-type=a3-highgpu-2g" in od_cmds["s1"]
    assert "--provisioning-model=SPOT" not in od_cmds["s1"]

    wake = wake_commands(spot_cfg)
    sleep = sleep_commands(spot_cfg)
    assert wake[0][:4] == ["gcloud", "compute", "instances", "start"]
    assert sleep[0][:4] == ["gcloud", "compute", "instances", "stop"]
    assert "duplex-live-s1" in wake[0] and "duplex-live-speech" in wake[0]
    assert status_command(spot_cfg)[:4] == ["gcloud", "compute", "instances", "list"]


def test_idle_watchdog_evaluation_and_bundle_rendering(tmp_path):
    from duplex_v2.gcp_ephemeral import EphemeralGcpConfig, evaluate_idle_watchdog, render_bundle

    assert evaluate_idle_watchdog(1, 1000.0, 0.0, 2500.0) == (False, "active_rooms")
    assert evaluate_idle_watchdog(0, 100.0, 100.0, 400.0, startup_grace_s=600.0) == (False, "startup_grace")
    assert evaluate_idle_watchdog(0, 900.0, 0.0, 1200.0, idle_timeout_s=900.0) == (False, "recently_active")
    assert evaluate_idle_watchdog(0, 200.0, 0.0, 1200.0, idle_timeout_s=900.0, startup_grace_s=600.0) == (
        True,
        "idle_timeout_exceeded",
    )
    with pytest.raises(ValueError):
        evaluate_idle_watchdog(-1, 0.0, 0.0, 10.0)

    cfg = EphemeralGcpConfig()
    manifest = render_bundle(cfg, tmp_path)
    assert manifest["schema"] == "duplex-v2-gcp-ephemeral-bundle-v1"
    expected_files = {
        "duplex-idle-watchdog.py",
        "duplex-idle-watchdog.service",
        "duplex-idle-watchdog.timer",
        "duplex-gateway.service",
        "duplex-s1.service",
        "restore-milestone.sh",
        "commands.json",
    }
    assert set(manifest["files"]) == expected_files
    for name, digest in manifest["files"].items():
        path = tmp_path / name
        assert path.is_file()
        assert sha256(path.read_bytes()).hexdigest() == digest
    compile((tmp_path / "duplex-idle-watchdog.py").read_text(), "duplex-idle-watchdog.py", "exec")
    parsed_commands = json.loads((tmp_path / "commands.json").read_text())
    assert parsed_commands["profile"] == "split"

    m2_dir = tmp_path / "milestone2"
    m2_cfg = EphemeralGcpConfig(
        profile="large-track-b",
        enable_track_b_v5=True,
        enable_qwen4_s2=True,
    )
    m2_manifest = render_bundle(m2_cfg, m2_dir)
    assert "duplex-s2-qwen4.service" in m2_manifest["files"]
    gw_unit = (m2_dir / "duplex-gateway.service").read_text()
    assert "--track-b-residual-tts-model" in gw_unit
    assert "--track-b-talker-bridge" in gw_unit
    assert "--s2-model-label Qwen4-35B-A3B-FP8" in gw_unit
    assert "--s2-reasoning-budget 192" in gw_unit
    restore_sh = (m2_dir / "restore-milestone.sh").read_text()
    assert "track-b-v13/best_stage2_duplex_lora.pt" in restore_sh
    assert "track-b-s3v5-promo/talker_bridge.pt" in restore_sh


def test_live_healthz_tracks_active_rooms():
    from duplex_v2.live import application

    class SimpleFG:
        def ask_stream(self, _q):
            yield "ok"

    async def exercise():
        runner = web.AppRunner(application({"qwen": SimpleFG()}, "qwen"), access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"http://127.0.0.1:{port}/healthz") as resp:
                    assert resp.status == 200
                    assert await resp.json() == {"status": "ok", "active_rooms": 0}

                async with session.ws_connect(
                    f"http://127.0.0.1:{port}/ws",
                    headers={"Origin": f"http://127.0.0.1:{port}"},
                ) as ws:
                    await ws.receive_json()
                    async with session.get(f"http://127.0.0.1:{port}/healthz") as resp:
                        assert await resp.json() == {"status": "ok", "active_rooms": 1}

                async with session.get(f"http://127.0.0.1:{port}/healthz") as resp:
                    assert await resp.json() == {"status": "ok", "active_rooms": 0}
        finally:
            await runner.cleanup()

    asyncio.run(exercise())
