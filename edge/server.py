"""
AR-Nerve-Block-3D Edge Compute Server (FastAPI + WebSocket).
Streams high-frequency NavFramePacket + live 2D B-mode/Doppler slices to WebGL/WebXR clients.
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from adapters.mha_replay import RealMhaReplayAdapter
from safety.engine import NerveBlockSafetyEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
PRIOR_PATH = ROOT_DIR / "configs" / "priors" / "interscalene_brachial_plexus.yaml"
REAL_SAMPLES_DIR = ROOT_DIR / "data" / "real_samples"

app = FastAPI(title="AR-Nerve-Block-3D Edge Server", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = NerveBlockSafetyEngine(PRIOR_PATH)
engine.set_scenario("normal")

# Lazy-loaded real tracked .igs.mha adapters
_mha_adapters: dict[str, RealMhaReplayAdapter] = {}
_mha_files = {
    "real_mha_nwire": REAL_SAMPLES_DIR / "NwirePhantomFreehand.igs.mha",
    "real_mha_fcal": REAL_SAMPLES_DIR / "fCal_Test_Validation_3NWires.igs.mha",
}
active_source: str = "simulator"


def _get_mha_adapter(source_key: str) -> RealMhaReplayAdapter | None:
    path = _mha_files.get(source_key)
    if not path or not path.exists():
        return None
    if source_key not in _mha_adapters:
        _mha_adapters[source_key] = RealMhaReplayAdapter(path)
    return _mha_adapters[source_key]


def _encode_slice_rgba(sl: dict[str, Any], hard_veto_enabled: bool) -> dict[str, Any]:
    """Pack B-mode + Color Doppler into a compact base64 RGBA buffer for Three.js DataTexture & 2D HUD."""
    h, w = sl["height"], sl["width"]
    b = sl["bmode_u8"]
    dop = sl["doppler_u8"]
    ddir = sl["doppler_dir"]

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = b
    rgba[..., 1] = b
    rgba[..., 2] = b
    rgba[..., 3] = 255

    # Overlay Color Doppler (Red = arterial, Blue = venous)
    flow = dop > 80
    art = flow & (ddir >= 0)
    vein = flow & (ddir < 0)

    rgba[art, 0] = 255
    rgba[art, 1] = np.clip(dop[art].astype(np.int32) // 3, 20, 95).astype(np.uint8)
    rgba[art, 2] = 30

    rgba[vein, 0] = 35
    rgba[vein, 1] = 135
    rgba[vein, 2] = 255

    # Subtle yellow contour for AI-predicted nerve mask
    nerve_rim = (sl["ai_nerve_prob"] > 0.45) & (sl["ai_nerve_prob"] < 0.72)
    rgba[nerve_rim, 0] = 250
    rgba[nerve_rim, 1] = 215
    rgba[nerve_rim, 2] = 55

    # Highlight cross-modal conflict in magenta when Hard Veto is active
    if hard_veto_enabled:
        conflict = flow & (sl["ai_nerve_prob"] > 0.42)
        rgba[conflict, 0] = 255
        rgba[conflict, 1] = 25
        rgba[conflict, 2] = 185

    return {
        "width": w,
        "height": h,
        "rgba_b64": base64.b64encode(rgba.tobytes()).decode("ascii"),
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "scenario": engine.simulator.scenario, "hard_veto": engine.hard_veto_enabled}


@app.get("/api/scene")
def get_scene() -> dict[str, Any]:
    return engine.simulator.get_scene_geometry()


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    global active_source
    await websocket.accept()
    # Send initial geometry immediately on connect
    await websocket.send_json({"type": "scene", "payload": engine.simulator.get_scene_geometry()})

    async def reader() -> None:
        global active_source
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            cmd = msg.get("cmd")
            if cmd == "set_source":
                src = str(msg.get("source", "simulator"))
                if src == "simulator":
                    active_source = "simulator"
                    await websocket.send_json({"type": "scene", "payload": engine.simulator.get_scene_geometry()})
                elif src in _mha_files:
                    ad = _get_mha_adapter(src)
                    if ad is not None:
                        active_source = src
                        # Send empty synthetic primitives so user inspects pure real tracked ultrasound + 3D echo cloud
                        await websocket.send_json(
                            {
                                "type": "scene",
                                "payload": {
                                    "scenario": "normal",
                                    "roi_mm": {"x": [-35.0, 35.0], "y": [-40.0, 0.0], "z": [-35.0, 35.0]},
                                    "target_mm": [0.0, -16.0, 0.0],
                                    "primitives": [],
                                },
                            }
                        )
                        await websocket.send_json({"type": "voxels", "payload": ad.reconstruct_echo_cloud()})
            elif cmd == "toggle_mha_play":
                ad = _get_mha_adapter(active_source)
                if ad is not None:
                    ad.playing = not ad.playing
            elif cmd == "set_scenario":
                active_source = "simulator"
                geom = engine.set_scenario(msg["scenario"])
                await websocket.send_json({"type": "scene", "payload": geom})
            elif cmd == "set_hard_veto":
                engine.set_hard_veto(bool(msg["enabled"]))
            elif cmd == "set_probe":
                engine.set_probe(float(msg.get("z_mm", engine.probe_z_mm)), float(msg.get("tilt_deg", engine.probe_tilt_deg)))
            elif cmd == "set_needle":
                engine.set_needle(
                    insertion_mm=msg.get("insertion_mm"),
                    angle_deg=msg.get("angle_deg"),
                    yaw_deg=msg.get("yaw_deg"),
                    entry_z_mm=msg.get("entry_z_mm"),
                )
            elif cmd == "trigger_flash":
                engine.trigger_flash_artifact(1.8)
            elif cmd == "reset_scan":
                engine.reset_reconstruction()

    async def writer() -> None:
        tick = 0
        while True:
            if active_source != "simulator":
                ad = _get_mha_adapter(active_source)
                if ad is not None:
                    fr = ad.get_frame()
                    engine.set_probe(float(fr.probe_pos_mm[2]), float(fr.probe_tilt_deg))
                    packet, _ = engine.step()
                    packet["ood_state"]["mode"] = "NORMAL"
                    packet["ood_state"]["message"] = (
                        f"【真实 6DoF 追踪超声回放】{ad.path.name} · 帧 {fr.index + 1}/{len(ad.frames)} · "
                        f"真实探头位姿 Z={fr.probe_pos_mm[2]:.1f}mm / Tilt={fr.probe_tilt_deg:.1f}°"
                    )
                    slice_img = ad.encode_frame_rgba(fr)
                    await websocket.send_json({"type": "frame", "packet": packet, "slice": slice_img})
                    if tick % 12 == 0:
                        await websocket.send_json({"type": "voxels", "payload": ad.reconstruct_echo_cloud()})
                    tick += 1
                    await asyncio.sleep(0.065)  # ~15 Hz real clinical playback cadence
                    continue

            packet, sl = engine.step()
            slice_img = _encode_slice_rgba(sl, engine.hard_veto_enabled)
            await websocket.send_json(
                {
                    "type": "frame",
                    "packet": packet,
                    "slice": slice_img,
                }
            )
            if tick % 8 == 0:  # ~2.5 Hz low-frequency incremental 3D voxel channel
                await websocket.send_json(
                    {
                        "type": "voxels",
                        "payload": engine.get_reconstructed_voxels(),
                    }
                )
            tick += 1
            await asyncio.sleep(0.05)  # 20 Hz smooth stream

    read_task = asyncio.create_task(reader())
    write_task = asyncio.create_task(writer())
    try:
        done, pending = await asyncio.wait(
            {read_task, write_task}, return_when=asyncio.FIRST_EXCEPTION
        )
        for task in pending:
            task.cancel()
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, WebSocketDisconnect):
                raise exc
    except WebSocketDisconnect:
        read_task.cancel()
        write_task.cancel()
