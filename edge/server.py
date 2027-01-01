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

from safety.engine import NerveBlockSafetyEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
PRIOR_PATH = ROOT_DIR / "configs" / "priors" / "interscalene_brachial_plexus.yaml"

app = FastAPI(title="AR-Nerve-Block-3D Edge Server", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = NerveBlockSafetyEngine(PRIOR_PATH)
engine.set_scenario("normal")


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
    await websocket.accept()
    # Send initial geometry immediately on connect
    await websocket.send_json({"type": "scene", "payload": engine.simulator.get_scene_geometry()})

    async def reader() -> None:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            cmd = msg.get("cmd")
            if cmd == "set_scenario":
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
