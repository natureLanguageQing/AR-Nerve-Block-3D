#!/usr/bin/env python3
"""
Builds the 1080p narrated explainer video & 16:9 custom cover for AR-Nerve-Block-3D v0.2.0-alpha.
Uses real live screenshots captured from https://naturelanguageqing.github.io/AR-Nerve-Block-3D/,
edge-tts Chinese neural voiceover (zh-CN-YunxiNeural), Pillow 1080p HUD overlays/subtitles,
and FFmpeg smooth Ken Burns motion + crossfade transitions.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import edge_tts
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_DIR = Path("/Users/yanguangqing/.gemini/antigravity/scratch/AR-Nerve-Block-3D/docs/video")
TMP_DIR = Path("/Users/yanguangqing/.gemini/antigravity/brain/a8448813-30f3-4e8b-ac37-81b717f311ca/scratch/v02_video")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

SHOTS = {
    "s1": Path("/Users/yanguangqing/.gemini/antigravity/brain/a8448813-30f3-4e8b-ac37-81b717f311ca/browser_evidence/5c885522-33ce-4517-ad6a-1c65db55cfa2/final_step_4.png"),
    "s2": Path("/Users/yanguangqing/.gemini/antigravity/brain/a8448813-30f3-4e8b-ac37-81b717f311ca/browser_evidence/06bfffcc-4a0e-4db4-9924-05db1cc6e43a/final_step_6.png"),
    "s3": Path("/Users/yanguangqing/.gemini/antigravity/brain/a8448813-30f3-4e8b-ac37-81b717f311ca/browser_evidence/c8afbb7c-3752-4d6e-994d-3ba4e65be33a/final_step_4.png"),
    "s4": Path("/Users/yanguangqing/.gemini/antigravity/brain/a8448813-30f3-4e8b-ac37-81b717f311ca/browser_evidence/ad0d1405-0b58-4726-aa27-53bb74723628/final_step_4.png"),
}

VOICE = "zh-CN-YunxiNeural"
W, H = 1920, 1080


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ]
        if bold
        else [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=1 if (bold and path.endswith("PingFang.ttc")) else 0)
            except Exception:
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


SCENES = [
    {
        "id": "01_intro",
        "kind": "title",
        "badge": "OPEN SOURCE RELEASE · v0.2.0-alpha",
        "title": "AR-Nerve-Block-3D v0.2 临床沉浸升级",
        "subtitle": "2D 超声针体强回声 · EKF 细针弯曲与置信锥 · 双医生 6DoF 同屏同步",
        "pills": ["免本地安装 · GitHub Pages 直达", "彩色多普勒 Hard Veto + 拓扑 OOD", "真实 6DoF 超声回放"],
        "narration": "开源三维超声神经阻滞导航系统 AR Nerve Block 3D 迎来 v0.2 重磅升级！现在无需本地配置环境，打开公网网页即可直接体验三大临床级沉浸特性。",
        "caption": "AR-Nerve-Block-3D v0.2 正式上线：免本地部署，三大临床级沉浸特性全链路开源",
    },
    {
        "id": "02_needle_echo",
        "kind": "shot",
        "shot": "s1",
        "chapter": "升级 01 / 04 · 2D 超声实时针体强回声 + OOD 防呆",
        "callout": "右侧 2D 超声同步呈现青白色针体亮线与彗尾伪影，精准叠加品红物理-AI冲突区",
        "zoom": "right",
        "narration": "第一项升级，2D 超声实时针体强回声成像。进针时，右侧 B-mode 监视器会同步呈现青白色高回声针体亮线、高亮斜面与彗尾伪影；一旦遭遇血管穿行神经干，多普勒硬约束立即锁定路径并触发毫米级防误扎红灯。",
        "caption": "升级 1：2D 超声实时针体强回声与彗尾伪影 + 多普勒 Hard Veto 锁定穿行变异",
    },
    {
        "id": "03_ekf_cone",
        "kind": "shot",
        "shot": "s2",
        "chapter": "升级 02 / 04 · EKF 细针弯曲补偿 + 3D 置信度包络锥",
        "callout": "俯角 > 45° 自动切入 6DoF_FALLBACK，3D 针尖展开琥珀色置信度包络锥",
        "zoom": "center",
        "narration": "第二项升级，EKF 细针弯曲补偿与 3D 置信度包络锥。针对细针刺入筋膜后的弯曲残差，系统实时补偿针尖位置；当进针角度大于四十五度导致声波衰减时，自动切换为外部 6DoF 接管，并在针尖展开琥珀色置信锥提示精度边界。",
        "caption": "升级 2：EKF 细针弯曲补偿（1.36 mm）+ 陡峭进针 6DoF_FALLBACK 琥珀色置信锥",
    },
    {
        "id": "04_dual_sync",
        "kind": "shot",
        "shot": "s3",
        "chapter": "升级 03 / 04 · 主刀 / 对侧助手双医生 6DoF 同屏同步",
        "callout": "一键开启双视口同步渲染：左侧主刀 6DoF，右侧对侧助手/带教实时镜像对齐",
        "zoom": "wide",
        "narration": "第三项升级，双医生 6DoF 同屏同步。点击底部按钮即可开启主刀与对侧助手双视角分屏渲染，双方锚定在同一床旁世界坐标系下，不同站位都能无错位直视靶区神经血管与穿刺轨迹。",
        "caption": "升级 3：主刀 + 对侧助手双 6DoF 视角同屏实时同步，共享 WorldAnchor 坐标系",
    },
    {
        "id": "05_real_data",
        "kind": "shot",
        "shot": "s4",
        "chapter": "升级 04 / 04 · 云端纯浏览器引擎 + 真实 6DoF 超声回放",
        "callout": "内置 PlusLibData 真实 6DoF 追踪超声回放，并支持导入本地 PNG / MP4 实时剥离多普勒",
        "zoom": "center",
        "narration": "同时，v0.2 已完整部署至 GitHub Pages。零后端即可在浏览器内流畅回放 PlusLibData 真实 6DoF 追踪超声与 3D 重建点云，也支持直接导入本地脱敏超声视频，本地实时剥离彩色多普勒，全程数据不上云。",
        "caption": "升级 4：GitHub Pages 纯浏览器零后端运行，支持真实 6DoF 超声回放与本地视频导入",
    },
    {
        "id": "06_outro",
        "kind": "outro",
        "badge": "APACHE-2.0 & CERN-OHL-S · 欢迎共建",
        "title": "立即在线体验 · 一起共建开源医疗 XR",
        "subtitle": "公网直达：naturelanguageqing.github.io/AR-Nerve-Block-3D",
        "pills": ["GitHub: natureLanguageQing/AR-Nerve-Block-3D", "仅限科研与体模仿真验证", "欢迎医学影像 / CV / XR / 麻醉医生 PR"],
        "narration": "项目已按 Apache 2.0 协议在 GitHub 全面开源，欢迎医学影像、计算机视觉、XR 开发者和临床麻醉医生打开链接在线体验，并加入我们一起共建！",
        "caption": "GitHub 开源地址：natureLanguageQing/AR-Nerve-Block-3D · 欢迎 Star 与共建",
    },
]


async def synth_all_audio() -> dict[str, tuple[Path, float]]:
    results: dict[str, tuple[Path, float]] = {}
    for sc in SCENES:
        mp3_path = TMP_DIR / f"{sc['id']}.mp3"
        comm = edge_tts.Communicate(sc["narration"], VOICE, rate="+6%")
        await comm.save(str(mp3_path))
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(mp3_path),
            ],
            text=True,
        ).strip()
        dur = float(probe)
        results[sc["id"]] = (mp3_path, dur)
        print(f"[TTS] {sc['id']}: {dur:.2f}s")
    return results


def draw_gradient_bg(w: int, h: int) -> Image.Image:
    base = Image.new("RGB", (w, h), (7, 12, 20))
    draw = ImageDraw.Draw(base)
    for y in range(h):
        r = int(7 + 10 * (y / h))
        g = int(14 + 18 * (y / h))
        b = int(26 + 24 * (y / h))
        draw.line([(0, y), (w, y)], fill=(r, g, b))
    # Subtle clinical tech grid
    for x in range(0, w, 64):
        draw.line([(x, 0), (x, h)], fill=(22, 42, 68), width=1)
    for y in range(0, h, 64):
        draw.line([(0, y), (w, y)], fill=(22, 42, 68), width=1)
    return base


def draw_rounded_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int] | None = None,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def render_card_image(sc: dict, out_path: Path) -> None:
    bg = draw_gradient_bg(W, H).convert("RGBA")
    # Blend a subtle blurred preview of Dual-Surgeon Split screenshot in background
    preview = Image.open(SHOTS["s3"]).convert("RGBA").resize((W, H), Image.Resampling.LANCZOS)
    preview = preview.filter(ImageFilter.GaussianBlur(radius=14))
    preview.putalpha(55)
    bg = Image.alpha_composite(bg, preview)

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    f_badge = load_font(28, bold=True)
    f_title = load_font(74, bold=True)
    f_sub = load_font(36, bold=False)
    f_pill = load_font(28, bold=True)
    f_cap = load_font(30, bold=False)

    # Badge
    bw = int(d.textlength(sc["badge"], font=f_badge)) + 56
    bx0 = (W - bw) // 2
    draw_rounded_box(d, (bx0, 210, bx0 + bw, 268), 28, (56, 189, 248, 45), (56, 189, 248, 210), 2)
    d.text((W // 2, 239), sc["badge"], font=f_badge, fill=(125, 211, 252, 255), anchor="mm")

    # Main title
    d.text((W // 2, 375), sc["title"], font=f_title, fill=(248, 250, 252, 255), anchor="mm")

    # Subtitle
    d.text((W // 2, 470), sc["subtitle"], font=f_sub, fill=(148, 197, 255, 255), anchor="mm")

    # Feature pills
    pill_y = 585
    pills = sc["pills"]
    widths = [int(d.textlength(p, font=f_pill)) + 56 for p in pills]
    total_w = sum(widths) + 28 * (len(pills) - 1)
    cx = (W - total_w) // 2
    for p, pw in zip(pills, widths):
        draw_rounded_box(d, (cx, pill_y, cx + pw, pill_y + 66), 16, (15, 28, 48, 220), (56, 189, 248, 160), 2)
        d.text((cx + pw // 2, pill_y + 33), p, font=f_pill, fill=(226, 238, 251, 255), anchor="mm")
        cx += pw + 28

    # Bottom subtitle bar
    draw_rounded_box(d, (160, H - 120, W - 160, H - 46), 14, (7, 12, 20, 215), (56, 189, 248, 120), 2)
    d.text((W // 2, H - 83), sc["caption"], font=f_cap, fill=(241, 245, 249, 255), anchor="mm")

    final = Image.alpha_composite(bg, overlay).convert("RGB")
    final.save(out_path, quality=95)


def render_shot_base_and_overlay(sc: dict, shot_out: Path, ov_out: Path) -> None:
    # Resize screenshot cleanly to 1920x1080 preserving full frame
    img = Image.open(SHOTS[sc["shot"]]).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    img.save(shot_out, quality=95)

    # Transparent 1920x1080 HUD overlay (chapter pill top-center + callout + bottom subtitle bar)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    f_chap = load_font(30, bold=True)
    f_call = load_font(26, bold=False)
    f_cap = load_font(32, bold=True)

    # Top floating chapter banner
    cw = int(d.textlength(sc["chapter"], font=f_chap)) + 64
    cx0 = (W - cw) // 2
    draw_rounded_box(d, (cx0, 20, cx0 + cw, 78), 26, (8, 15, 28, 230), (56, 189, 248, 230), 2)
    d.text((W // 2, 49), sc["chapter"], font=f_chap, fill=(186, 230, 253, 255), anchor="mm")

    # Callout strip just above subtitle
    call_w = int(d.textlength(sc["callout"], font=f_call)) + 56
    call_x0 = (W - call_w) // 2
    draw_rounded_box(d, (call_x0, H - 178, call_x0 + call_w, H - 130), 12, (14, 26, 46, 225), (245, 158, 11, 210), 2)
    d.text((W // 2, H - 154), sc["callout"], font=f_call, fill=(254, 240, 138, 255), anchor="mm")

    # Bottom burned-in subtitle bar
    draw_rounded_box(d, (120, H - 114, W - 120, H - 42), 14, (6, 10, 18, 235), (56, 189, 248, 170), 2)
    d.text((W // 2, H - 78), sc["caption"], font=f_cap, fill=(255, 255, 255, 255), anchor="mm")

    ov.save(ov_out)


def render_cover_16x9(cover_path: Path) -> None:
    """Renders a crisp 1920x1080 custom cover for Bilibili / YouTube / GitHub."""
    bg = Image.open(SHOTS["s3"]).convert("RGBA").resize((W, H), Image.Resampling.LANCZOS)
    # Dark vignette at bottom & left for high-contrast typography
    grad = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for y in range(H):
        alpha = int(215 * max(0.0, (y - 380) / (H - 380)))
        gd.line([(0, y), (W, y)], fill=(5, 10, 20, alpha))
    bg = Image.alpha_composite(bg, grad)

    d = ImageDraw.Draw(bg)
    f_tag = load_font(34, bold=True)
    f_big = load_font(96, bold=True)
    f_sub = load_font(44, bold=True)

    draw_rounded_box(d, (88, 560, 620, 626), 14, (239, 68, 68, 235), (254, 202, 202, 255), 2)
    d.text((354, 593), "开源免费 · 打开网页即用 v0.2", font=f_tag, fill=(255, 255, 255, 255), anchor="mm")

    d.text((88, 668), "AR 眼镜 3D 神经阻滞导航", font=f_big, fill=(255, 255, 255, 255))
    d.text((88, 795), "2D 针体强回声 · EKF 置信锥 · 双医生 6DoF 同屏同步", font=f_sub, fill=(125, 211, 252, 255))
    d.text((88, 875), "GitHub: natureLanguageQing/AR-Nerve-Block-3D", font=f_tag, fill=(250, 204, 21, 255))

    bg.convert("RGB").save(cover_path, quality=95)
    print(f"[COVER] Saved {cover_path}")


def build_clip(sc: dict, audio_path: Path, audio_dur: float, out_mp4: Path) -> None:
    dur = audio_dur + 0.65
    fps = 30
    frames = int(round(dur * fps))

    if sc["kind"] in ("title", "outro"):
        img_path = TMP_DIR / f"{sc['id']}.png"
        render_card_image(sc, img_path)
        cmd = [
            "ffmpeg", "-y",
            "-loop", "1", "-i", str(img_path),
            "-i", str(audio_path),
            "-filter_complex",
            f"[0:v]zoompan=z='min(zoom+0.0005,1.06)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={W}x{H}:fps={fps},fade=t=in:st=0:d=0.4,fade=t=out:st={dur-0.4:.2f}:d=0.4[v];[1:a]adelay=200|200,apad=pad_dur=0.5[a]",
            "-map", "[v]", "-map", "[a]",
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            str(out_mp4),
        ]
    else:
        shot_path = TMP_DIR / f"{sc['id']}_shot.png"
        ov_path = TMP_DIR / f"{sc['id']}_ov.png"
        render_shot_base_and_overlay(sc, shot_path, ov_path)

        zoom_mode = sc.get("zoom", "center")
        if zoom_mode == "right":
            # Gentle zoom focusing slightly toward right-side 2D B-mode monitor & 3D needle
            zp = f"zoompan=z='min(zoom+0.0006,1.10)':x='iw*0.58-(iw/zoom/2)':y='ih*0.48-(ih/zoom/2)':d={frames}:s={W}x{H}:fps={fps}"
        elif zoom_mode == "wide":
            zp = f"zoompan=z='min(zoom+0.00035,1.05)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={W}x{H}:fps={fps}"
        else:
            zp = f"zoompan=z='min(zoom+0.00055,1.09)':x='iw*0.52-(iw/zoom/2)':y='ih*0.48-(ih/zoom/2)':d={frames}:s={W}x{H}:fps={fps}"

        cmd = [
            "ffmpeg", "-y",
            "-loop", "1", "-i", str(shot_path),
            "-loop", "1", "-i", str(ov_path),
            "-i", str(audio_path),
            "-filter_complex",
            f"[0:v]{zp}[bg];[bg][1:v]overlay=0:0,fade=t=in:st=0:d=0.35,fade=t=out:st={dur-0.35:.2f}:d=0.35[v];[2:a]adelay=200|200,apad=pad_dur=0.5[a]",
            "-map", "[v]", "-map", "[a]",
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            str(out_mp4),
        ]

    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[CLIP] Built {out_mp4.name} ({dur:.2f}s)")


def main() -> None:
    audio_map = asyncio.run(synth_all_audio())
    clip_paths: list[Path] = []
    for sc in SCENES:
        mp3_path, dur = audio_map[sc["id"]]
        clip_mp4 = TMP_DIR / f"{sc['id']}.mp4"
        build_clip(sc, mp3_path, dur, clip_mp4)
        clip_paths.append(clip_mp4)

    concat_list = TMP_DIR / "concat.txt"
    concat_list.write_text("\n".join(f"file '{p}'" for p in clip_paths) + "\n", encoding="utf-8")

    final_mp4 = OUT_DIR / "AR-Nerve-Block-3D_v0.2_demo.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy", "-movflags", "+faststart",
            str(final_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    render_cover_16x9(OUT_DIR / "cover_16x9.png")

    info = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration,size",
            "-of", "json", str(final_mp4),
        ],
        text=True,
    )
    meta = json.loads(info)["format"]
    print(
        f"[DONE] {final_mp4} -> duration={float(meta['duration']):.2f}s, "
        f"size={int(meta['size']) / (1024 * 1024):.2f} MB"
    )


if __name__ == "__main__":
    main()
