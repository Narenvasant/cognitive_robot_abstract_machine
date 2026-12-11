"""
Builds the demo video: the Isaac Sim frames of a replayed pour with a caption bar, then
an end card with the failure diagnosis and the causal graph rendered by Graphviz.

usage: compose_video.py <frames dir> <run json> <recording.npz> <output.mp4>
"""
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FRAMES, RUN, RECORDING, OUTPUT = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), np.load(sys.argv[3], allow_pickle=True), Path(sys.argv[4])
import os

SCALE = 1.5 if os.environ.get("FULL_HD") else 1.0
FPS, WIDTH, HEIGHT, BAR = 30, int(1280 * SCALE), int(720 * SCALE), int(120 * SCALE)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", int(24 * SCALE))
small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", int(19 * SCALE))
times = RECORDING["time"]
names = [str(n) for n in RECORDING["body_names"]]
cup, palm = names.index("cup"), names.index("hand_palm_link")
distance = np.linalg.norm(RECORDING["body_position"][:, cup] - RECORDING["body_position"][:, palm], axis=1)
lost_at = next((times[i] for i in range(len(times)) if distance[i] > 0.15 and np.min(distance[:i] if i else [1]) < 0.12), None)
failed = RUN["error"] is not None


HOW = "Robot and grasp: CRAM plan with MuJoCo physics  ·  Water: Isaac Sim PhysX fluid on the recorded cup motion"


def caption(t):
    if failed and lost_at is not None and t >= lost_at:
        return "The cup slips out of the wet gripper during the pour", HOW
    if distance[np.searchsorted(times, t).clip(0, len(times) - 1)] < 0.12:
        return "HSR carries the cup of water to the bowl and pours", HOW
    return "HSR drives to the counter and grasps the cup of water", HOW


def with_bar(image, title, line):
    canvas = Image.new("RGB", (WIDTH, HEIGHT + BAR), (25, 28, 34))
    canvas.paste(image.resize((WIDTH, HEIGHT)), (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((int(24 * SCALE), HEIGHT + int(22 * SCALE)), title, font=font, fill=(255, 255, 255))
    draw.text((int(24 * SCALE), HEIGHT + int(66 * SCALE)), line, font=small, fill=(190, 200, 215))
    return canvas


def graph_image():
    """The Mermaid flowchart of the run, redrawn with Graphviz."""
    mermaid = RUN.get("mermaid") or ""
    if not mermaid:
        return None
    dot = ["digraph G { rankdir=LR; bgcolor=white; node [fontname=DejaVuSans fontsize=12 style=filled fillcolor=\"#eef3fb\" shape=box]; edge [fontname=DejaVuSans fontsize=10];"]
    for line in mermaid.splitlines()[1:]:
        line = line.strip()
        node = re.match(r'(n\d+)[\[\(\{]+"(.*)"[\]\)\}]+$', line)
        edge = re.match(r"(n\d+) (?:-- (.*?) -->|-\. (.*?) \.->|-->) (n\d+)", line)
        if node:
            label = "\\n".join(textwrap.wrap(node.group(2), 40))
            color = "#fde2e1" if node.group(2).startswith("Failure") else "#eef3fb"
            dot.append(f'{node.group(1)} [label="{label}" fillcolor="{color}"];')
        elif edge:
            label = edge.group(2) or edge.group(3) or ""
            style = "dashed" if edge.group(3) else "solid"
            dot.append(f'{edge.group(1)} -> {edge.group(4)} [label="{label}" style={style}];')
    dot.append("}")
    png = OUTPUT.with_suffix(".graph.png")
    subprocess.run(["dot", "-Tpng", "-Gdpi=150", "-o", str(png)], input="\n".join(dot), text=True, check=True)
    return Image.open(png).convert("RGB")


def end_card():
    canvas = Image.new("RGB", (WIDTH, HEIGHT + BAR), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((int(24 * SCALE), int(18 * SCALE)), "Failure diagnosis", font=font, fill=(20, 20, 20))
    y = int(62 * SCALE)
    for line in (RUN["diagnoses"][0] if RUN["diagnoses"] else "no failure").splitlines()[:9]:
        for part in textwrap.wrap(line, 110, subsequent_indent="        ")[:2]:
            draw.text((int(24 * SCALE), y), part, font=small, fill=(40, 40, 40))
            y += int(27 * SCALE)
    graph = graph_image()
    if graph is not None:
        room = (WIDTH - 48, HEIGHT + BAR - y - 20)
        graph.thumbnail(room)
        canvas.paste(graph, (24, y + 10))
    return canvas


frames = sorted(FRAMES.glob("rgb_*.png"))
writer = imageio_ffmpeg.write_frames(str(OUTPUT), (WIDTH, HEIGHT + BAR), fps=FPS, codec="libx264", quality=8, macro_block_size=8)
writer.send(None)
for index, path in enumerate(frames):
    t = times[0] + index / FPS
    writer.send(np.asarray(with_bar(Image.open(path).convert("RGB"), *caption(t))).tobytes())
if failed:
    card = np.asarray(end_card()).tobytes()
    for _ in range(FPS * 8):
        writer.send(card)
writer.close()
print("VIDEO", OUTPUT, len(frames), "frames, lost at", lost_at)
