"""Compose the course demo video (1280x720, 30 fps) from an edit list of cards and rendered episodes."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
FONTS = Path(__import__("matplotlib").get_data_path()) / "fonts/ttf"
BG, INK, MUTED = (255, 255, 255), (17, 17, 17), (90, 90, 90)
BLUE, VIOLET = (29, 78, 216), (124, 58, 237)
SKILL = dict(idle=(100, 116, 139), navigate=(59, 130, 246), open=(245, 158, 11), recover=(239, 68, 68),
             finish=(34, 197, 94))


def font(size, bold=False):
    return ImageFont.truetype(str(FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def wrap(draw, text, face, width):
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            trial = (line + " " + word).strip()
            if draw.textlength(trial, font=face) <= width or not line:
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def panel(draw, box, fill=(255, 255, 255, 228), radius=12):
    draw.rounded_rectangle(box, radius=radius, fill=fill)


def card(spec):
    image = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(image, "RGBA")
    kind = spec["card"]
    if kind == "title":
        lines = wrap(d, spec["title"], font(50, True), 1040)
        y = (H - (len(lines) * 64 + 150)) // 2 + 32
        for line in lines:
            d.text((W // 2, y), line, font=font(50, True), fill=INK, anchor="mm")
            y += 64
        d.line((W // 2 - 60, y + 8, W // 2 + 60, y + 8), fill=(200, 200, 200), width=2)
        d.text((W // 2, y + 56), spec["author"], font=font(32, True), fill=INK, anchor="mm")
        if spec.get("course"):
            d.text((W // 2, y + 102), spec["course"], font=font(24), fill=MUTED, anchor="mm")
    elif kind == "bullets":
        d.text((80, 80), spec["title"], font=font(42, True), fill=INK)
        y = 175
        for bullet in spec["bullets"]:
            lines = wrap(d, bullet, font(30), 1040)
            d.ellipse((86, y + 12, 98, y + 24), fill=INK)
            for line in lines:
                d.text((120, y), line, font=font(30), fill=INK)
                y += 42
            y += 22
        if spec.get("footer"):
            d.text((80, H - 70), spec["footer"], font=font(22), fill=MUTED)
    elif kind == "diagram":
        diagram(d, spec)
    return np.asarray(image)


def box(d, xy, title, body, color, title_size=26, body_size=20):
    x0, y0, x1, y1 = xy
    d.rounded_rectangle(xy, radius=14, fill=BG, outline=color, width=3)
    d.text(((x0 + x1) // 2, y0 + 30), title, font=font(title_size, True), fill=INK, anchor="mm")
    lines = wrap(d, body, font(body_size), x1 - x0 - 30)
    while body_size > 14 and y0 + 58 + (len(lines) - 1) * (body_size + 6) + body_size // 2 > y1 - 6:
        body_size -= 1  # shrink rather than spill outside the box
        lines = wrap(d, body, font(body_size), x1 - x0 - 30)
    y = y0 + 58
    for line in lines:
        d.text(((x0 + x1) // 2, y), line, font=font(body_size), fill=MUTED, anchor="mm")
        y += body_size + 6


def arrow(d, start, end, color=MUTED):
    d.line([start, end], fill=color, width=4)
    (x0, y0), (x1, y1) = start, end
    v = np.array([x1 - x0, y1 - y0], float)
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    tip = np.array([x1, y1])
    d.polygon([tuple(tip), tuple(tip - 16 * v + 8 * n), tuple(tip - 16 * v - 8 * n)], fill=color)


def diagram(d, spec):
    d.text((60, 42), spec["title"], font=font(35, True), fill=INK)
    box(d, (40, 190, 310, 510), "Observations",
        "instruction\nhead camera, last 6 s\nwrist cameras\njoint states\ncurrent + past skills\ntime in skill",
        BLUE)
    box(d, (380, 230, 700, 470), "Qwen3.5-4B",
        "fine-tuned with LoRA. Every 0.5 s: continue, or switch skill. A switch needs ≥ 90% confidence twice in a row.",
        VIOLET, title_size=30)
    arrow(d, (300, 350), (378, 350))
    skills = [("navigate", "Navigate", "A* with simulator map; auto-Open on arrival"),
              ("open", "Open", "pretrained MolmoBot policy (not retrained)"),
              ("recover", "Recover", "scripted: release, back off, arms home"),
              ("finish", "Finish", "door verified open → end task"),
              ("idle", "Stop", "give up after 2 failed recoveries")]
    for i, (key, title, body) in enumerate(skills):
        y = 100 + i * 88
        box(d, (800, y, 1230, y + 78), title, body, SKILL[key], title_size=24, body_size=19)
        arrow(d, (700, 350), (798, y + 39), SKILL[key])
    y = 556
    for line in wrap(d, spec["note"], font(24), 1160):
        d.text((60, y), line, font=font(24), fill=INK)
        y += 34
    for line in wrap(d, spec["footer"], font(20), 1160):
        d.text((60, y + 16), line, font=font(20), fill=MUTED)
        y += 28


class Episode:
    def __init__(self, spec):
        import imageio_ffmpeg
        root = Path(spec["episode"])
        self.truth = [json.loads(l) for l in (root / "privileged/truth.jsonl").read_text().splitlines()]
        self.frames = list(self._read(imageio_ffmpeg, spec["states"], None))
        self.head = list(self._read(imageio_ffmpeg, str(root / "steps/head_camera.mp4"), (320, 180)))
        if len(self.frames) != len(self.truth):
            raise ValueError(f"{len(self.frames)} rendered frames for {len(self.truth)} states")
        events = [json.loads(l) for l in (root / "events.jsonl").read_text().splitlines()]
        self.skills = [t["skill"] for t in self.truth]
        self.spec = spec

    @staticmethod
    def _read(ffmpeg, path, size):
        reader = ffmpeg.read_frames(path)
        meta = reader.__next__()
        w, h = meta["size"]
        for raw in reader:
            frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            yield np.asarray(Image.fromarray(frame).resize(size, Image.BILINEAR)) if size else frame

    def plan(self):
        """(state, segment) pairs at 30 fps; a freeze holds one state."""
        out = []
        for seg in self.spec["segments"]:
            if "freeze" in seg:
                out += [(seg["freeze"], seg)] * int(seg["seconds"] * FPS)
            else:
                count = int(round((seg["to"] - seg["from"]) / 10 / seg["speed"] * FPS))
                out += [(min(int(round(seg["from"] + k * seg["speed"] * 10 / FPS)), len(self.frames) - 1), seg)
                        for k in range(count)]
        return out

    def draw(self, state, seg, tick):
        """Broadcast layout: a slim top bar, the robot camera inset, and one lower third."""
        paused = "freeze" in seg
        frame = self.frames[state]
        if paused:  # dim slightly so the decision reads as a pause
            frame = (frame.astype(np.float32) * .82).astype(np.uint8)
        image = Image.fromarray(frame).convert("RGBA")
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        # top bar: run label, render note, speed
        d.rectangle((0, 0, W, 46), fill=(255, 255, 255, 238))
        d.text((24, 23), self.spec["label"], font=font(20, True), fill=INK, anchor="lm")
        speed = "paused · decision" if paused else f"{seg['speed']:g}× speed"
        face = font(16, True)
        pill = d.textlength(speed, font=face) + 28
        d.rounded_rectangle((W - 24 - pill, 10, W - 24, 36), radius=13, fill=(17, 17, 17) if paused else (232, 232, 232))
        d.text((W - 24 - pill / 2, 23), speed, font=face, fill="white" if paused else INK, anchor="mm")
        if self.spec.get("note"):
            d.text((W - 40 - pill, 23), self.spec["note"], font=font(14), fill=MUTED, anchor="rm")
        # robot camera inset with its label inside the bottom edge
        x0, y0, iw, ih = W - 24 - 320, 58, 320, 180
        d.rounded_rectangle((x0 - 3, y0 - 3, x0 + iw + 3, y0 + ih + 3), radius=6, fill=(255, 255, 255, 255))
        # decision callout under the top bar
        if seg.get("tag"):
            color = SKILL.get(seg.get("tag_skill", ""), VIOLET)
            face = font(30, True)
            width = d.textlength(seg["tag"], font=face) + 56
            cx = (W - 360) / 2 + 10
            d.rounded_rectangle((cx - width / 2, 62, cx + width / 2, 112), radius=25, fill=color + (245,))
            d.text((cx, 87), seg["tag"], font=face, fill="white", anchor="mm")
        # lower third: skill chip, caption, door meter, then the skill timeline
        top = H - 118
        d.rectangle((0, top, W, H), fill=(255, 255, 255, 240))
        skill = "finish" if seg.get("finish") else self.skills[state]
        d.rounded_rectangle((24, top + 14, 196, top + 54), radius=20, fill=SKILL.get(skill, SKILL["idle"]))
        d.text((110, top + 34), skill.upper() + (" ✓" if skill == "finish" else ""), font=font(19, True), fill="white",
               anchor="mm")
        size = 24
        lines = wrap(d, seg["caption"], font(size, True), 820)
        while len(lines) > 2 and size > 18:
            size -= 1
            lines = wrap(d, seg["caption"], font(size, True), 820)
        y = top + 34 - (len(lines) - 1) * (size + 6) / 2
        for line in lines:
            d.text((216, y), line, font=font(size, True), fill=INK, anchor="lm")
            y += size + 6
        opened = min(self.truth[state]["opening_fraction"], 1.0)
        d.text((W - 196, top + 34), "door", font=font(15), fill=MUTED, anchor="lm")
        d.rounded_rectangle((W - 150, top + 28, W - 76, top + 40), radius=6, fill=(225, 225, 225))
        if opened > .01:
            d.rounded_rectangle((W - 150, top + 28, W - 150 + int(74 * opened), top + 40), radius=6, fill=SKILL["finish"])
        d.text((W - 24, top + 34), f"{100 * opened:.0f}%", font=font(16, True), fill=INK, anchor="rm")
        n, x1, x2, ty = len(self.skills), 24, W - 24, top + 74
        for i in range(0, n, 2):
            a = int(x1 + (x2 - x1) * i / n)
            d.rectangle((a, ty, int(x1 + (x2 - x1) * min(i + 2, n) / n) + 1, ty + 8), fill=SKILL.get(self.skills[i]))
        px = int(x1 + (x2 - x1) * state / n)
        d.rounded_rectangle((px - 2, ty - 6, px + 2, ty + 14), radius=2, fill=INK)
        lx = x1
        for key in ("navigate", "open", "recover"):
            d.ellipse((lx, ty + 22, lx + 10, ty + 32), fill=SKILL[key])
            d.text((lx + 16, ty + 27), key, font=font(13), fill=MUTED, anchor="lm")
            lx += 28 + d.textlength(key, font=font(13)) + 20
        image.alpha_composite(layer)
        head = self.head[min(state, len(self.head) - 1)]
        if paused:
            head = (head.astype(np.float32) * .82).astype(np.uint8)
        image.paste(Image.fromarray(head), (x0, y0))
        label = Image.new("RGBA", (iw, 24), (0, 0, 0, 150))
        ImageDraw.Draw(label).text((iw / 2, 12), "robot camera · Qwen's input", font=font(13, True), fill="white",
                                   anchor="mm")
        image.alpha_composite(label, (x0, y0 + ih - 24))
        return np.asarray(image.convert("RGB"))


def fade(frame, k, total, edge=8):
    alpha = min(1.0, (k + 1) / edge, (total - k) / edge)
    # fade through white to match the white cards
    return (frame.astype(np.float32) * alpha + 255 * (1 - alpha)).astype(np.uint8) if alpha < 1 else frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--edit", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preview", type=Path, help="also save one still per item into this folder")
    a = p.parse_args()
    import imageio_ffmpeg
    edit = json.loads(a.edit.read_text())
    writer = imageio_ffmpeg.write_frames(str(a.output), (W, H), fps=FPS, codec="libx264",
                                         output_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"])
    writer.send(None)
    total = 0
    for n, item in enumerate(edit["items"]):
        if "card" in item:
            still = card(item)
            frames = int(item["seconds"] * FPS)
            for k in range(frames):
                writer.send(np.ascontiguousarray(fade(still, k, frames)))
            if a.preview:
                Image.fromarray(still).save(a.preview / f"{n:02d}_card.jpg", quality=90)
        else:
            episode = Episode(item)
            plan = episode.plan()
            for k, (state, seg) in enumerate(plan):
                frame = episode.draw(state, seg, k)
                writer.send(np.ascontiguousarray(fade(frame, k, len(plan))))
                if a.preview and (k == len(plan) // 2 or "freeze" in seg and plan[k - 1][1] is not seg):
                    Image.fromarray(frame).save(a.preview / f"{n:02d}_{k:04d}.jpg", quality=90)
            frames = len(plan)
        total += frames
        print(json.dumps(dict(item=n, seconds=round(frames / FPS, 2))), flush=True)
    writer.close()
    print(json.dumps(dict(output=str(a.output), seconds=round(total / FPS, 2))))


if __name__ == "__main__":
    main()
