"""
make_robot_and_asteroids_videos.py
==================================
Renders two brand-new, cinema-grade 30-FPS 1280x720 H.264 videos from our exact exported
PyTorch weights (`robot_weights.json` and `asteroids_weights.json`):

  1. paper/robot_arm_30fps.mp4:
     🦾 Blindfolded 2-Joint Robot Arm — SOTA RNN-LeWM vs BACE-JEPA (X-Ray Ghost Arm through
     pitch-black Camera Blackouts + Invisible Payload Gain + Plasma Clutter).

  2. paper/asteroids_3way_30fps.mp4:
     ☄️ 3-Way Tier-2 Killer Asteroid Arena — LeWM (blind to both) vs Action-NCE (sees ship,
     blind to killer asteroid!) vs ACE-JEPA (tracks BOTH & dodges every hit!).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BACE_ROOT = Path("/Users/michiel/Developer/play/jepa/bace-jepa")
HUB_ASSETS = Path("/Users/michiel/Developer/play/jepa/jepa-hub/docs/assets")

W, H, FPS = 1280, 720, 30


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for path in ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc"]:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_H2 = load_font(26, bold=True)
FONT_SUB = load_font(15, bold=False)
FONT_BADGE = load_font(16, bold=True)
FONT_SCORE = load_font(19, bold=True)
FONT_SMALL = load_font(12, bold=True)
FONT_TINY = load_font(11, bold=False)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def draw_glow_circle(base: Image.Image, cx: float, cy: float, radius: float, rgb: tuple[int, int, int], blur: int = 18, alpha: int = 180):
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - radius * 1.4, cy - radius * 1.4, cx + radius * 1.4, cy + radius * 1.4], fill=(*rgb, int(alpha * 0.55)))
    base.alpha_composite(layer.filter(ImageFilter.GaussianBlur(blur)))
    ImageDraw.Draw(base).ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=(*rgb, alpha))


# =============================================================================
# Video 1: 🦾 Blindfolded 2-Joint Robot Arm (30 FPS)
# =============================================================================
def make_robot_video():
    DATA = json.loads((HUB_ASSETS / "robot_weights.json").read_text())
    Q = np.array(DATA["Q"], dtype=np.float32)

    class RobotAg:
        def __init__(self, w):
            self.w = {k: np.array(v, dtype=np.float32) for k, v in w.items() if k not in ("is_res", "metrics")}
            self.h = np.zeros(16, dtype=np.float32)

        def step(self, obs, pa):
            y = self.w["obs_w2"] @ np.tanh(self.w["obs_w1"] @ obs + self.w["obs_b1"]) + self.w["obs_b2"]
            inp = np.concatenate([y, pa]).astype(np.float32)
            gi = self.w["gru_w_ih"] @ inp + self.w["gru_b_ih"]
            gh = self.w["gru_w_hh"] @ self.h + self.w["gru_b_hh"]
            r = sigmoid(gi[:16] + gh[:16]); z = sigmoid(gi[16:32] + gh[16:32])
            self.h = (1 - z) * np.tanh(gi[32:48] + r * gh[32:48]) + z * self.h
            out = np.concatenate([y, self.h]) @ self.w["probe_w"] + self.w["probe_b"]
            return np.clip(out[:2], -1.4, 1.4), np.clip(out[2:], 0.35, 1.9)

    L1, L2 = 158.0, 142.0
    def fk(th1: float, th2: float, bx: float, by: float):
        a1 = -math.pi / 2.0 + th1
        j1x, j1y = bx + L1 * math.cos(a1), by + L1 * math.sin(a1)
        a2 = a1 + th2
        eex, eey = j1x + L2 * math.cos(a2), j1y + L2 * math.sin(a2)
        return j1x, j1y, eex, eey

    def draw_arm(draw: ImageDraw.ImageDraw, bx: float, by: float, th1: float, th2: float, col: tuple, fill: tuple, width: int):
        j1x, j1y, eex, eey = fk(th1, th2, bx, by)
        draw.line([(bx, by), (j1x, j1y)], fill=col, width=width)
        draw.line([(j1x, j1y), (eex, eey)], fill=col, width=max(3, width - 2))
        for jx, jy, jr in [(bx, by, 12), (j1x, j1y, 9), (eex, eey, 8)]:
            draw.ellipse([jx - jr, jy - jr, jx + jr, jy + jr], fill=fill, outline=col, width=3)

    rng = np.random.default_rng(5)
    ag_l, ag_b = RobotAg(DATA["rnn_lewm"]), RobotAg(DATA["bace_jepa"])
    u_true = np.array([1.45, 0.65], dtype=np.float32)
    d_vec = rng.standard_normal(6).astype(np.float32) * 0.8

    def mk():
        return {"th": np.zeros(2, dtype=np.float32), "pa": np.zeros(2, dtype=np.float32),
                "thHat": np.zeros(2, dtype=np.float32), "uHat": np.ones(2, dtype=np.float32),
                "tgt": np.array([0.75, -0.80], dtype=np.float32), "grabs": 0}
    sim_l, sim_b = mk(), mk()

    out_mp4 = BACE_ROOT / "paper" / "robot_arm_30fps.mp4"
    out_png = BACE_ROOT / "paper" / "robot_arm_preview.png"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"avc1"), float(FPS), (W, H))

    pw, ph, top_y = 612, 574, 104
    for step in range(160):  # 320 frames @ 30 FPS = 10.7s
        is_blk = (step % 64) >= 38 and (step % 64) < 50
        d_vec = 0.985 * d_vec + 0.16 * rng.standard_normal(6).astype(np.float32)
        prev_l, prev_b = sim_l["th"].copy(), sim_b["th"].copy()
        prev_hl, prev_hb = sim_l["thHat"].copy(), sim_b["thHat"].copy()

        for s, ag in ((sim_l, ag_l), (sim_b, ag_b)):
            raw = np.zeros(12, dtype=np.float32)
            if not is_blk:
                raw[:2] = s["th"]
            raw[2:8] = 3.5 * d_vec
            th_h, u_h = ag.step(Q @ raw, s["pa"])
            s["thHat"], s["uHat"] = th_h, u_h
            act = np.clip((s["tgt"] - 0.85 * th_h) / (0.22 * u_h), -0.95, 0.95).astype(np.float32)
            s["pa"] = act
            s["th"] = np.clip(0.85 * s["th"] + 0.22 * u_true * act + 0.008 * rng.standard_normal(2), -1.35, 1.35).astype(np.float32)
            if float(np.linalg.norm(s["th"] - s["tgt"])) < 0.22:
                s["grabs"] += 1
                s["tgt"] = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)

        for sub in (0.5, 1.0):
            t_sec = (step * 2 + (0 if sub < 1.0 else 1)) / float(FPS)
            canvas = Image.new("RGBA", (W, H), (5, 8, 17, 255))
            draw = ImageDraw.Draw(canvas)
            draw.text((28, 32), "Blindfolded 2-Joint Robot Arm — Real PyTorch BACE-JEPA vs. RNN-LeWM", fill=(248, 250, 252, 255), font=FONT_H2, anchor="lm")
            draw.text((28, 68), "X-Ray Ghost Arm tracks & grabs targets through pitch-black camera blackouts  ·  michielkosters.github.io/jepa/robot.html",
                      fill=(148, 163, 184, 255), font=FONT_SUB, anchor="lm")

            if is_blk:
                draw.rounded_rectangle([W - 315, 18, W - 22, 68], radius=22, fill=(69, 10, 25, 240), outline=(255, 59, 92, 255), width=2)
                draw.text((W - 168, 43), "● CAMERA BLACKOUT", fill=(255, 115, 135, 255), font=FONT_BADGE, anchor="mm")
            else:
                draw.rounded_rectangle([W - 315, 18, W - 22, 68], radius=22, fill=(6, 54, 48, 240), outline=(0, 245, 212, 255), width=2)
                draw.text((W - 168, 43), f"GRABS: {sim_b['grabs']} vs {sim_l['grabs']}", fill=(0, 245, 212, 255), font=FONT_BADGE, anchor="mm")

            for x0, s, p_th, p_h, is_ours in [
                (20, sim_l, prev_l, prev_hl, False),
                (W - 20 - pw, sim_b, prev_b, prev_hb, True),
            ]:
                accent = (0, 245, 212) if is_ours else (255, 59, 92)
                p_img = Image.new("RGBA", (pw, ph), (8, 12, 24, 255))
                pd = ImageDraw.Draw(p_img)
                for gx in range(0, pw, 42): pd.line([(gx, 0), (gx, ph)], fill=(22, 30, 48, 255), width=1)
                for gy in range(0, ph, 42): pd.line([(0, gy), (pw, gy)], fill=(22, 30, 48, 255), width=1)
                bx, by = pw / 2.0, ph - 66.0

                if not is_blk:
                    for k in range(3):
                        ox = pw * 0.5 + math.tanh(float(d_vec[k * 2]) * 0.55) * (pw * 0.36)
                        oy = ph * 0.42 + math.tanh(float(d_vec[k * 2 + 1]) * 0.55) * (ph * 0.28)
                        draw_glow_circle(p_img, ox, oy, radius=22 + k * 7, rgb=(168, 85, 247), blur=20, alpha=135)
                    pd = ImageDraw.Draw(p_img)

                _, _, tx, ty = fk(float(s["tgt"][0]), float(s["tgt"][1]), bx, by)
                pulse = 16 + 3 * math.sin(t_sec * 8.0)
                draw_glow_circle(p_img, tx, ty, radius=pulse * 0.45, rgb=(250, 204, 21), blur=12, alpha=165)
                pd = ImageDraw.Draw(p_img)
                pd.ellipse([tx - pulse, ty - pulse, tx + pulse, ty + pulse], outline=(250, 204, 21, 255), width=4)

                th_i = p_th * (1 - sub) + s["th"] * sub
                th_hi = p_h * (1 - sub) + s["thHat"] * sub

                if not is_blk:
                    draw_arm(pd, bx, by, float(th_i[0]), float(th_i[1]), (203, 213, 225, 245), (15, 23, 42, 255), 14)
                else:
                    pd.rectangle([0, 64, pw, ph], fill=(6, 9, 18, 225))
                    pd.text((pw // 2, 92), "CAMERA BLACKOUT — 0 PIXELS VISIBLE", fill=(255, 59, 92, 235), font=FONT_BADGE, anchor="mm")
                    draw_arm(pd, bx, by, float(th_i[0]), float(th_i[1]), (255, 255, 255, 85), (15, 23, 42, 120), 6)

                # Translucent X-Ray Ghost Arm (decoded from real PyTorch belief!)
                draw_arm(pd, bx, by, float(th_hi[0]), float(th_hi[1]), (*accent, 215), (8, 12, 24, 220), 7)

                pd.rounded_rectangle([14, 14, pw - 14, 58], radius=12, fill=(8, 11, 22, 230), outline=(*accent, 235), width=2)
                pd.text((26, 36), "OURS: BACE-JEPA (X-Ray Arm)" if is_ours else "SOTA: RNN-LeWM (SIGReg)", fill=(255, 255, 255, 255), font=FONT_BADGE, anchor="lm")
                pd.text((pw - 26, 36), f"★ {s['grabs']} GRABS", fill=(250, 204, 21, 255), font=FONT_SCORE, anchor="rm")
                pd.rectangle([1, 1, pw - 2, ph - 2], outline=(*accent, 235), width=3 if is_ours else 2)
                canvas.alpha_composite(p_img, (x0, top_y))

            draw.text((W // 2, H - 14), "Zero pixel decoders · Zero rewards · Zero ground-truth state in controller · Exact PyTorch weights (robot_weights.json)",
                      fill=(100, 116, 139, 230), font=FONT_TINY, anchor="mm")
            rgb = np.asarray(canvas.convert("RGB"))
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if step == 44 and sub == 1.0:
                Image.fromarray(rgb).save(out_png)

    writer.release()
    print(f"Saved {out_mp4} ({out_mp4.stat().st_size/1024:.0f} KB) | Final Grabs: BACE={sim_b['grabs']} vs LeWM={sim_l['grabs']}", flush=True)


# =============================================================================
# Video 2: ☄️ 3-Way Tier-2 Killer Asteroid Arena (30 FPS)
# =============================================================================
def make_asteroids_video():
    DATA = json.loads((HUB_ASSETS / "asteroids_weights.json").read_text())
    Q = np.array(DATA["Q"], dtype=np.float32)

    def decode_obs(w, obs12):
        z = w["w2"] @ np.tanh(w["w1"] @ obs12 + w["b1"]) + w["b2"]
        out = np.clip(z @ w["probe_w"] + w["probe_b"], -1.05, 1.05)
        return out[:2], out[2:]

    rng = np.random.default_rng(7)
    stars = [(float(rng.uniform(0, 1)), float(rng.uniform(0, 1)), float(rng.uniform(0.8, 1.8))) for _ in range(45)]
    d_vec = rng.standard_normal(6).astype(np.float32) * 0.8

    specs = [
        ("lewm", "1. LeWM (SIGReg)", (255, 59, 92)),
        ("action_nce", "2. Action-NCE (InvDyn)", (245, 158, 11)),
        ("ace_jepa", "3. ACE-JEPA (Ours)", (0, 245, 212)),
    ]
    sims = []
    for k, lbl, col in specs:
        w = {mk: np.array(mv, dtype=np.float32) for mk, mv in DATA[k].items() if mk not in ("r2_ship", "r2_ast")}
        sims.append({
            "k": k, "lbl": lbl, "col": col, "w": w,
            "r2_s": DATA[k]["r2_ship"], "r2_a": DATA[k]["r2_ast"],
            "sc": np.zeros(2, dtype=np.float32), "se": np.array([0.65, 0.55], dtype=np.float32),
            "ve": np.array([-0.075, -0.055], dtype=np.float32),
            "scHat": np.zeros(2, dtype=np.float32), "seHat": np.zeros(2, dtype=np.float32),
            "hits": 0, "flash": 0,
        })

    out_mp4 = BACE_ROOT / "paper" / "asteroids_3way_30fps.mp4"
    out_png = BACE_ROOT / "paper" / "asteroids_preview.png"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"avc1"), float(FPS), (W, H))

    pw, ph, top_y = 404, 574, 104
    for step in range(150):  # 300 frames @ 30 FPS = 10s
        d_vec = 0.985 * d_vec + 0.15 * rng.standard_normal(6).astype(np.float32)
        prev_states = [(s["sc"].copy(), s["se"].copy(), s["scHat"].copy(), s["seHat"].copy()) for s in sims]

        for s in sims:
            raw = np.zeros(12, dtype=np.float32)
            raw[:2] = s["sc"]; raw[2:4] = s["se"]; raw[4:10] = 3.5 * d_vec
            sch, seh = decode_obs(s["w"], Q @ raw)
            s["scHat"], s["seHat"] = sch, seh
            # 100% fair representation-only evasion: pick quadrant farthest from decoded asteroid seHat & steer using scHat
            corners = np.array([[-0.65, -0.65], [-0.65, 0.65], [0.65, -0.65], [0.65, 0.65]], dtype=np.float32)
            goal = corners[int(np.argmax(np.linalg.norm(corners - seh[None, :], axis=-1)))]
            act = np.clip((goal - 0.82 * sch) / 0.24, -1.0, 1.0).astype(np.float32)

            # Asteroid actively chases the ship! Sitting still or being blind -> smashed!
            ad = s["sc"] - s["se"]
            ad_n = float(np.linalg.norm(ad)) + 1e-4
            s["ve"] = np.clip(0.88 * s["ve"] + 0.032 * (ad / ad_n), -0.10, 0.10)
            s["se"] = np.clip(s["se"] + s["ve"], -0.88, 0.88)
            s["sc"] = np.clip(0.82 * s["sc"] + 0.24 * act, -0.90, 0.90)
            if float(np.linalg.norm(s["sc"] - s["se"])) < 0.24:
                s["hits"] += 1; s["flash"] = 8
                s["se"] = np.array([-0.72 if s["se"][0] > 0 else 0.72, -0.72 if s["se"][1] > 0 else 0.72], dtype=np.float32)
            elif s["flash"] > 0:
                s["flash"] -= 1

        for sub in (0.5, 1.0):
            canvas = Image.new("RGBA", (W, H), (5, 8, 17, 255))
            draw = ImageDraw.Draw(canvas)
            draw.text((28, 32), "Tier-2 Killer Asteroid Arena — LeWM vs. Action-NCE vs. ACE-JEPA", fill=(248, 250, 252, 255), font=FONT_H2, anchor="lm")
            draw.text((28, 68), "Cyan = Ship Belief · Gold Diamond = Asteroid Belief · Play live at michielkosters.github.io/jepa/asteroids.html",
                      fill=(148, 163, 184, 255), font=FONT_SUB, anchor="lm")

            for idx, (s, (p_sc, p_se, p_sch, p_seh)) in enumerate(zip(sims, prev_states)):
                col = s["col"]
                p_img = Image.new("RGBA", (pw, ph), (7, 11, 23, 255))
                pd = ImageDraw.Draw(p_img)
                pad = 36
                def to_px(xy):
                    return (pad + (float(xy[0]) + 1.0) * 0.5 * (pw - 2 * pad), pad + (1.0 - (float(xy[1]) + 1.0) * 0.5) * (ph - 2 * pad))
                for sx, sy, sr in stars:
                    pd.ellipse([sx * pw - sr, sy * ph - sr, sx * pw + sr, sy * ph + sr], fill=(226, 232, 240, 120))
                for k in range(2):
                    ox, oy = to_px([math.tanh(float(d_vec[k * 2]) * 0.5), math.tanh(float(d_vec[k * 2 + 1]) * 0.5)])
                    draw_glow_circle(p_img, ox, oy, radius=24 + k * 7, rgb=(168, 85, 247), blur=20, alpha=140)
                pd = ImageDraw.Draw(p_img)

                sc_i = p_sc * (1 - sub) + s["sc"] * sub
                se_i = p_se * (1 - sub) + s["se"] * sub
                sch_i = p_sch * (1 - sub) + s["scHat"] * sub
                seh_i = p_seh * (1 - sub) + s["seHat"] * sub

                # Fiery Killer Asteroid
                ax, ay = to_px(se_i)
                draw_glow_circle(p_img, ax, ay, radius=18, rgb=(249, 115, 22), blur=12, alpha=230)
                pd = ImageDraw.Draw(p_img)
                pd.ellipse([ax - 18, ay - 18, ax + 18, ay + 18], outline=(255, 59, 92, 255), width=3)

                # Player Ship
                sx, sy = to_px(sc_i)
                pd.ellipse([sx - 12, sy - 12, sx + 12, sy + 12], fill=(248, 250, 252, 255), outline=(56, 189, 248, 255), width=3)

                # Decoded Ship Reticle (Cyan) & Asteroid Hazard Reticle (Gold Diamond)
                shx, shy = to_px(sch_i)
                pd.ellipse([shx - 18, shy - 18, shx + 18, shy + 18], outline=(56, 189, 248, 240), width=3)
                ahx, ahy = to_px(seh_i)
                pd.polygon([(ahx, ahy - 24), (ahx + 24, ahy), (ahx, ahy + 24), (ahx - 24, ahy)], outline=(250, 204, 21, 245))

                if s["flash"] > 0:
                    fl = Image.new("RGBA", (pw, ph), (255, 59, 92, int(s["flash"] * 10)))
                    p_img.alpha_composite(fl)
                    pd = ImageDraw.Draw(p_img)

                pd.rounded_rectangle([12, 12, pw - 12, 54], radius=10, fill=(8, 11, 22, 230), outline=(*col, 235), width=2)
                pd.text((22, 33), s["lbl"], fill=(255, 255, 255, 255), font=FONT_BADGE, anchor="lm")
                pd.text((pw - 22, 33), f"HITS: {s['hits']}", fill=(*col, 255), font=FONT_BADGE, anchor="rm")

                pd.rounded_rectangle([12, ph - 40, pw - 12, ph - 12], radius=8, fill=(8, 11, 22, 225))
                pd.text((pw // 2, ph - 26), f"Ship R²: {s['r2_s']:.2f}  |  Asteroid R²: {s['r2_a']:.2f}", fill=(203, 213, 225, 245), font=FONT_SMALL, anchor="mm")
                pd.rectangle([1, 1, pw - 2, ph - 2], outline=(*col, 235), width=3 if idx == 2 else 2)
                canvas.alpha_composite(p_img, (18 + idx * (pw + 16), top_y))

            draw.text((W // 2, H - 14), "Paper 1 (ACE-JEPA): Exact exported PyTorch weights (asteroids_weights.json) · Zero pixel decoders, zero rewards",
                      fill=(100, 116, 139, 230), font=FONT_TINY, anchor="mm")
            rgb = np.asarray(canvas.convert("RGB"))
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if step == 95 and sub == 1.0:
                Image.fromarray(rgb).save(out_png)

    writer.release()
    print(f"Saved {out_mp4} ({out_mp4.stat().st_size/1024:.0f} KB) | Hits: LeWM={sims[0]['hits']}, Action-NCE={sims[1]['hits']}, ACE-JEPA={sims[2]['hits']}", flush=True)


if __name__ == "__main__":
    make_robot_video()
    make_asteroids_video()
