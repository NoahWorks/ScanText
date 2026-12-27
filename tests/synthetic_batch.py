#!/usr/bin/env python3
"""ScanText 合成批量自测: 多场景整行改字,量未改区变化与耗时。
用法: python3 tests/synthetic_batch.py [scan-text-ps二进制] [输出目录]
场景: 扫描宋体/海报黄字/截图黑字/渐变背景/发光招牌/极小字。
只用 PIL+numpy;字体缺失时跳过对应场景并明说。"""
import os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

BIN = sys.argv[1] if len(sys.argv) > 1 else "target/release/scan-text-ps"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/scantext-synth"
os.makedirs(OUT, exist_ok=True)
SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SANSB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
SERIF = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"

def font(path, size):
    return ImageFont.truetype(path, size, index=2 if "Noto" in path else 0)

def scene(name, size, bg, text, xy, fnt, fg, new, glow=False, grad=False, noise=0):
    img = Image.new("RGB", size, bg)
    if grad:
        a = np.asarray(img).astype(float)
        for x in range(size[0]):
            a[:, x] *= 0.75 + 0.45 * x / size[0]
        img = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    d = ImageDraw.Draw(img)
    if glow:
        layer = Image.new("RGB", size, (0, 0, 0))
        ImageDraw.Draw(layer).text(xy, text, font=fnt, fill=(180, 180, 180))
        img = Image.fromarray(np.clip(
            np.asarray(img).astype(int)
            + np.asarray(layer.filter(ImageFilter.GaussianBlur(3))).astype(int),
            0, 255).astype("uint8"))
        d = ImageDraw.Draw(img)
    d.text(xy, text, font=fnt, fill=fg)
    if noise:
        rng = np.random.default_rng(7)
        a = np.asarray(img).astype(float) + rng.normal(0, noise, (size[1], size[0], 1))
        img = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    bbox = ImageDraw.Draw(img).textbbox(xy, text, font=fnt)
    src = f"{OUT}/{name}.png"; dst = f"{OUT}/{name}-out.png"
    img.save(src)
    t0 = time.time()
    r = subprocess.run([BIN, "replace", src, dst, str(bbox[0]), str(bbox[1]),
                        str(bbox[2] - bbox[0]), str(bbox[3] - bbox[1]), new,
                        "--orig", text, "--quality", "balanced"],
                       capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"{name}: FAIL {r.stderr.strip()[:200]}"); return
    a = np.asarray(Image.open(src).convert("RGB")).astype(int)
    b = np.asarray(Image.open(dst).convert("RGB")).astype(int)
    diff = np.abs(a - b).max(2) > 30
    # 未改区: 框外扩 10px 之外变化像素(应为 0,PNG 无重编码微变)
    mask = np.ones(diff.shape, bool)
    mask[max(0, bbox[1]-10):bbox[3]+10, max(0, bbox[0]-10):bbox[2]+10] = False
    note = [ln for ln in r.stdout.splitlines() if "自查" in ln]
    print(f"{name}: {dt:.2f}s 框外变化{int((diff & mask).sum())}px "
          f"框内变化{int(diff.sum())}px")
    for ln in note:
        print("   ", ln[:220])

if os.path.exists(SERIF):
    scene("scan-serif", (900, 220), (248, 246, 240), "金额壹万元整", (60, 60),
          font(SERIF, 64), (30, 30, 30), "金额贰万元整", noise=2.5)
if os.path.exists(SANSB):
    scene("poster-yellow", (900, 220), (20, 60, 140), "全场五折优惠", (60, 60),
          font(SANSB, 72), (255, 220, 60), "全场六折优惠")
    scene("glow-sign", (700, 200), (24, 32, 44), "发光小字示例", (80, 60),
          font(SANSB, 56), (245, 255, 255), "发光出口", glow=True)
if os.path.exists(SANS):
    scene("screenshot", (1000, 200), (254, 254, 254), "截图示例开启中", (50, 60),
          font(SANS, 52), (18, 18, 24), "替换字模式开启中")
    scene("gradient-bg", (1000, 220), (200, 215, 235), "欢迎光临本店", (60, 70),
          font(SANS, 60), (25, 35, 60), "欢迎光临贵店", grad=True)
    scene("tiny-text", (600, 140), (250, 250, 250), "招牌示例中心", (40, 50),
          font(SANS, 24), (40, 40, 50), "拼字大健康中心")
print("done ->", OUT)
