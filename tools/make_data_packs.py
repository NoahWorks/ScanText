#!/usr/bin/env python3
"""构建43: 模型/字体拆为 GitHub Release 数据包, 生成清单(逐文件大小+SHA256)。
安装器联网下载数据包、校验包哈希、解压、逐文件校验。"""
import hashlib, json, os, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "stage42")
OUT = os.path.expanduser("~/workspace/your_files")
PACKS = [("models", "MoType-data-models.zip"), ("fonts", "MoType-data-fonts.zip")]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = {"version": "2.1.0", "build": 43,
            "base_url": "https://github.com/NoahWorks/ScanText/releases/download/v2.1.0/",
            "packs": []}
for sub, pack_name in PACKS:
    src_dir = os.path.join(SRC, sub)
    files = sorted(os.listdir(src_dir))
    pack_path = os.path.join(OUT, pack_name)
    entries = []
    with zipfile.ZipFile(pack_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in files:
            p = os.path.join(src_dir, name)
            z.write(p, f"{sub}/{name}")
            entries.append({"path": f"{sub}/{name}", "size": os.path.getsize(p),
                            "sha256": sha256(p)})
    manifest["packs"].append({"name": pack_name, "size": os.path.getsize(pack_path),
                              "sha256": sha256(pack_path), "files": entries})
    print(pack_name, os.path.getsize(pack_path), manifest["packs"][-1]["sha256"][:16],
          len(entries), "files")

mp = os.path.join(OUT, "MoType-data-manifest.json")
with open(mp, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=1)
print("manifest", mp, os.path.getsize(mp))
