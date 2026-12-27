# ScanText

[![Release](https://img.shields.io/github/v/release/NoahWorks/ScanText)](https://github.com/NoahWorks/ScanText/releases)
[![License](https://img.shields.io/github/license/NoahWorks/ScanText)](LICENSE.txt)
[![Stars](https://img.shields.io/github/stars/NoahWorks/ScanText)](https://github.com/NoahWorks/ScanText/stargazers)

轻量化、高性能、傻瓜式图片文字替换工具。把图片、扫描件、PDF 里的文字改掉，改后与原图融为一体——只改你选中的字，图标、小字、背景像素不动。

## 下载安装

到 [Releases](https://github.com/NoahWorks/ScanText/releases) 下载最新版 `ScanText-V2.1-Setup.exe`，双击安装（当前用户安装，无需管理员权限）；新版安装包直接覆盖旧版，设置保留。系统要求：Windows 10 1809+（WebView2）、内存 4GB 起，GPU 加速另需显存 2GB+，无独显自动走 CPU。

## 特点

- **只改差异字**：原文字与新文字同字数时，仅替换变化的字，其余像素一律不动
- **整行自校准**：框选整行只改一两个字时，用未改动字渲染比对校准字体、连续字重（中间粗细）、字号、拉伸与偏移，粗细间隔与邻字一致；改后自动自查，不达标调参重试
- **原字拼字优先**：新字在原图里有同字时，直接复制原图字形（墨色、字体、模糊、透视、光照全保留）；没有才自动匹配字体渲染
- **用户不用选字体**：字色、字号、笔画粗细、倾斜、辉光、柔边全部采样原文自动匹配，含透视各向异性缩放
- **笔画级擦除**：只擦原字笔画掩膜,平坦背景调和修复、纹理背景内容感知填充补背景，禁止整框涂抹，不留矩形色差；红色残留单独清理
- **格式齐全**：JPG / PNG / WebP / BMP / GIF / TIFF / TGA / ICO / PNM / HDR 图片；PDF 多页预览、改字、导出 PDF/PNG/JPG
- **签名 PDF**：检测到签名会提示，修改导出后签名被破坏/移除，不保留看似有效的签名
- **轻量离线**：Rust + Tauri，单 EXE，离线运行，无遥测；新版安装包直接覆盖升级（稳定 app id 与安装路径，保留设置）
- **自动识别原文字**：框选后沿文字边缘逐像素色号差分割、切字逐字+整行+滑窗多变体逐位投票识别，自动填入可修正，低置信提示核对；用户只填新文字。主识别模型为第三方 PP-OCRv4 mobile（11MB，Apache-2.0，DirectML/CUDA GPU 推理、CPU 回退）；另有自研轻量模板/笔画特征识别原型（原创算法、零权重）作对照与离线兜底，其准确率低于主模型，不作默认
- **导出质量与隐私**：导出可选原图质量（JPG 98 / PNG 无损，默认）/高质量 95/压缩 80；始终重新编码像素、不复制源元数据，EXIF/GPS 定位/设备信息默认去除
- **Arke 风格界面**：欢迎页、侧栏、标签页、状态栏、拖放打开、撤销、像素级放大

## 效果示意（合成示例）

![合成示例对比](docs/effect-compare.svg)

上图为程序生成的合成示例（非真实照片），仅示意替换前后的版式关系；实际效果取决于源图清晰度，极小或严重模糊文字放大后仍可辨。

## 使用

1. 双击安装包安装，打开 ScanText
2. 打开图片或 PDF（也可拖进窗口）
3. 在图上拖框选中要改的那一行字，软件自动识别原文字（可修正），只填「新文字」
4. 点「替换文字」，选导出质量（默认原图质量、自动去除 EXIF/GPS），导出 PNG / JPG / PDF

## 构建

```bash
# 桌面版 (Tauri)
cd src-tauri
cargo build --release
cargo build --release --target x86_64-pc-windows-gnu

# 命令行/本地服务版 (同一核心算法)
cargo build --release
./target/release/scan-text-ps serve 8765
./target/release/scan-text-ps replace in.jpg out.jpg x y w h 新文字   # 原文字自动 OCR 识别(--orig 可覆盖)
```

Windows 安装包用 NSIS 打包（`installer.nsi`），当前用户安装，新版直接覆盖旧版。

## 原理

采样原文风格（字色/背景/墨迹框/笔画/倾斜/辉光）→ 列投影切分单字 → 差异字处理：原字拼字（字形 alpha 只贴笔画）或字体回退（超采样渲染 + 字重/字距/旋转/辉光/PSF 模糊/颗粒融合）→ 笔画掩膜调和修复补背景。

## 已知限制

- 极小字（约 15px）且严重模糊时，放大看字形仍可辨，属源图分辨率上限
- 艺术字、手写体无同字可拼时，字体回退只能接近不能完全还原
- 极小过曝发光字 OCR 可能仍有粘连误读，置信低时会提示核对，识别结果可手动修正，不硬改
- 双行牌面等倾斜、洗淡场景的替换残留与背景融合仍在优化，不保证完全无痕
- PDF 导出为图片型 PDF（每页 JPEG 嵌入），不保留文本层

## 致谢

内容感知擦除的算法思路提炼自 [PhotoCraft](https://github.com/storytold/photocraft)
的 `crates/algo`（content_aware / inpaint，MIT OR Apache-2.0，
Copyright (c) 2026 ArtCraft Team and the PhotoCraft contributors）；
ScanText 为自有实现，不包含 PhotoCraft 代码。

## 许可证

MIT OR Apache-2.0

## 系统要求（配置门槛）

**最低门槛（统一）：内存 4GB；GPU 加速档另需显存 2GB 及以上。** 无独显或显存不足 2GB 时自动走 CPU 模式并提示，功能不缺；内存低于 4GB 时提示风险并降级（建议缩小图片、关闭重模型）。

| 档位 | CPU | 内存 | GPU / 显存 | 系统 |
|---|---|---|---|---|
| 推荐 | 4 核及以上 | 8GB 及以上 | DirectX 12 显卡、显存 4GB 及以上（DirectML 优先，其次 CUDA/WebGPU） | Windows 10 1809+，需 WebView2 运行时 |
| 最低（GPU 加速档） | 2 核及以上 | **4GB** | **显存 2GB 及以上** | 同上 |
| 最低（CPU 模式） | 2 核及以上 | **4GB** | 无独显 / 显存不足 2GB 也可，CPU 模式并提示 | 同上 |
| 低于门槛 | 少于 2 核 | 低于 4GB | — | 软件提示风险并降级，大图建议先缩小 |

### 分档质量缩放（配置越高效果越好）

自动检测分档，设置里可手动选质量档（自动/流畅/均衡/极致），状态栏显示当前档位：

| 质量档 | 参考配置 | 校准样本 | 搜索密度 | 自查重试 | 超采样 | 处理像素上限 | 批量并行 | 效果 |
|---|---|---|---|---|---|---|---|---|
| 流畅（最低档） | 内存 4GB / 显存 2GB | 3 字 | 粗 | 1 轮 | 2x | 1200 万 | 1 | 保证能跑，轻量参数、少重试 |
| 均衡 | 内存 8GB / 显存 4GB | 5 字 | 中 | 3 轮 | 3x | 2400 万 | 2 | 校准更准，日常推荐 |
| 极致 | 大内存 / 大显存（8 核+） | 6 字 | 密 | 5 轮 | 4x | 4800 万 | 4 | 搜索最密、多轮调参，耗时最长 |

以上参数（校准样本/搜索网格/重试轮数/超采样/像素上限/并行数）均为软件真实现并随档位变化。擦字模型已接入 MI-GAN（Picsart AI Research，MIT，migan_pipeline_v2.onnx 28,079,181 字节，SHA256 6f1f3530…c40b）+ ONNX Runtime 1.22 动态加载：Windows DirectML 优先、CUDA 次之、CPU 推理回退，EP 不可用显式失败降级不假报加速。分档差在模型上下文/遍数（流畅小上下文一遍、均衡中上下文、极致大上下文两遍）与校准/重试/超采样。LaMa 重模型未打包（FFC 的 FFT 在 DirectML EP 兼容未验，Colab T4 实测峰值显存 762MB 留作高档可选），不冒充。

设计预算（估算，非实测）：软件按 4GB 内存 + 2GB 显存预算设计。擦字模型 MI-GAN 权重 28MB、512 内部工作尺寸，推理激活远低于 2GB 显存；图片工作集按 RGBA 4 字节/像素估算，约 2400 万像素单份缓冲约 96MB、多份缓冲与编解码峰值预留数百 MB，撤销/缓存上限按 256MB 设计，整机占用在 4GB 内存内并留系统余量。依据：4 核机器实测单图替换约 0.8–2 秒；本机无 GPU 时 CPU 推理实测 512 图约 3 秒（共享 CPU 节流环境）；客户 GPU 真机加速未验，不编造倍数。首次启动在设置页显示本机配置与档位，检测不到的项显示未知（浏览器读不到显存容量，GPU 档位仅提示核对显存 2GB+）。欢迎页只在首次启动显示，之后直接进编辑页，设置里可重开。
