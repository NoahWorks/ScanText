# ScanText

[![Release](https://img.shields.io/github/v/release/NoahWorks/ScanText)](https://github.com/NoahWorks/ScanText/releases)
[![License](https://img.shields.io/github/license/NoahWorks/ScanText)](LICENSE.txt)
[![Stars](https://img.shields.io/github/stars/NoahWorks/ScanText)](https://github.com/NoahWorks/ScanText/stargazers)

轻量离线的图片文字替换工具：框选一行字，只改其中几个字，字体、颜色、背景自动匹配原图，其余像素不动。

![效果示意（合成示例）](docs/effect-compare.svg)

> 上图为程序生成的合成示例，仅示意版式；实际效果取决于源图清晰度。

## 下载安装

到 [Releases](https://github.com/NoahWorks/ScanText/releases) 下载 `ScanText-V2.1-Setup.exe`，双击安装（无需管理员权限）。新版直接覆盖旧版，设置保留。

## 功能

- **自动识别**：框选后自动识别原文字，用户只填新文字；低置信时提示核对
- **只改差异字**：同字数时仅替换变化的字，邻字、图标、背景不动
- **自动匹配**：字色、字号、字重、倾斜、辉光采样原文匹配，无需选字体；原图有同字时优先复用原字形
- **背景融合**：只擦目标字笔画并修复背景，不整框涂抹
- **格式**：JPG / PNG / WebP / BMP / GIF / TIFF 等图片，及多页 PDF（带签名 PDF 修改后签名失效并提示）
- **导出**：可选原图质量 / 高质量 / 压缩；默认去除 EXIF / GPS 等图片信息
- **界面**：欢迎页（仅首次）、拖放打开、撤销、像素级放大

## 使用

1. 打开图片或 PDF（可拖入窗口）
2. 拖框选中要改的一行字，确认自动识别的原文字
3. 填入新文字，点「替换文字」
4. 选择导出质量，导出 PNG / JPG / PDF

## 系统要求

| | 最低 | 推荐 |
|---|---|---|
| 系统 | Windows 10 1809+（WebView2） | 同左 |
| 内存 | 4 GB | 8 GB |
| GPU | 无独显可 CPU 运行；加速需显存 2 GB+ | 显存 4 GB+（DirectML / CUDA） |

配置越高，校准与重试越充分，效果越好；设置中可手动选择质量档。

## 已知限制

- 极小或严重模糊的文字，放大后仍可能辨认出修改痕迹
- 艺术字、手写体无同字可复用时，字体匹配只能接近原样
- PDF 导出为图片型 PDF，不保留文本层

## 从源码构建

```bash
cargo build --release                              # 命令行 / 本地服务版
cd src-tauri && cargo build --release              # 桌面版 (Tauri)
```

## 致谢

内容感知擦除思路提炼自 [PhotoCraft](https://github.com/storytold/photocraft)（MIT OR Apache-2.0）；ScanText 为自有实现，不包含其代码。识别与修复模型见 [CHANGELOG](CHANGELOG.md)。

## 免责声明

本软件仅供学习与研究使用。使用者应对其修改内容及用途负责，不得用于伪造证件、票据等违法用途。作者不对使用本软件产生的任何后果承担责任。

## 许可证

MIT OR Apache-2.0
