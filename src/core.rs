//! 摹字 MoType V2.1 - 图片/扫描件/PDF 文字替换,改后与原图融合
//! 流水线: 采样字色/背景/笔画/倾斜/辉光 -> 仅擦原字笔画掩膜(调和修复+纹理)
//! -> 超采样渲染新字(字重/字距/旋转/辉光匹配) -> 颗粒融合合成
//! 模块分工: core 采样/擦字/渲染/合成与本地服务, ocr 识别原文字,
//! gpu 擦字模型推理(失败回退 CPU), hand 手写页。拆开是为了
//! 识别/模型出问题时不拖垮替换主流程, 也方便单独测。
use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use image::{DynamicImage, ImageBuffer, Rgba};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
#[path = "gpu.rs"]
pub mod gpu;
#[path = "ocr.rs"]
pub mod ocr;
#[path = "hand.rs"]
pub mod hand;
#[path = "engine.rs"]
pub mod engine;

pub type Img = ImageBuffer<Rgba<u8>, Vec<u8>>;

#[derive(Clone, Copy, Debug, Default)]
pub struct BBox { pub x: i32, pub y: i32, pub w: i32, pub h: i32 }

/// 背景色模型: 主色 + 渐变平面 + 噪声/纹理统计。
/// 采样: 框外条带 + 框内字格间隙/四角多点,先以条带中位色为种子,
/// 只收与种子接近的像素(黑字/橙字/辉光等异色字自动排除),
/// 再对每通道做鲁棒平面拟合 color=c+gx*(x-cx)+gy*(y-cy),
/// 残差标准差即噪声/纹理强度。擦字补背景与回填边缘按位置取
/// bg_at(x,y) 融合,渐变/光照背景不再留单色色块。
#[derive(Debug, Clone)]
pub struct BgModel {
    pub color: [u8; 3], pub gx: [f32; 3], pub gy: [f32; 3],
    pub cx: f32, pub cy: f32, pub noise: f32, pub grad: f32,
    pub kind: &'static str, pub confidence: f32,
}
impl BgModel {
    pub fn flat(color: [u8; 3]) -> Self {
        BgModel { color, gx: [0.0; 3], gy: [0.0; 3], cx: 0.0, cy: 0.0,
            noise: 0.0, grad: 0.0, kind: "平坦纯色", confidence: 0.0 }
    }
    /// 位置 (x,y) 处的背景色(渐变平面预测)
    pub fn at(&self, x: i32, y: i32) -> [u8; 3] {
        let (dx, dy) = (x as f32 - self.cx, y as f32 - self.cy);
        let mut out = [0u8; 3];
        for i in 0..3 {
            out[i] = (self.color[i] as f32 + self.gx[i] * dx + self.gy[i] * dy)
                .clamp(0.0, 255.0) as u8;
        }
        out
    }
    pub fn at_f(&self, x: i32, y: i32) -> [f32; 3] {
        let (dx, dy) = (x as f32 - self.cx, y as f32 - self.cy);
        [self.color[0] as f32 + self.gx[0] * dx + self.gy[0] * dy,
         self.color[1] as f32 + self.gx[1] * dx + self.gy[1] * dy,
         self.color[2] as f32 + self.gx[2] * dx + self.gy[2] * dy]
    }
}

#[derive(Debug, Clone)]
pub struct Style {
    pub fg: [u8; 3], pub bg: [u8; 3], pub ink: BBox, pub bold: bool, pub softness: f32,
    pub stroke: f32, pub angle: f32, pub glow: f32, pub components: usize,
    pub bg_model: BgModel,
    /// 字色与背景色号差 Lab ΔE;边缘过渡带宽(px)/边缘梯度(清晰度)
    pub delta_e: f32, pub edge_w: f32, pub edge_grad: f32,
    /// 光照模型: 字面亮度梯度(每px相对变化 gx/gy)、高光方向由梯度定,
    /// 辉光强度 glow + 扩散半径 glow_radius(px)。实拍光线/广告牌发光时
    /// 改动字按位置光照渲染,不是整字一个死色号。
    pub light_gx: f32, pub light_gy: f32, pub glow_radius: f32,
}

#[derive(Debug, Clone)]
pub struct Params {
    pub size_pct: f32, pub dx: f32, pub dy: f32, pub tracking: Option<f32>, pub weight: Option<f32>,
    pub color: Option<[u8; 3]>, pub opacity: f32, pub blur: Option<f32>, pub rotate: Option<f32>,
    pub glow: Option<f32>, pub style: String, pub orig_text: String, pub align: String,
    /// 单字差异回退: 邻字墨迹中位宽/高/中心y/笔画。缺字时按邻字宽高比
    /// contain-fit(只允许有限各向异性),避免拿原差异字的窄墨迹宽压扁新字
    /// (如入->出:入窄出宽,旧逻辑把出压到入的宽度且拉满行高)。
    pub fit_w: Option<f32>, pub fit_h: Option<f32>, pub fit_cy: Option<f32>,
    pub fit_stroke: Option<f32>, pub fit_cx: Option<f32>,
    /// 整行自校准得到的横向拉伸系数(相对自然宽高比)与绘制裁剪区
    /// (裁剪区外像素逐字节不动,保证未改字零变化)
    pub fit_stretch: Option<f32>, pub clip: Option<BBox>,
    pub force_bold: Option<bool>,
    /// alpha 锐化阈值(整行校准): a'=clamp((a-t)/(1-2t)),匹配原图抗锯齿边缘灰度
    pub sharpen: Option<f32>,
    /// alpha 细化(整行校准): a=((a-erode)/(1-erode))^gamma*gain,上限防饱和。
    /// gain 顶饱和会让边缘整圈变实,笔画中位量着对、肉眼却明显粗。
    pub alpha_erode: Option<f32>, pub alpha_gamma: Option<f32>, pub alpha_gain: Option<f32>,
    /// 加速方式 auto|gpu|cpu。GPU 路径预留: ONNX Runtime DirectML(Windows优先)
    /// /CUDA/WebGPU 执行 LaMa 擦字 FP16/INT8 轻量模型;无模型/无GPU 时 CPU 算法照常。
    /// 设计门槛(产品定): 内存最低 4GB,GPU 加速档显存最低 2GB;
    /// 模型量化目标 INT8 约50-100MB/FP16 约100-200MB,分块推理控制在2GB显存内,
    /// 图片工作集与撤销/缓存(上限按256MB设计)在4GB内存内(均为预算估算,非实测)。
    pub accel: String,
    /// 整行字色/背景模型(单字格紧框辉光占多数时单格采样会反转,
    /// 必须用整行采样结果贯穿分析/擦除/回填)
    pub line_fg: Option<[u8;3]>, pub line_bg: Option<BgModel>,
    /// 质量档 auto|fluid|balanced|extreme(流畅/均衡/极致): 按客户配置分档缩放,
    /// 配置越高校准搜索越密、重试越多、超采样越高、处理像素上限越大。
    pub quality: String,
}

/// 分档质量参数(真实现): 最低档保证 4GB内存/2GB显存能跑,高档效果递增。
/// 擦字模型 MI-GAN 已打包,分档差在上下文/遍数与校准参数。
#[derive(Debug, Clone, Copy)]
pub struct QualityProfile {
    pub name: &'static str, pub label: &'static str,
    pub calib_cells: usize, pub grid: u8, pub retry_rounds: usize,
    pub max_pixels: u64, pub parallel: usize, pub supersample: f32,
    pub model: &'static str,
}
pub fn quality_profile(q: &str) -> QualityProfile {
    let name = match q {
        "fluid" | "balanced" | "extreme" => q,
        _ => { // auto: 前端已按内存/GPU检测传明确档;此处仅按核数兜底
            let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            if cores >= 8 { "extreme" } else if cores >= 4 { "balanced" } else { "fluid" }
        }
    };
    match name {
        "fluid" => QualityProfile { name: "fluid", label: "流畅",
            calib_cells: 3, grid: 0, retry_rounds: 1, max_pixels: 12_000_000,
            parallel: 1, supersample: 2.0, model: "MI-GAN 28MB小上下文" },
        "extreme" => QualityProfile { name: "extreme", label: "极致",
            calib_cells: 6, grid: 2, retry_rounds: 5, max_pixels: 48_000_000,
            parallel: 4, supersample: 4.0, model: "MI-GAN大上下文两遍" },
        _ => QualityProfile { name: "balanced", label: "均衡",
            calib_cells: 5, grid: 1, retry_rounds: 3, max_pixels: 24_000_000,
            parallel: 2, supersample: 3.0, model: "MI-GAN中上下文" },
    }
}
impl Default for Params {
    fn default() -> Self {
        Params { size_pct: 100.0, dx: 0.0, dy: 0.0, tracking: None, weight: None,
            color: None, opacity: 1.0, blur: None, rotate: None, glow: None,
            style: "auto".into(), orig_text: String::new(), align: "left".into(),
            fit_w: None, fit_h: None, fit_cy: None, fit_stroke: None, fit_cx: None,
            fit_stretch: None, clip: None, force_bold: None, sharpen: None,
            alpha_erode: None, alpha_gamma: None, alpha_gain: None, accel: "auto".into(), quality: "auto".into(),
            line_fg: None, line_bg: None }
    }
}

pub fn clamp(v: i32, lo: i32, hi: i32) -> i32 { v.max(lo).min(hi) }
pub fn dist2(a: [u8; 3], b: [u8; 3]) -> i32 {
    let (x, y, z) = (a[0] as i32 - b[0] as i32, a[1] as i32 - b[1] as i32, a[2] as i32 - b[2] as i32);
    x * x + y * y + z * z
}
pub fn median3(v: &[[u8; 3]]) -> [u8; 3] {
    if v.is_empty() { return [255, 255, 255]; }
    let mut out = [0u8; 3];
    for c in 0..3 {
        let mut ch: Vec<u8> = v.iter().map(|p| p[c]).collect();
        ch.sort_unstable();
        out[c] = ch[ch.len() / 2];
    }
    out
}
pub fn px(img: &Img, x: i32, y: i32) -> [u8; 3] {
    let x = clamp(x, 0, img.width() as i32 - 1) as u32;
    let y = clamp(y, 0, img.height() as i32 - 1) as u32;
    let p = img.get_pixel(x, y); [p[0], p[1], p[2]]
}
pub fn lum(p: [u8; 3]) -> f32 { 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32 }

/// 块相关噪声(JPEG/纸纹匹配): 照片噪声不是逐像素白噪声,JPEG 8x8 块
/// 与纸纹让相邻像素噪声相关。白噪声颗粒贴在改动区一眼假。
/// 值噪声: 4px 网格哈希随机值双线性插值(低频相关分量)+少量白噪声,
/// 按坐标确定性生成,重试/分档结果稳定,相邻像素连续。
pub fn grain_at(x: i32, y: i32, amp: f32) -> f32 {
    if amp <= 0.01 { return 0.0; }
    let hash = |gx: i32, gy: i32| -> f32 {
        let mut h = (gx as u32).wrapping_mul(374761393)
            .wrapping_add((gy as u32).wrapping_mul(668265263));
        h = (h ^ (h >> 13)).wrapping_mul(1274126177);
        ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0 - 0.5
    };
    let cell = 4.0f32;
    let (fx, fy) = (x as f32 / cell, y as f32 / cell);
    let (gx, gy) = (fx.floor() as i32, fy.floor() as i32);
    let (tx, ty) = (fx - gx as f32, fy - gy as f32);
    let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let low = hash(gx, gy) * (1.0 - sx) * (1.0 - sy)
        + hash(gx + 1, gy) * sx * (1.0 - sy)
        + hash(gx, gy + 1) * (1.0 - sx) * sy
        + hash(gx + 1, gy + 1) * sx * sy;
    let white = hash(x.wrapping_mul(31) + 7, y.wrapping_mul(17) + 3);
    // 低频分量方差小,放大补偿;总幅度约 amp
    (low * 1.7 + white * 0.45) * amp
}

/// Lab 色差 ΔE76: 字和背景肯定不同色,哪怕色号只差一点点,
/// 用 ΔE 放大对比检出(人眼/亮度差看不出的色相差也能分开)
pub fn delta_e_lab(a: [u8; 3], b: [u8; 3]) -> f32 {
    let lab = |p: [u8; 3]| -> [f32; 3] {
        let lin = |v: u8| { let x = v as f32 / 255.0;
            if x > 0.04045 { ((x + 0.055) / 1.055).powf(2.4) } else { x / 12.92 } };
        let (r, g, bl) = (lin(p[0]), lin(p[1]), lin(p[2]));
        let (x, y, z) = ((r * 0.4124 + g * 0.3576 + bl * 0.1805) / 0.95047,
                         r * 0.2126 + g * 0.7152 + bl * 0.0722,
                         (r * 0.0193 + g * 0.1192 + bl * 0.9505) / 1.08883);
        let f = |t: f32| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
        let (fx, fy, fz) = (f(x), f(y), f(z));
        [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
    };
    let (la, lb) = (lab(a), lab(b));
    (0..3).map(|i| (la[i] - lb[i]).powi(2)).sum::<f32>().sqrt()
}

/// 边缘过渡带宽与梯度: alpha 0.1-0.9 过渡像素数/墨迹边界长=带宽(px),
/// 带宽越小边界越清晰;梯度=边缘像素 alpha 邻差均值,越大越锐。
/// 发光/小字原图本身模糊时带宽天然大,匹配邻字而非硬锐化。
pub fn edge_stats_alpha(a: &[f32], w: usize, h: usize) -> (f32, f32) {
    if w == 0 || h == 0 || a.len() < w * h { return (0.0, 0.0); }
    let (mut trans, mut boundary, mut grad_sum, mut grad_n) = (0f32, 0f32, 0f32, 0f32);
    for y in 0..h { for x in 0..w {
        let v = a[y * w + x];
        if v > 0.1 && v < 0.9 { trans += 1.0; }
        if v > 0.5 {
            let edge = (x == 0 || a[y * w + x - 1] <= 0.5)
                || (x + 1 >= w || a[y * w + x + 1] <= 0.5)
                || (y == 0 || a[(y - 1) * w + x] <= 0.5)
                || (y + 1 >= h || a[(y + 1) * w + x] <= 0.5);
            if edge { boundary += 1.0; }
        }
        if v > 0.03 && v < 0.97 {
            if x + 1 < w { grad_sum += (a[y * w + x + 1] - v).abs(); grad_n += 1.0; }
            if y + 1 < h { grad_sum += (a[(y + 1) * w + x] - v).abs(); grad_n += 1.0; }
        }
    }}
    (if boundary > 0.0 { trans / boundary } else { 0.0 },
     if grad_n > 0.0 { grad_sum / grad_n } else { 0.0 })
}

/// 笔画宽度: 距离变换均值*4(长笔画截面三角分布)
pub fn stroke_of(mask: &[bool], w: usize, h: usize) -> f32 {
    if w == 0 || h == 0 { return 0.0; }
    let mut d = vec![0f32; w * h];
    for i in 0..w * h { if mask[i] { d[i] = 1e6; } }
    for y in 0..h { for x in 0..w {
        if d[y * w + x] == 0.0 { continue; }
        let mut m = d[y * w + x];
        if x > 0 { m = m.min(d[y * w + x - 1] + 1.0); }
        if y > 0 { m = m.min(d[(y - 1) * w + x] + 1.0); }
        if x > 0 && y > 0 { m = m.min(d[(y - 1) * w + x - 1] + 1.414); }
        if x + 1 < w && y > 0 { m = m.min(d[(y - 1) * w + x + 1] + 1.414); }
        d[y * w + x] = m;
    }}
    for y in (0..h).rev() { for x in (0..w).rev() {
        if d[y * w + x] == 0.0 { continue; }
        let mut m = d[y * w + x];
        if x + 1 < w { m = m.min(d[y * w + x + 1] + 1.0); }
        if y + 1 < h { m = m.min(d[(y + 1) * w + x] + 1.0); }
        if x + 1 < w && y + 1 < h { m = m.min(d[(y + 1) * w + x + 1] + 1.414); }
        if x > 0 && y + 1 < h { m = m.min(d[(y + 1) * w + x - 1] + 1.414); }
        d[y * w + x] = m;
    }}
    let (mut s, mut n) = (0f32, 0usize);
    for &v in &d { if v > 0.0 && v < 1e5 { s += v; n += 1; } }
    if n == 0 { 0.0 } else { 4.0 * s / n as f32 }
}

/// 背景色识别: 框外条带(上下左右各4px)+框内像素多点采样。
/// 种子=条带中位色;候选只收与种子色距近的像素,异色字(橙字)、
/// 黑字、辉光晕自动排除。两轮鲁棒平面拟合,第二轮按残差剔除离群点。
pub fn sample_bg_model(img: &Img, b: BBox) -> BgModel {
    let mut strip: Vec<[u8; 3]> = Vec::new();
    for dy in -4..=-1 { for x in b.x..b.x + b.w { strip.push(px(img, x, b.y + dy)); } }
    for dy in 0..=3 { for x in b.x..b.x + b.w { strip.push(px(img, x, b.y + b.h + dy)); } }
    for dx in -4..=-1 { for y in b.y..b.y + b.h { strip.push(px(img, b.x + dx, y)); } }
    for dx in 0..=3 { for y in b.y..b.y + b.h { strip.push(px(img, b.x + b.w + dx, y)); } }
    // 种子=上下条带中位色: 横排文字上下是行间背景,左右条带常是
    // 邻字笔画/辉光(小字格尤甚),拿左右做种子会把背景采成字色
    let seed = {
        // 实拍招牌: 框外条带常是柱子/绿牌/邻行,拿条带中位做种子会把
        // 白牌背景采成橙/暗色,整行墨迹框随之爆掉。背景在框内占多数,
        // 先取框内主导色簇(量化16)为种子,占比太低才回退条带中位。
        // 边框加权: 发光字紧框内白辉光可占多数,纯看框内主导色会把
        // 背景采成字色(办公吊牌翻车)。背景必在框边/角出现,边框像素
        // 权重x4,框内x1;白牌/截图白底边框亦为白,不受影响。
        let mut clusters: HashMap<(u8,u8,u8), (f32, Vec<[u8;3]>)> = HashMap::new();
        let mut inside_n = 0usize;
        for y in b.y-10..b.y+b.h+10 { for x in b.x-10..b.x+b.w+10 {
            if x<0||y<0||x>=img.width() as i32||y>=img.height() as i32 { continue; }
            let q=px(img,x,y);
            let inside = x>=b.x && x<b.x+b.w && y>=b.y && y<b.y+b.h;
            if inside { inside_n+=1; }
            let border = x<b.x+2 || x>=b.x+b.w-2 || y<b.y+2 || y>=b.y+b.h-2;
            let e=clusters.entry((q[0]/16,q[1]/16,q[2]/16)).or_insert((0.0,Vec::new()));
            e.0 += if !inside {2.0} else if border {2.0} else {1.0}; // 框外权重8会让海报墙邻帖黑底压过框内白底,背景反转;2.0保留发光吊牌暗底证据
            if inside { e.1.push(q); }
        }}
        // 边框洪泛种子: 背景与框边连通,字笔画是孤岛。海报黑粗字/
        // 菜单白字色簇集中,主导簇会把字色当背景反转;洪泛区中位
        // 才是真背景。辉光渐变泄漏进字时洪泛占比过高,回退主导簇。
        let flood_seed = {
            let (bw,bh)=(b.w.max(1) as usize,b.h.max(1) as usize);
            if bw*bh>400_000 { None } else {
                let mut seen=vec![false;bw*bh]; let mut stack:Vec<usize>=Vec::new();
                for x in 0..bw { stack.push(x); stack.push((bh-1)*bw+x); }
                for y in 0..bh { stack.push(y*bw); stack.push(y*bw+bw-1); }
                let mut region:Vec<[u8;3]>=Vec::new();
                while let Some(i)=stack.pop() {
                    if seen[i] { continue; } seen[i]=true;
                    let (x,y)=(i%bw,i/bw); let p=px(img,b.x+x as i32,b.y+y as i32);
                    region.push(p);
                    for (nx,ny) in [(x.wrapping_sub(1),y),(x+1,y),(x,y.wrapping_sub(1)),(x,y+1)] {
                        if nx<bw&&ny<bh&&!seen[ny*bw+nx] {
                            let q=px(img,b.x+nx as i32,b.y+ny as i32);
                            if dist2(p,q)<=900 { stack.push(ny*bw+nx); }
                        }
                    }
                }
                let frac=region.len() as f32/(bw*bh) as f32;
                if (0.08..=0.80).contains(&frac) && region.len()>=24 { Some(median3(&region)) } else { None }
            }
        };
        // 饱和底色先验: 蓝牌/彩色招牌底色饱和且占框内>=22%,边框洪泛
        // 易被白边框/白字带偏成浅色种子致字色背景反转;此时饱和簇为真背景
        let sat_seed = {
            // 聚合全部饱和像素(蓝底被量化拆成多簇,单簇占比不够)
            let mut sat_px: Vec<[u8;3]> = Vec::new();
            for y in b.y..b.y+b.h { for x in b.x..b.x+b.w {
                if x<0||y<0||x>=img.width() as i32||y>=img.height() as i32 { continue; }
                let q=px(img,x,y);
                if *q.iter().max().unwrap() as i32 - *q.iter().min().unwrap() as i32 >= 55 {
                    sat_px.push(q);
                }
            }}
            if inside_n>0 && sat_px.len() as f32 >= inside_n as f32*0.22 {
                // 眩光把蓝底洗成浅蓝,全饱和像素中位偏淡;取饱和度
                // 前40%中位更接近真底色,字色-背景色轴才不反转
                sat_px.sort_by_key(|q| -(*q.iter().max().unwrap() as i32 - *q.iter().min().unwrap() as i32));
                let k=(sat_px.len()*2/5).max(12).min(sat_px.len());
                Some(median3(&sat_px[..k]))
            } else { None }
        };
        if let Some(ss) = sat_seed.filter(|ss| flood_seed.map_or(true, |fs| {
            let fsat = *fs.iter().max().unwrap() as i32 - *fs.iter().min().unwrap() as i32;
            fsat < 40 && dist2(fs, *ss) > 2500
        })) { ss } else if let Some(fs)=flood_seed { fs } else {
        let dom = clusters.values().filter(|v| !v.1.is_empty())
            .max_by(|a,b| a.0.partial_cmp(&b.0).unwrap());
        match dom {
            Some(v) if inside_n>0 && v.1.len() as f32 >= inside_n as f32*0.15 => median3(&v.1),
            _ => {
                let mut tb: Vec<[u8; 3]> = Vec::new();
                for dy in -4..=-1 { for x in b.x..b.x + b.w { tb.push(px(img, x, b.y + dy)); } }
                for dy in 0..=3 { for x in b.x..b.x + b.w { tb.push(px(img, x, b.y + b.h + dy)); } }
                if tb.len() >= 12 { median3(&tb) } else { median3(&strip) }
            }
        }
        }
    };
    // 候选点: 条带 + 框内(步长按面积控制在约4000点内,大框不爆内存)
    let area = (b.w.max(1) * b.h.max(1)) as usize;
    let step = ((area as f32 / 4000.0).sqrt().ceil() as i32).max(1);
    let mut cand: Vec<(i32, i32, [u8; 3])> = Vec::new();
    let mut push_cand = |x: i32, y: i32, cand: &mut Vec<(i32, i32, [u8; 3])>| {
        if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 { return; }
        let p = px(img, x, y);
        // 与种子接近才算背景;阈值容忍渐变/光照(色距约40)又排除异色字
        if dist2(p, seed) <= 1600 { cand.push((x, y, p)); }
    };
    for dy in -4..=-1 { for x in (b.x..b.x + b.w).step_by(step as usize) { push_cand(x, b.y + dy, &mut cand); } }
    for dy in 0..=3 { for x in (b.x..b.x + b.w).step_by(step as usize) { push_cand(x, b.y + b.h + dy, &mut cand); } }
    for dx in -4..=-1 { for y in (b.y..b.y + b.h).step_by(step as usize) { push_cand(b.x + dx, y, &mut cand); } }
    for dx in 0..=3 { for y in (b.y..b.y + b.h).step_by(step as usize) { push_cand(b.x + b.w + dx, y, &mut cand); } }
    let mut y = b.y;
    while y < b.y + b.h {
        let mut x = b.x;
        while x < b.x + b.w { push_cand(x, y, &mut cand); x += step; }
        y += step;
    }
    if cand.len() < 12 { return BgModel::flat(seed); }
    let (cx, cy) = (b.x as f32 + b.w as f32 / 2.0, b.y as f32 + b.h as f32 / 2.0);
    // 平面拟合(正规方程 3x3,中心化坐标数值稳定)
    let fit = |pts: &[(i32, i32, [u8; 3])]| -> ([f32; 3], [f32; 3], [f32; 3]) {
        let (mut n, mut sx, mut sy, mut sxx, mut sxy, mut syy) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        let (mut sc, mut sxc, mut syc) = ([0f64; 3], [0f64; 3], [0f64; 3]);
        for &(x, y, p) in pts {
            let (dx, dy) = ((x as f32 - cx) as f64, (y as f32 - cy) as f64);
            n += 1.0; sx += dx; sy += dy; sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
            for i in 0..3 { sc[i] += p[i] as f64; sxc[i] += dx * p[i] as f64; syc[i] += dy * p[i] as f64; }
        }
        // 消元: 先中心化二阶矩
        let (cxx, cxy, cyy) = (sxx - sx * sx / n, sxy - sx * sy / n, syy - sy * sy / n);
        let det = cxx * cyy - cxy * cxy;
        let (mut c0, mut gx, mut gy) = ([0f32; 3], [0f32; 3], [0f32; 3]);
        for i in 0..3 {
            let mean = sc[i] / n;
            let (bx, by) = (sxc[i] - sx * mean, syc[i] - sy * mean);
            let (mut a, mut bb) = (0f64, 0f64);
            if det.abs() > 1.0 {
                a = (bx * cyy - by * cxy) / det;
                bb = (by * cxx - bx * cxy) / det;
            }
            // 梯度限幅: 每像素变化超2.5多半是采样污染(邻物边缘),钳制
            gx[i] = (a as f32).clamp(-2.5, 2.5);
            gy[i] = (bb as f32).clamp(-2.5, 2.5);
            c0[i] = (mean - a * sx / n - bb * sy / n) as f32;
        }
        (c0, gx, gy)
    };
    let resid = |pts: &[(i32, i32, [u8; 3])], c0: [f32; 3], gx: [f32; 3], gy: [f32; 3]| -> Vec<f32> {
        pts.iter().map(|&(x, y, p)| {
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            (0..3).map(|i| (p[i] as f32 - (c0[i] + gx[i] * dx + gy[i] * dy)).powi(2))
                .sum::<f32>().sqrt()
        }).collect()
    };
    let (c0, gx, gy) = fit(&cand);
    let r1 = resid(&cand, c0, gx, gy);
    let mut sorted = r1.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = sorted[sorted.len() / 2].max(1.0);
    let thresh = (mad * 4.0).max(14.0);
    let inliers: Vec<(i32, i32, [u8; 3])> = cand.iter().zip(&r1)
        .filter(|(_, &r)| r <= thresh).map(|(&p, _)| p).collect();
    let (pts, confidence) = if inliers.len() >= 12 {
        let conf = inliers.len() as f32 / cand.len() as f32;
        (inliers, conf)
    } else { (cand.clone(), 0.3) };
    let (c0, gx, gy) = fit(&pts);
    let r2 = resid(&pts, c0, gx, gy);
    let noise = (r2.iter().map(|r| r * r).sum::<f32>() / r2.len().max(1) as f32).sqrt() / 1.732;
    let grad = (0..3).map(|i| (gx[i] * gx[i] + gy[i] * gy[i]).sqrt())
        .fold(0f32, f32::max) * 10.0; // 每10px最大通道变化
    let color = [c0[0].clamp(0.0, 255.0) as u8, c0[1].clamp(0.0, 255.0) as u8,
                 c0[2].clamp(0.0, 255.0) as u8];
    let kind = if noise > 14.0 { "纹理" }
        else if grad > 6.0 { "渐变" }
        else if noise > 5.0 { "轻纹理" }
        else { "平坦纯色" };
    BgModel { color, gx, gy, cx, cy, noise, grad, kind, confidence }
}

/// 采样原文风格: 字色/背景/墨迹框/笔画/倾斜角/辉光/连通段数
pub fn analyze(img: &Img, b: BBox) -> (Style, Vec<bool>) { analyze_with(img,b,None) }
pub fn analyze_with(img: &Img, b: BBox, line: Option<([u8;3],&BgModel)>) -> (Style, Vec<bool>) {
    let mut ring = Vec::new();
    for d in 1..=4 {
        for x in b.x - d..=b.x + b.w + d {
            ring.push(px(img, x, b.y - d)); ring.push(px(img, x, b.y + b.h + d));
        }
        for y in b.y..=b.y + b.h {
            ring.push(px(img, b.x - d, y)); ring.push(px(img, b.x + b.w + d, y));
        }
    }
    let _ = &ring;
    // 背景色模型: 多点采样拟合主色+渐变+噪声(见 sample_bg_model),
    // bg 为框中心背景色,逐像素判断用 bg_model.at(x,y) 位置色
    let bg_model = line.map(|(_,m)| m.clone()).unwrap_or_else(|| sample_bg_model(img, b));
    let bg = bg_model.at(b.x+b.w/2, b.y+b.h/2);
    let (bw, bh) = (b.w.max(1) as usize, b.h.max(1) as usize);
    let mut mask = vec![false; bw * bh];
    let mut buckets: HashMap<(u8, u8, u8), Vec<[u8; 3]>> = HashMap::new();
    let (mut minx, mut miny, mut maxx, mut maxy) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    let (mut fg_n, mut mid_n, mut total) = (0usize, 0usize, 0usize);
    // 辉光估计: 框外近环与远环亮度差(发光字周围有光晕)
    let (mut near_l, mut near_n, mut far_l, mut far_n) = (0f32, 0usize, 0f32, 0usize);
    for d in 1..=8 {
        for x in b.x - d..=b.x + b.w + d {
            for y in [b.y - d, b.y + b.h + d] {
                let l = lum(px(img, x, y));
                if d <= 3 { near_l += l; near_n += 1; } else { far_l += l; far_n += 1; }
            }
        }
    }
    // 蓝底白字判定(见下方字色桶): 掩膜同步排除暗区阴影/牌外
    let blue_bg = bg[2] as i32 - bg[0] as i32 > 35 && bg[2] >= bg[1]
        && *bg.iter().max().unwrap() as i32 - *bg.iter().min().unwrap() as i32 >= 40;
    // 自适应阈值: 发光/模糊字的光晕不算墨迹核心
    let fg_thresh = {
        let mut ds: Vec<i32> = Vec::new();
        for y in b.y..b.y + b.h { for x in b.x..b.x + b.w {
            if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 { continue; }
            ds.push(dist2(px(img, x, y), bg_model.at(x, y)));
        }}
        ds.sort_unstable();
        let p95 = if ds.is_empty() { 0 } else { ds[(ds.len() as f32 * 0.95) as usize] };
        (p95 as f32 * if blue_bg { 0.16 } else { 0.32 }).max((bg_model.noise * 3.0).powi(2).clamp(100.0, 1600.0)) as i32
    };
    for y in b.y..b.y + b.h {
        for x in b.x..b.x + b.w {
            if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 { continue; }
            total += 1;
            let p = px(img, x, y);
            let d = dist2(p, bg_model.at(x, y));
            if (d > fg_thresh || (p[0] as i32 - p[1] as i32 > 18 && lum(p) < 175.0))
                && !(blue_bg && lum(p) < lum(bg) - 25.0) {
                fg_n += 1;
                if d < fg_thresh * 3 { mid_n += 1; }
                buckets.entry((p[0] / 24, p[1] / 24, p[2] / 24)).or_default().push(p);
                mask[(y - b.y) as usize * bw + (x - b.x) as usize] = true;
                minx = minx.min(x); miny = miny.min(y); maxx = maxx.max(x); maxy = maxy.max(y);
            }
        }
    }
    let mut best: Vec<[u8; 3]> = vec![[0, 0, 0]];
    let mut best_score = -1i64;
    // 蓝底白字(蓝底白字牌面/蓝招牌): B主导饱和底时字色在亮端,框内阴影/
    // 牌外暗区色距更大却不是字,按色距选桶会把字色采成深灰致
    // 替换字发黑错位。此时暗桶重罚,亮桶优先(黄底黑字B不主导,不受影响)
    for (_, v) in &buckets {
        let m = median3(v);
        let mut score = v.len() as i64 * (dist2(m, bg) as i64).min(30000) / 1000;
        if blue_bg && lum(m) < lum(bg) - 25.0 { score /= 12; }
        if score > best_score { best_score = score; best = v.clone(); }
    }
    // 墨色取字芯分位: 桶中位会被格线/纹理/抗锯齿边缘拉灰(手写本绿格线
    // 像素多,桶选出橄榄灰;书法墨色发灰同理)。取与背景色差最大的
    // 前20%像素中位=字芯色号;仅当其色差明显大于桶中位时采用,
    // 防把阴影/异物当字色。整行混排色由 line_fg 传入,不受影响。
    let fg_bucket = median3(&best);
    let fg_core = {
        let mut cand: Vec<(i32,[u8;3])> = Vec::new();
        for y in b.y..b.y+b.h { for x in b.x..b.x+b.w {
            if x<0||y<0||x>=img.width() as i32||y>=img.height() as i32 { continue; }
            if mask[(y-b.y) as usize*bw+(x-b.x) as usize] {
                let p=px(img,x,y);
                if blue_bg && lum(p) < lum(bg) - 25.0 { continue; }
                cand.push((dist2(p,bg_model.at(x,y)),p));
            }
        }}
        if cand.len()>=24 {
            cand.sort_by(|a,b| b.0.cmp(&a.0));
            let k=(cand.len()/5).max(12);
            median3(&cand[..k].iter().map(|c|c.1).collect::<Vec<_>>())
        } else { fg_bucket }
    };
    let fg_auto = if dist2(fg_core,bg) > dist2(fg_bucket,bg)*6/5 { fg_core } else { fg_bucket };
    let fg = line.map(|(f,_)| f).unwrap_or(fg_auto);
    let ink = if maxx >= minx {
        BBox { x: minx, y: miny, w: maxx - minx + 1, h: maxy - miny + 1 }
    } else { b };
    // 倾斜角: 每列墨迹质心 y 对 x 线性回归(仅墨迹列足够多时)
    let (mut sx, mut sy, mut sxx, mut sxy, mut sn) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let mut components = 0usize;
    let mut in_comp = false;
    for cx in 0..bw {
        let (mut cy_sum, mut cy_n) = (0f64, 0f64);
        for cy in 0..bh {
            if mask[cy * bw + cx] { cy_sum += cy as f64; cy_n += 1.0; }
        }
        if cy_n > 0.0 {
            if !in_comp { components += 1; in_comp = true; }
            let (x, y) = (cx as f64, cy_sum / cy_n);
            sx += x; sy += y; sxx += x * x; sxy += x * y; sn += 1.0;
        } else { in_comp = false; }
    }
    // 倾斜置信度: 列质心回归的 R²。字形本身不对称(钩/子等)会让质心
    // 随 x 系统漂移,小样本/截图类尤其容易误判出几度倾斜;R² 低说明
    // 质心漂移不是整行倾斜造成的,低置信直接不倾斜。
    let (mut angle, mut r2) = (0f32, 0f64);
    if sn > 12.0 {
        let den = sn * sxx - sx * sx;
        if den.abs() > 1.0 {
            let slope = (sn * sxy - sx * sy) / den;
            angle = (slope.atan() * 180.0 / std::f64::consts::PI) as f32;
            // R² = 相关系数平方
            let mut syy = 0f64;
            for cx in 0..bw {
                let (mut cy_sum, mut cy_n) = (0f64, 0f64);
                for cy in 0..bh {
                    if mask[cy * bw + cx] { cy_sum += cy as f64; cy_n += 1.0; }
                }
                if cy_n > 0.0 { let y = cy_sum / cy_n; syy += y * y; }
            }
            let cov = sn * sxy - sx * sy;
            let var_y = sn * syy - sy * sy;
            if var_y > 1.0 { r2 = (cov * cov) / (den * var_y); }
        }
    }
    // 干净大字(截图/印刷): 倾斜须有强证据,否则按水平处理
    let clean_big = ink.h >= 34 && dist2(fg, bg) > 20000;
    let angle = if angle.abs() < 0.4 || angle.abs() > 12.0 || r2 < 0.45
        || (clean_big && r2 < 0.80) || (angle.abs() > 4.0 && r2 < 0.85) {
        0.0
    } else { angle };
    let glow = if near_n > 0 && far_n > 0 {
        ((near_l / near_n as f32) - (far_l / far_n as f32)).clamp(0.0, 80.0) / 80.0
    } else { 0.0 };
    let ratio = if total > 0 { fg_n as f32 / total as f32 } else { 0.0 };
    let mut bg_model = bg_model;
    if lum(bg) < 120.0 && lum(fg) > 200.0 { bg_model.kind = "发光暗底"; }
    // 色号差与边界清晰度: alpha 按字色-背景色轴投影逐像素反推
    let (delta_e, edge_w, edge_grad) = {
        let axis = [fg[0] as f32 - bg[0] as f32, fg[1] as f32 - bg[1] as f32,
                    fg[2] as f32 - bg[2] as f32];
        let denom = (axis[0]*axis[0] + axis[1]*axis[1] + axis[2]*axis[2]).max(1.0);
        let mut alpha = vec![0f32; bw * bh];
        for y in 0..bh { for x in 0..bw {
            let (gx, gy) = (b.x + x as i32, b.y + y as i32);
            if gx < 0 || gy < 0 || gx >= img.width() as i32 || gy >= img.height() as i32 { continue; }
            let p = px(img, gx, gy);
            let bg_at = bg_model.at(gx, gy);
            alpha[y * bw + x] = (((p[0] as f32 - bg_at[0] as f32) * axis[0]
                + (p[1] as f32 - bg_at[1] as f32) * axis[1]
                + (p[2] as f32 - bg_at[2] as f32) * axis[2]) / denom).clamp(0.0, 1.0);
        }}
        let (ew, eg) = edge_stats_alpha(&alpha, bw, bh);
        (delta_e_lab(fg, bg), ew, eg)
    };
    // 光照梯度: 墨迹像素亮度对位置回归(字面受光/发光不均),
    // 限幅防字形不对称误判;辉光半径由边缘带宽+柔边估计
    let (light_gx, light_gy) = {
        let (mut n, mut sx, mut sy, mut sl, mut sxx, mut syy, mut sxl, mut syl) =
            (0f64,0f64,0f64,0f64,0f64,0f64,0f64,0f64);
        for y in b.y..b.y+b.h { for x in b.x..b.x+b.w {
            if x<0||y<0||x>=img.width() as i32||y>=img.height() as i32 { continue; }
            if !mask[(y-b.y) as usize*bw+(x-b.x) as usize] { continue; }
            let (dx,dy,l)=((x-ink.x) as f64,(y-ink.y) as f64,lum(px(img,x,y)) as f64);
            n+=1.0;sx+=dx;sy+=dy;sl+=l;sxx+=dx*dx;syy+=dy*dy;sxl+=dx*l;syl+=dy*l;
        }}
        let grad=|sxy:f64,sx_:f64,sxx_:f64| -> f32 {
            if n<20.0 { return 0.0; }
            let den=n*sxx_-sx_*sx_; if den.abs()<1.0 { return 0.0; }
            let mean=(sl/n).max(20.0);
            (((n*sxy-sx_*sl)/den)/mean).clamp(-0.012,0.012) as f32
        };
        (grad(sxl,sx,sxx), grad(syl,sy,syy))
    };
    let glow_radius = (edge_w*1.6 + if lum(fg)>200.0 && lum(bg)<120.0 {1.2} else {0.0}).clamp(0.0,6.0);
    (Style {
        fg, bg, ink, bold: ratio > 0.22, bg_model,
        light_gx, light_gy, glow_radius,
        softness: if fg_n > 0 { mid_n as f32 / fg_n as f32 } else { 0.0 },
        stroke: stroke_of(&mask, bw, bh), angle, glow, components,
        delta_e, edge_w, edge_grad,
    }, mask)
}

/// 单字边缘吸附(PS 磁性套索的自动化): 逐像素按字色-背景色轴投影
/// alpha,连通域聚类只取主字簇。框选面积过大含下行/小字/logo 时,
/// 整格墨迹框会把它们全算进来(年年首字糊到体检、办公出字被小字
/// 撑大压低);吸附后字格只包目标字。发光字辉光桥连主行与小字,
/// 低阈值连通域高度超方形先验时逐级抬阈值断桥(办公 alpha0.65
/// 主行 y691 h13 与小字 y704 分离)。返回主字簇墨迹框。
pub fn snap_ink(img: &Img, cell: BBox, fg: [u8;3], bg_model: &BgModel) -> Option<BBox> {
    let (bw,bh)=(cell.w.max(1) as usize, cell.h.max(1) as usize);
    let axis=[fg[0] as f32-bg_model.color[0] as f32,
              fg[1] as f32-bg_model.color[1] as f32,
              fg[2] as f32-bg_model.color[2] as f32];
    let denom=(axis[0]*axis[0]+axis[1]*axis[1]+axis[2]*axis[2]).max(1.0);
    let mut alpha=vec![0f32;bw*bh];
    for y in 0..bh { for x in 0..bw {
        let (gx,gy)=(cell.x+x as i32,cell.y+y as i32);
        if gx<0||gy<0||gx>=img.width() as i32||gy>=img.height() as i32 { continue; }
        let p=px(img,gx,gy); let b=bg_model.at(gx,gy);
        alpha[y*bw+x]=(((p[0] as f32-b[0] as f32)*axis[0]
            +(p[1] as f32-b[1] as f32)*axis[1]
            +(p[2] as f32-b[2] as f32)*axis[2])/denom).clamp(0.0,1.0);
    }}
    let mut fallback: Option<BBox>=None;
    for thr in [0.42f32,0.55,0.68] {
        // 8 连通域
        let mut seen=vec![false;bw*bh];
        let mut comps:Vec<(usize,BBox,f32)>=Vec::new(); // 面积,框,质心y
        for start in 0..bw*bh {
            if alpha[start]<=thr||seen[start] { continue; }
            let mut stack=vec![start]; seen[start]=true;
            let (mut n,mut x0,mut y0,mut x1,mut y1,mut sy)=(0usize,usize::MAX,usize::MAX,0usize,0usize,0f32);
            while let Some(i)=stack.pop() {
                let (x,y)=(i%bw,i/bw); n+=1; sy+=y as f32;
                x0=x0.min(x);y0=y0.min(y);x1=x1.max(x);y1=y1.max(y);
                for dy in -1i32..=1 { for dx in -1i32..=1 {
                    let (nx,ny)=(x as i32+dx,y as i32+dy);
                    if nx>=0&&ny>=0&&(nx as usize)<bw&&(ny as usize)<bh {
                        let ni=ny as usize*bw+nx as usize;
                        if alpha[ni]>thr&&!seen[ni] { seen[ni]=true; stack.push(ni); }
                    }
                }}
            }
            if n>=3 { comps.push((n,BBox{x:cell.x+x0 as i32,y:cell.y+y0 as i32,
                w:(x1-x0+1) as i32,h:(y1-y0+1) as i32},sy/n as f32)); }
        }
        if comps.is_empty() { continue; }
        // 按质心y聚类(多笔画字各部件质心接近;下行/logo质心远离)
        comps.sort_by(|a,b| b.0.cmp(&a.0));
        let seed_cy=comps[0].2;
        let tol=(bh as f32*0.30).max(4.0);
        let cluster:Vec<&(usize,BBox,f32)>=comps.iter()
            .filter(|c| (c.2-seed_cy).abs()<=tol).collect();
        let (mut x0,mut y0,mut x1,mut y1)=(i32::MAX,i32::MAX,i32::MIN,i32::MIN);
        for c in &cluster {
            x0=x0.min(c.1.x);y0=y0.min(c.1.y);
            x1=x1.max(c.1.x+c.1.w-1);y1=y1.max(c.1.y+c.1.h-1);
        }
        let bb=BBox{x:x0,y:y0,w:x1-x0+1,h:y1-y0+1};
        if fallback.is_none() { fallback=Some(bb); }
        // 方形先验: 主字高不应远超字格宽;超了说明辉光桥连着下行,抬阈值
        if bb.h as f32 <= cell.w as f32*1.02+1.0 { return Some(bb); }
    }
    fallback
}

pub fn dilate(mask: &[bool], w: usize, h: usize, r: i32) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h as i32 { for x in 0..w as i32 {
        if !mask[y as usize * w + x as usize] { continue; }
        for dy in -r..=r { for dx in -r..=r {
            let (xx, yy) = (x + dx, y + dy);
            if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                out[yy as usize * w + xx as usize] = true;
            }
        }}
    }}
    out
}

/// 只擦原字笔画: 掩膜内调和修复(四边 Coons 初始化+扩散迭代)+纹理高频回填,
/// 掩膜外像素一律不动(表格线/照片纹理保留,融合关键)
pub fn erase(img: &mut Img, b: BBox, fg_mask: &[bool], line: Option<([u8;3],&BgModel)>) {
    // 辉光膨胀量: Colab T4合成标定 dilate≈3*sigma_glow≈1.7*衰减半径,
    // 真图按估半径缩放并钳制;洞硬边界在字格+2px内,不伤邻字图标。
    let (st,_) = analyze_with(img,b,line);
    let base = if b.h > 40 { 4 } else if b.h > 24 { 3 } else { 2 };
    let dil = if st.glow_radius > 0.8 {
        ((1.7*st.glow_radius).round() as i32).clamp(base, 7)
    } else { base };
    // 构建24饱和底(蓝牌/彩招牌)模糊残留伸出笔画外更远,膨胀+2
    let sat = st.bg.iter().max().unwrap().saturating_sub(*st.bg.iter().min().unwrap());
    let dil = if sat > 60 { (dil + 2).min(8) } else { dil };
    erase_dilate(img, b, fg_mask, dil, line);
}
/// 内容感知填充(提炼自 PhotoCraft crates/algo 的 content_aware/inpaint
/// 思路,MIT OR Apache-2.0,见 README 致谢;此处为 摹字 MoType 自有实现,
/// 不依赖 PhotoCraft 代码): 边界优先的 exemplar patch 填充,
/// 源 patch 必须全为已知像素,防把邻字笔画抄进洞里。
/// 纹理背景(照片/招牌光照渐变)比调和扩散更能续上纹理;
/// 平坦背景仍走调和修复,更快更干净。
pub fn content_aware_fill(img: &mut Img, hole_pts: &[(i32, i32)], fg: [u8; 3], bg: [u8; 3]) -> bool {
    if hole_pts.is_empty() || hole_pts.len() > 14000 { return false; }
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for &(x, y) in hole_pts {
        x0 = x0.min(x); y0 = y0.min(y); x1 = x1.max(x); y1 = y1.max(y);
    }
    let margin = 56;
    x0 = (x0 - margin).max(0); y0 = (y0 - margin).max(0);
    x1 = (x1 + margin).min(img.width() as i32 - 1);
    y1 = (y1 + margin).min(img.height() as i32 - 1);
    let (w, h) = ((x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
    if w < 12 || h < 12 { return false; }
    let mut known = vec![true; w * h];
    for &(x, y) in hole_pts {
        if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
            known[(y - y0) as usize * w + (x - x0) as usize] = false;
        }
    }
    let mut buf: Vec<[f32; 3]> = (0..w * h).map(|i| {
        let p = px(img, x0 + (i % w) as i32, y0 + (i / w) as i32);
        [p[0] as f32, p[1] as f32, p[2] as f32]
    }).collect();
    // 源排除: 含字色像素的 patch 禁用,防把邻字/图标笔画抄进洞
    // (PhotoCraft 版同样排除亮字像素;不排除时招牌图会抄入图标)
    let axis = [fg[0] as f32 - bg[0] as f32, fg[1] as f32 - bg[1] as f32,
                fg[2] as f32 - bg[2] as f32];
    let denom = (axis[0]*axis[0] + axis[1]*axis[1] + axis[2]*axis[2]).max(1.0);
    let fg_like: Vec<bool> = buf.iter().map(|c| {
        let t = ((c[0] - bg[0] as f32) * axis[0] + (c[1] - bg[1] as f32) * axis[1]
            + (c[2] - bg[2] as f32) * axis[2]) / denom;
        t > 0.32
    }).collect();
    const R: i32 = 2; // 5x5 patch
    let mut remaining = known.iter().filter(|&&k| !k).count();
    let mut guard = 0usize;
    while remaining > 0 {
        guard += 1;
        if guard > remaining + 4000 { return false; }
        // 边界优先: 未知像素中已知邻居最多者先填(结构先行)
        let (mut bx, mut by, mut best_n) = (-1i32, -1i32, -1i32);
        for y in 0..h as i32 { for x in 0..w as i32 {
            if known[y as usize * w + x as usize] { continue; }
            let mut cnt = 0i32;
            for dy in -R..=R { for dx in -R..=R {
                let (xx, yy) = (x + dx, y + dy);
                if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h
                    && known[yy as usize * w + xx as usize] { cnt += 1; }
            }}
            if cnt > best_n { best_n = cnt; bx = x; by = y; }
        }}
        if bx < 0 { break; }
        // 搜索最佳源 patch(全已知,步长2,SSD 只比已知像素)
        let (mut sx, mut sy, mut best_ssd) = (-1i32, -1i32, f32::MAX);
        let mut cy = R;
        while cy < h as i32 - R {
            let mut cx = R;
            while cx < w as i32 - R {
                let mut all_known = true;
                for dy in -R..=R { for dx in -R..=R {
                    let si = (cy + dy) as usize * w + (cx + dx) as usize;
                    if !known[si] || fg_like[si] {
                        all_known = false; break;
                    }
                } if !all_known { break; } }
                if all_known {
                    let (mut ssd, mut cnt) = (0f32, 0f32);
                    for dy in -R..=R { for dx in -R..=R {
                        let (tx, ty) = (bx + dx, by + dy);
                        if tx < 0 || ty < 0 || tx as usize >= w || ty as usize >= h { continue; }
                        if !known[ty as usize * w + tx as usize] { continue; }
                        let a = buf[ty as usize * w + tx as usize];
                        let bcol = buf[(cy + dy) as usize * w + (cx + dx) as usize];
                        ssd += (a[0]-bcol[0]).powi(2) + (a[1]-bcol[1]).powi(2)
                            + (a[2]-bcol[2]).powi(2);
                        cnt += 1.0;
                    }}
                    if cnt > 0.0 {
                        let score = ssd / cnt;
                        if score < best_ssd { best_ssd = score; sx = cx; sy = cy; }
                    }
                }
                cx += 2;
            }
            cy += 2;
        }
        if sx < 0 { return false; }
        for dy in -R..=R { for dx in -R..=R {
            let (tx, ty) = (bx + dx, by + dy);
            if tx < 0 || ty < 0 || tx as usize >= w || ty as usize >= h { continue; }
            let ti = ty as usize * w + tx as usize;
            if !known[ti] {
                buf[ti] = buf[(sy + dy) as usize * w + (sx + dx) as usize];
                known[ti] = true;
                remaining -= 1;
            }
        }}
    }
    for &(x, y) in hole_pts {
        if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
            let c = buf[(y - y0) as usize * w + (x - x0) as usize];
            img.put_pixel(x as u32, y as u32, Rgba([
                c[0].clamp(0.0, 255.0) as u8, c[1].clamp(0.0, 255.0) as u8,
                c[2].clamp(0.0, 255.0) as u8, 255]));
        }
    }
    true
}

/// 擦后残留二遍清扫(构建19): 填充后逐像素复查洞邻域,仍呈字色的
/// 像素(蓝底白字牌面白字4残留/发光辉光环)按位置背景平面重涂。只在洞膨胀
/// 3px且字格+2px内,不伤邻字;新字在擦除后绘制,不受影响。
fn residue_sweep(img: &mut Img, b: BBox, hole: &[bool], w: usize, h: usize,
                 x0: i32, y0: i32, line: Option<([u8;3],&BgModel)>) {
    let (est, _) = analyze_with(img, b, line);
    let axis = [est.fg[0] as f32-est.bg[0] as f32, est.fg[1] as f32-est.bg[1] as f32,
                est.fg[2] as f32-est.bg[2] as f32];
    let denom = (axis[0]*axis[0]+axis[1]*axis[1]+axis[2]*axis[2]).max(1.0);
    if denom < 900.0 { return; } // 字色背景太接近不硬清
    // 构建24: 饱和底(蓝牌)原字辉光/模糊残留常伸出洞外2-3px
    // (末字右缘残留),清扫邻域扩到3px;连通域筛选防误清填充渐变
    let sat0 = est.bg.iter().max().unwrap().saturating_sub(*est.bg.iter().min().unwrap());
    let near = dilate(hole, w, h, if sat0 > 60 { 3 } else { 2 });
    // 先收集残留点,再扩散重涂(邻域非残留像素调和填充+平面混合),
    // 平面直涂会在渐变/眩光背景上成色块(蓝底白字牌面融合差根因之一)
    let mut residue = vec![false; w * h];
    for y in 0..h { for x in 0..w {
        if !near[y*w+x] { continue; }
        let (gx, gy) = (x0 + x as i32, y0 + y as i32);
        let mgn = if sat0 > 60 { 3 } else { 2 };
        if gx < b.x-mgn || gx >= b.x+b.w+mgn || gy < b.y-mgn || gy >= b.y+b.h+mgn { continue; }
        if gx < 0 || gy < 0 || gx >= img.width() as i32 || gy >= img.height() as i32 { continue; }
        let p = px(img, gx, gy); let bg_at = est.bg_model.at(gx, gy);
        let t = ((p[0] as f32-bg_at[0] as f32)*axis[0] + (p[1] as f32-bg_at[1] as f32)*axis[1]
            + (p[2] as f32-bg_at[2] as f32)*axis[2]) / denom;
        // 构建22: 饱和底残留白字t常0.6-0.8,0.82清不掉;0.58全清会把
        // MI-GAN填充渐变涂成矩形(构建21实测)。改连通域筛选:候选
        // thr0.62只清与洞芯相连的笔画形组件(填充率<0.78/面积受限),
        // 大面积实心渐变组件保留;平坦底保持0.82直清
        let sat = est.bg.iter().max().unwrap().saturating_sub(*est.bg.iter().min().unwrap());
        // 自研背景恢复(办公吊牌实测): 发光暗底浅色辉光残留 t 仅
        // 0.03-0.20,0.82 阈值全漏、板上留浅色像素。发光暗底降到
        // 0.10 迭代清扫(洞邻域内+字格硬边界,不伤邻字),原型验证
        // 残留像素 2447->0;饱和底/平坦底保持原阈值防色块回归。
        let glow_dark = lum(est.fg) > 200.0 && lum(est.bg) < 120.0;
        let thr = if glow_dark { 0.10 } else if sat > 60 { 0.62 } else { 0.82 };
        if t > thr { residue[y*w+x] = true; }
    }}
    if !residue.iter().any(|&v| v) { return; }
    {   // 连通域筛选(饱和底): 只保留触洞芯的笔画形残留
        let sat = est.bg.iter().max().unwrap().saturating_sub(*est.bg.iter().min().unwrap());
        if sat > 60 {
            let core = dilate(hole, w, h, 1);
            let hole_area = hole.iter().filter(|&&v| v).count().max(1);
            let mut seen = vec![false; w*h];
            for start in 0..w*h {
                if !residue[start] || seen[start] { continue; }
                let mut stack = vec![start]; seen[start] = true;
                let mut comp = Vec::new();
                let (mut x0c, mut x1c, mut y0c, mut y1c) = (usize::MAX, 0usize, usize::MAX, 0usize);
                let mut touches = false;
                while let Some(i) = stack.pop() {
                    comp.push(i);
                    let (x, y) = (i % w, i / w);
                    x0c = x0c.min(x); x1c = x1c.max(x); y0c = y0c.min(y); y1c = y1c.max(y);
                    if core[i] { touches = true; }
                    for (nx, ny) in [(x.wrapping_sub(1),y),(x+1,y),(x,y.wrapping_sub(1)),(x,y+1)] {
                        if nx < w && ny < h { let ni = ny*w+nx;
                            if residue[ni] && !seen[ni] { seen[ni] = true; stack.push(ni); } }
                    }
                }
                let bbox_area = ((x1c+1-x0c)*(y1c+1-y0c)).max(1) as f32;
                let fill = comp.len() as f32 / bbox_area;
                let keep = touches && fill < 0.78 && comp.len() <= hole_area;
                if !keep { for i in comp { residue[i] = false; } }
            }
            if !residue.iter().any(|&v| v) { return; }
        }
    }
    let mut buf: Vec<[f32;3]> = (0..w*h).map(|i| {
        let p = px(img, x0 + (i % w) as i32, y0 + (i / w) as i32);
        [p[0] as f32, p[1] as f32, p[2] as f32]
    }).collect();
    for y in 0..h { for x in 0..w {
        if residue[y*w+x] {
            let plane = est.bg_model.at_f(x0 + x as i32, y0 + y as i32);
            buf[y*w+x] = [plane[0], plane[1], plane[2]];
        }
    }}
    for _ in 0..120 {
        let src = buf.clone();
        for y in 1..h-1 { for x in 1..w-1 {
            if !residue[y*w+x] { continue; }
            for c in 0..3 {
                buf[y*w+x][c] = (src[(y-1)*w+x][c] + src[(y+1)*w+x][c]
                    + src[y*w+x-1][c] + src[y*w+x+1][c]) * 0.25;
            }
        }}
    }
    for y in 0..h { for x in 0..w {
        if !residue[y*w+x] { continue; }
        let (gx, gy) = (x0 + x as i32, y0 + y as i32);
        if gx < 0 || gy < 0 || gx >= img.width() as i32 || gy >= img.height() as i32 { continue; }
        // 构建26残留重涂颗粒与擦除同口径: 发光暗底限幅1.8防斑驳补丁
        let gamp = if lum(est.fg) > 200.0 && lum(est.bg) < 120.0 {
            (est.bg_model.noise * 0.35).clamp(0.3, 1.8)
        } else { (est.bg_model.noise * 0.9).clamp(0.15, 5.0) };
        let g = grain_at(gx, gy, gamp);
        img.put_pixel(gx as u32, gy as u32, Rgba([
            (buf[y*w+x][0]+g).clamp(0.0,255.0) as u8,
            (buf[y*w+x][1]+g).clamp(0.0,255.0) as u8,
            (buf[y*w+x][2]+g).clamp(0.0,255.0) as u8, 255]));
    }}
}

pub fn erase_dilate(img: &mut Img, b: BBox, fg_mask: &[bool], dil_r: i32, line: Option<([u8;3],&BgModel)>) {
    let pad = 6;
    let (x0, y0) = (b.x - pad, b.y - pad);
    let (w, h) = ((b.w + pad * 2).max(1) as usize, (b.h + pad * 2).max(1) as usize);
    // 剔除上下行窜入字格边缘的笔画碎片(贴边小高度连通域),别擦邻行
    let fg_mask_owned: Vec<bool> = {
        let (bw, bh) = (b.w.max(1) as usize, b.h.max(1) as usize);
        let mut m = fg_mask.to_vec();
        let mut seen = vec![false; bw * bh];
        for start in 0..bw * bh {
            if !m[start] || seen[start] { continue; }
            let mut stack = vec![start];
            seen[start] = true;
            let mut comp = Vec::new();
            let (mut miny, mut maxy, mut sumy) = (usize::MAX, 0usize, 0usize);
            while let Some(i) = stack.pop() {
                comp.push(i);
                let (x, y) = (i % bw, i / bw);
                miny = miny.min(y); maxy = maxy.max(y); sumy += y;
                for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                    if nx < bw && ny < bh {
                        let ni = ny * bw + nx;
                        if m[ni] && !seen[ni] { seen[ni] = true; stack.push(ni); }
                    }
                }
            }
            let ch = maxy + 1 - miny;
            let cy = sumy as f32 / comp.len() as f32;
            let sliver = (maxy == bh - 1 && (ch as f32) < bh as f32 * 0.22 && cy > bh as f32 * 0.82)
                || (miny == 0 && (ch as f32) < bh as f32 * 0.22 && cy < bh as f32 * 0.18);
            if sliver { for i in comp { m[i] = false; } }
        }
        m
    };
    let fg_mask = &fg_mask_owned[..];
    // 洞在扩展画布上膨胀: 笔画光晕常伸出字格边缘,格内膨胀会被边界截断留残点
    let mut expanded = vec![false; w * h];
    for y in 0..b.h.max(1) as usize { for x in 0..b.w.max(1) as usize {
        if fg_mask[y * b.w.max(1) as usize + x] {
            expanded[(y + pad as usize) * w + x + pad as usize] = true;
        }
    }}
    // 擦除残留复查: fg_mask 阈值偏高时旧字边缘/辉光环不在掩膜内,
    // 膨胀后仍残留叠字(霓虹小/海报信)。按色号差逐像素复查:
    // 与背景模型投影 alpha>0.16 且在原笔画膨胀邻域内的像素并入洞,
    // 只吃与旧字相连的残留,不吃远处邻字/图标。
    {
        let (est,_) = analyze_with(img, b, line);
        let axis=[est.fg[0] as f32-est.bg[0] as f32,est.fg[1] as f32-est.bg[1] as f32,est.fg[2] as f32-est.bg[2] as f32];
        let denom=(axis[0]*axis[0]+axis[1]*axis[1]+axis[2]*axis[2]).max(1.0);
        let near = dilate(&expanded, w, h, dil_r+4);
        for y in 0..h { for x in 0..w {
            if !near[y*w+x] || expanded[y*w+x] { continue; }
            let (gx,gy)=(x0+x as i32,y0+y as i32);
            if gx<b.x||gx>=b.x+b.w||gy<b.y||gy>=b.y+b.h { continue; }
            let p=px(img,gx,gy); let bg_at=est.bg_model.at(gx,gy);
            let t=((p[0] as f32-bg_at[0] as f32)*axis[0]+(p[1] as f32-bg_at[1] as f32)*axis[1]
                +(p[2] as f32-bg_at[2] as f32)*axis[2])/denom;
            let thr=if lum(est.fg)>200.0&&lum(est.bg)<120.0 {0.03} else {0.16}; // 发光辉光尾 t0.03起并入洞,浅色残留不漏(办公吊牌实测)
            if t>thr { expanded[y*w+x]=true; }
        }}
    }
    let mut hole = dilate(&expanded, w, h, dil_r);
    // 硬边界: 擦除洞只许出字格2px,膨胀再大也不许伤邻字/下一行/图标
    for y in 0..h { for x in 0..w {
        let (gx,gy)=(x0+x as i32,y0+y as i32);
        if gx < b.x-2 || gx >= b.x+b.w+2 || gy < b.y-2 || gy >= b.y+b.h+2 {
            hole[y*w+x]=false;
        }
    }}
    // 若掩膜为空(没采到字),整框擦除
    if !hole.iter().any(|&v| v) {
        for y in pad as usize..h - pad as usize { for x in pad as usize..w - pad as usize {
            hole[y * w + x] = true;
        }}
    }
    // 纹理背景走内容感知填充,平坦背景走调和修复:
    // 只看洞外环中非字色像素的标准差判背景纹理。把邻字笔画算进
    // 纹理会让白牌/气泡误触发内容感知,抄入邻字碎片毁图。
    {
        let (est, _) = analyze_with(img, b, line);
        let axis = [est.fg[0] as f32 - est.bg[0] as f32,
                    est.fg[1] as f32 - est.bg[1] as f32,
                    est.fg[2] as f32 - est.bg[2] as f32];
        let denom = (axis[0]*axis[0] + axis[1]*axis[1] + axis[2]*axis[2]).max(1.0);
        let ring = dilate(&hole, w, h, 5);
        let mut vals: Vec<f32> = Vec::new();
        for i in 0..w * h {
            if ring[i] && !hole[i] {
                let p = px(img, x0 + (i % w) as i32, y0 + (i / w) as i32);
                let t = ((p[0] as f32 - est.bg[0] as f32) * axis[0]
                    + (p[1] as f32 - est.bg[1] as f32) * axis[1]
                    + (p[2] as f32 - est.bg[2] as f32) * axis[2]) / denom;
                if t <= 0.32 { vals.push(lum(p)); }
            }
        }
        if vals.len() > 30 {
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>()
                / vals.len() as f32;
            // 有 MI-GAN 模型时纹理门槛降低(模型续纹理优于扩散),
            // 平坦背景(std<=12)仍走调和修复,更干净且不耗推理
            // 小字实拍(字高<36)不用模型/内容感知: 512上下文会把邻字图标
            // 抹进洞里;平面背景模型+调和修复更稳。纹理大字才走模型。
            if b.h >= 36 && (var.sqrt() > 12.0 || est.bg_model.noise > 14.0) {
                let pts: Vec<(i32, i32)> = (0..w * h).filter(|&i| hole[i])
                    .map(|i| (x0 + (i % w) as i32, y0 + (i / w) as i32)).collect();
                if gpu::inpaint(img, &pts) { residue_sweep(img, b, &hole, w, h, x0, y0, line); return; }
                if var.sqrt() > 26.0 && content_aware_fill(img, &pts, est.fg, est.bg) { residue_sweep(img, b, &hole, w, h, x0, y0, line); return; }
            }
        }
    }
    let mut buf: Vec<[f32; 3]> = (0..w * h).map(|i| {
        let p = px(img, x0 + (i % w) as i32, y0 + (i / w) as i32);
        [p[0] as f32, p[1] as f32, p[2] as f32]
    }).collect();
    // Coons 初始化洞内
    for y in 0..h { for x in 0..w {
        if !hole[y * w + x] { continue; }
        let (tx, ty) = (x as f32 / (w - 1).max(1) as f32, y as f32 / (h - 1).max(1) as f32);
        let top = buf[x]; let bot = buf[(h - 1) * w + x];
        let left = buf[y * w]; let right = buf[y * w + w - 1];
        let c00 = buf[0]; let c10 = buf[w - 1]; let c01 = buf[(h - 1) * w]; let c11 = buf[h * w - 1];
        for i in 0..3 {
            buf[y * w + x][i] = (1.0 - ty) * top[i] + ty * bot[i]
                + (1.0 - tx) * left[i] + tx * right[i]
                - ((1.0 - tx) * (1.0 - ty) * c00[i] + tx * (1.0 - ty) * c10[i]
                    + (1.0 - tx) * ty * c01[i] + tx * ty * c11[i]);
        }
    }}
    // 背景模型融合: 平坦/渐变背景以平面预测为主(防 Coons 边界污染
    // 造成色块),纹理背景以 Coons/扩散为主续纹理
    {
        let (est, _) = analyze_with(img, b, line);
        // 背景恢复v2(发光吊牌样本人工判定一看擦过): 发光暗底扩散会把
        // 辉光亮边缘抹进洞成平滑亮斑,平面光照须占绝对主导;
        // 下包络平面+相关亮度噪声+洞外羽化才看不出补丁。
        let glow_dark = lum(est.fg) > 200.0 && lum(est.bg) < 120.0;
        let plane_w = if glow_dark { 0.92 }
        else if est.bg_model.confidence > 0.7 && est.bg_model.noise < 9.0 {
            0.82 // 背景平面可信(白牌/发光吊牌): 以光照平面为主,防Coons边界污染色块
        } else { match est.bg_model.kind {
            "平坦纯色" => 0.85, "渐变" => 0.75, "轻纹理" => 0.45,
            "发光暗底" => 0.55, _ => 0.20,
        }};
        for y in 0..h { for x in 0..w {
            if !hole[y * w + x] { continue; }
            let plane = est.bg_model.at_f(x0 + x as i32, y0 + y as i32);
            for i in 0..3 {
                buf[y * w + x][i] = buf[y * w + x][i] * (1.0 - plane_w)
                    + plane[i].clamp(0.0, 255.0) * plane_w;
            }
        }}
    }
    // 扩散迭代(调和修复)
    let iters = 240;
    for _ in 0..iters {
        let src = buf.clone();
        for y in 1..h - 1 { for x in 1..w - 1 {
            if !hole[y * w + x] { continue; }
            for i in 0..3 {
                buf[y * w + x][i] = (src[(y - 1) * w + x][i] + src[(y + 1) * w + x][i]
                    + src[y * w + x - 1][i] + src[y * w + x + 1][i]) * 0.25;
            }
        }}
    }
    let est_f = analyze_with(img, b, line).0;
    let bg_noise = est_f.bg_model.noise;
    let glow_dark = lum(est_f.fg) > 200.0 && lum(est_f.bg) < 120.0;
    // 羽化掩膜: 洞外3px渐隐融合辉光尾,硬边一眼是补丁
    let support = if glow_dark { dilate(&hole, w, h, 3) } else { hole.clone() };
    let mut alpha_m: Vec<f32> = hole.iter().map(|&v| if v {1.0} else {0.0}).collect();
    if glow_dark { blur_f(&mut alpha_m, w, h, 2.2); }
    // 纹理: 洞外高频残差镜像回填 + 颗粒(颗粒强度按背景噪声,平坦截图不加灰)
    let orig: Vec<[f32; 3]> = (0..w * h).map(|i| {
        let p = px(img, x0 + (i % w) as i32, y0 + (i / w) as i32);
        [p[0] as f32, p[1] as f32, p[2] as f32]
    }).collect();
    for y in 0..h { for x in 0..w {
        if !support[y * w + x] { continue; }
        // 镜像采样洞外对应位置高频
        let mx = if x < w / 2 { (w - 1 - x).min(w - 1) } else { (w - 1 - x).max(0) };
        let my = if y < h / 2 { (h - 1 - y).min(h - 1) } else { (h - 1 - y).max(0) };
        let mut c = buf[y * w + x];
        if !hole[my * w + mx] && mx > 0 && my > 0 && mx + 1 < w && my + 1 < h {
            for i in 0..3 {
                let hp = orig[my * w + mx][i]
                    - (orig[my * w + mx - 1][i] + orig[my * w + mx + 1][i]
                        + orig[(my - 1) * w + mx][i] + orig[(my + 1) * w + mx][i]) * 0.25;
                // 限幅: 镜像处若是笔画,高频会把残点带回洞内
                c[i] += (hp * 0.8).clamp(-12.0, 12.0);
            }
        }
        // 发光暗底颗粒限幅: 噪声统计被辉光污染虚高,满幅成斑驳补丁;
        // 相关亮度噪声小幅(原型实测约1.4)才与板面颗粒一致
        let gamp = if glow_dark { (bg_noise * 0.35).clamp(0.3, 1.8) }
                   else { (bg_noise * 0.9).clamp(0.15, 5.0) };
        let g = grain_at(x0 + x as i32, y0 + y as i32, gamp);
        let (ix, iy) = (x0 + x as i32, y0 + y as i32);
        // 构建26不影响正常像素: 羽化support膨胀3px曾写到字格外5px,
        // 写回硬cap字格+2px(与洞硬边界同口径),外侧原像素逐字节不动
        if ix < b.x - 2 || ix >= b.x + b.w + 2 || iy < b.y - 2 || iy >= b.y + b.h + 2 { continue; }
        if ix >= 0 && iy >= 0 && ix < img.width() as i32 && iy < img.height() as i32 {
            let a = alpha_m[y * w + x].clamp(0.0, 1.0);
            let o = orig[y * w + x];
            // 羽化带填充值取光照平面(洞外buf是原图辉光,不能直用)
            let fill = if hole[y * w + x] { c } else {
                est_f.bg_model.at_f(ix, iy) };
            img.put_pixel(ix as u32, iy as u32, Rgba([
                (o[0] * (1.0 - a) + (fill[0] + g) * a).clamp(0.0, 255.0) as u8,
                (o[1] * (1.0 - a) + (fill[1] + g) * a).clamp(0.0, 255.0) as u8,
                (o[2] * (1.0 - a) + (fill[2] + g) * a).clamp(0.0, 255.0) as u8, 255]));
        }
    }}
    residue_sweep(img, b, &hole, w, h, x0, y0, line);
}

pub fn font_candidates(style: &str, bold: bool) -> Vec<&'static str> {
    match (style, bold) {
        ("serif", true) => vec!["/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
            "C:\\Windows\\Fonts\\simsun.ttc", "C:\\Windows\\Fonts\\simhei.ttf"],
        ("serif", false) => vec!["/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
            "C:\\Windows\\Fonts\\simsun.ttc"],
        ("kai", _) => vec!["C:\\Windows\\Fonts\\simkai.ttf",
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"],
        ("fang", _) => vec!["C:\\Windows\\Fonts\\simfang.ttf",
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"],
        (_, true) => vec!["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "C:\\Windows\\Fonts\\msyhbd.ttc", "C:\\Windows\\Fonts\\simhei.ttf"],
        _ => vec!["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "C:\\Windows\\Fonts\\msyh.ttc", "C:\\Windows\\Fonts\\simhei.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    }
}
/// 返回 (字体数据, TTC 面索引)。Noto CJK TTC 面序 JP/KR/SC/TC/HK,
/// 必须选 SC(2),取默认第 0 面会渲染成日文字形,粗细间隔都对不上邻字。
pub fn load_font(style: &str, bold: bool, custom: Option<&str>)
    -> Result<(Vec<u8>, u32), String> {
    if let Some(p) = custom {
        return std::fs::read(p).map(|d| (d, 0))
            .map_err(|e| format!("字体文件读取失败 {p}: {e}"));
    }
    for p in font_candidates(style, bold) {
        if let Ok(d) = std::fs::read(p) {
            let idx = if p.contains("NotoSansCJK") || p.contains("NotoSerifCJK") { 2 } else { 0 };
            return Ok((d, idx));
        }
    }
    Err("未找到可用字体,请用 --font 指定 ttf/otf 字体文件".into())
}

/// 超采样渲染 alpha 蒙版(3x 后盒式降采样,边缘平滑无锯齿)
pub fn render_mask(font_data: &[u8], face_index: u32, text: &str, scale_px: f32, tracking: f32)
    -> Result<(Vec<f32>, usize, usize, BBox), String> {
    render_mask_ss(font_data, face_index, text, scale_px, tracking, 3.0)
}
pub fn render_mask_ss(font_data: &[u8], face_index: u32, text: &str, scale_px: f32, tracking: f32, ss: f32)
    -> Result<(Vec<f32>, usize, usize, BBox), String> {
    let ss = ss.clamp(1.0, 4.0);
    let font = FontRef::try_from_slice_and_index(font_data, face_index)
        .map_err(|e| format!("字体解析失败: {e:?}"))?;
    let scale = PxScale::from(scale_px * ss);
    let sf = font.as_scaled(scale);
    let mut glyphs = Vec::new();
    let mut caret = 0f32;
    let mut prev: Option<ab_glyph::GlyphId> = None;
    for ch in text.chars() {
        let id = font.glyph_id(ch);
        if let Some(p) = prev { caret += sf.kern(p, id) + tracking * ss; }
        let g = id.with_scale_and_position(scale, ab_glyph::point(caret, sf.ascent()));
        caret += sf.h_advance(id);
        glyphs.push(g); prev = Some(id);
    }
    let w = (caret.ceil() as usize + 6).max(1);
    let h = ((sf.ascent() - sf.descent()).ceil() as usize + 6).max(1);
    let mut big = vec![0f32; w * h];
    for g in glyphs {
        if let Some(out) = font.outline_glyph(g) {
            let bb = out.px_bounds();
            out.draw(|gx, gy, cov| {
                let x = bb.min.x as i32 + gx as i32;
                let y = bb.min.y as i32 + gy as i32;
                if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                    let i = y as usize * w + x as usize;
                    big[i] = (big[i] + cov).min(1.0);
                }
            });
        }
    }
    let (ow, oh) = ((w as f32 / ss).ceil() as usize, (h as f32 / ss).ceil() as usize);
    let mut mask = vec![0f32; ow * oh];
    // 逐像素面积平均降采样: 输出像素覆盖的源区域按重叠面积加权。
    // 旧实现写死 3x3 窗口: ss=2 时采样坐标 x*3 超出几何位置(字形
    // 右/下被截断错位),ss=4 时只采 9/16 像素(边缘锯齿),分档超采样
    // 名义 2x/3x/4x 实际只有 3x 正确。面积加权后任意 ss 边缘 alpha
    // 都等于真实覆盖率,边界过渡带宽与邻字可比。
    for y in 0..oh { for x in 0..ow {
        let (x0, x1) = (x as f32 * ss, (x + 1) as f32 * ss);
        let (y0, y1) = (y as f32 * ss, (y + 1) as f32 * ss);
        let (mut s, mut area) = (0f32, 0f32);
        let mut sy = y0.floor() as i32;
        while (sy as f32) < y1 {
            let wy = ((sy as f32 + 1.0).min(y1) - (sy as f32).max(y0)).max(0.0);
            let mut sx = x0.floor() as i32;
            while (sx as f32) < x1 {
                let wx = ((sx as f32 + 1.0).min(x1) - (sx as f32).max(x0)).max(0.0);
                if sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h {
                    s += big[sy as usize * w + sx as usize] * wx * wy;
                }
                area += wx * wy;
                sx += 1;
            }
            sy += 1;
        }
        mask[y * ow + x] = (s / area.max(1e-6)).clamp(0.0, 1.0);
    }}
    Ok((mask.clone(), ow, oh, ink_of(&mask, ow, oh)))
}
pub fn ink_of(mask: &[f32], w: usize, h: usize) -> BBox {
    let (mut minx, mut miny, mut maxx, mut maxy) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for y in 0..h { for x in 0..w {
        if mask[y * w + x] > 0.08 {
            minx = minx.min(x as i32); miny = miny.min(y as i32);
            maxx = maxx.max(x as i32); maxy = maxy.max(y as i32);
        }
    }}
    if maxx >= minx { BBox { x: minx, y: miny, w: maxx - minx + 1, h: maxy - miny + 1 } }
    else { BBox { x: 0, y: 0, w: w as i32, h: h as i32 } }
}
pub fn mask_stroke(mask: &[f32], w: usize, h: usize) -> f32 {
    let bin: Vec<bool> = mask.iter().map(|&a| a > 0.5).collect();
    stroke_of(&bin, w, h)
}
pub fn blur_f(mask: &mut Vec<f32>, w: usize, h: usize, radius: f32) {
    if radius < 0.15 { return; }
    let r = radius.ceil() as i32;
    let sigma = radius.max(0.3);
    let mut kern = Vec::new();
    for i in -r..=r { kern.push((-(i as f32 * i as f32) / (2.0 * sigma * sigma)).exp()); }
    let ksum: f32 = kern.iter().sum();
    let src = mask.clone();
    let mut tmp = vec![0f32; w * h];
    for y in 0..h { for x in 0..w {
        let mut s = 0f32;
        for (ki, dx) in (-r..=r).enumerate() {
            let xx = clamp(x as i32 + dx, 0, w as i32 - 1) as usize;
            s += src[y * w + xx] * kern[ki];
        }
        tmp[y * w + x] = s / ksum;
    }}
    for y in 0..h { for x in 0..w {
        let mut s = 0f32;
        for (ki, dy) in (-r..=r).enumerate() {
            let yy = clamp(y as i32 + dy, 0, h as i32 - 1) as usize;
            s += tmp[yy * w + x] * kern[ki];
        }
        mask[y * w + x] = (s / ksum).min(1.0);
    }}
}
/// 字重微调: 整数部分真膨胀/腐蚀,分数部分只动边缘过渡带
/// (a += k*frac*a(1-a)): 笔画变粗/细但不产生一圈灰色光环。
/// 旧实现把膨胀结果按分数与原图混合,边缘整圈发灰、墨色比邻字淡一截。
pub fn weight_shift(mask: &mut Vec<f32>, w: usize, h: usize, shift: f32) {
    if shift.abs() < 0.03 { return; }
    let int_part = shift.trunc() as i32;
    let frac = shift - int_part as f32;
    if int_part != 0 {
        let r = int_part.abs();
        let src = mask.clone();
        for y in 0..h as i32 { for x in 0..w as i32 {
            let mut v = src[y as usize * w + x as usize];
            for dy in -r..=r { for dx in -r..=r {
                if dx * dx + dy * dy > r * r { continue; }
                let (xx, yy) = (clamp(x + dx, 0, w as i32 - 1) as usize,
                                clamp(y + dy, 0, h as i32 - 1) as usize);
                let sv = src[yy * w + xx];
                if shift > 0.0 { v = v.max(sv); } else { v = v.min(sv); }
            }}
            mask[y as usize * w + x as usize] = v;
        }}
    }
    if frac.abs() >= 0.03 {
        for a in mask.iter_mut() {
            *a = (*a + 2.8 * frac * *a * (1.0 - *a)).clamp(0.0, 1.0);
        }
    }
}

/// alpha 锐化: 压缩灰阶过渡带,匹配截图/印刷字的抗锯齿边缘
pub fn sharpen_alpha(mask: &mut [f32], t: f32) {
    if t < 0.01 { return; }
    let t = t.min(0.35);
    for a in mask.iter_mut() {
        *a = ((*a - t) / (1.0 - 2.0 * t)).clamp(0.0, 1.0);
    }
}

/// alpha 细化: 先腐蚀/gamma 收细笔画再低增益提墨芯,gain 封顶 1.35 防饱和变粗
pub fn shape_alpha(mask: &mut [f32], erode: f32, gamma: f32, gain: f32) {
    let erode = erode.clamp(0.0, 0.25);
    let gamma = gamma.clamp(0.8, 1.4);
    let gain = gain.clamp(0.7, 1.35);
    if erode < 0.005 && (gamma - 1.0).abs() < 0.01 && (gain - 1.0).abs() < 0.01 { return; }
    for a in mask.iter_mut() {
        let t = ((*a - erode) / (1.0 - erode)).clamp(0.0, 1.0);
        *a = (t.powf(gamma) * gain).clamp(0.0, 1.0);
    }
}

/// 自动判字体: 用原文字渲染各风格,与原字掩膜归一化相关性比对
pub fn auto_style(img: &Img, b: BBox, st: &Style, fg_mask: &[bool], orig_text: &str)
    -> (String, bool, f32) {
    if orig_text.is_empty() {
        // 无原文字时靠笔画特征自动判: 宋体横细竖粗,黑体横竖均匀
        let (bw, bh) = (b.w.max(1) as usize, b.h.max(1) as usize);
        let runs = |horizontal: bool| -> f32 {
            let mut v: Vec<f32> = Vec::new();
            let (outer, inner) = if horizontal { (bh, bw) } else { (bw, bh) };
            for o in 0..outer {
                let mut run = 0usize;
                for i in 0..inner + 1 {
                    let on = i < inner && if horizontal { fg_mask[o * bw + i] } else { fg_mask[i * bw + o] };
                    if on { run += 1; } else {
                        if run >= 2 && (run as f32) < st.ink.h as f32 * 0.45 { v.push(run as f32); }
                        run = 0;
                    }
                }
            }
            if v.is_empty() { return 0.0; }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        // 横向扫描的游程=竖笔画宽,纵向扫描的游程=横笔画宽
        let (vert_w, horiz_w) = (runs(true), runs(false));
        let bold = st.stroke > st.ink.h as f32 * 0.105;
        if vert_w > 0.0 && horiz_w > 0.0 && horiz_w / vert_w < 0.72 {
            return ("serif".into(), bold, 0.5);
        }
        return ("sans".into(), bold, 0.5);
    }
    // 原掩膜归一化到 160x40
    let norm = |m: &[f32], w: usize, h: usize, ink: BBox| -> Vec<f32> {
        let (ow, oh) = (160usize, 40usize);
        let mut out = vec![0f32; ow * oh];
        for y in 0..oh { for x in 0..ow {
            let sx = ink.x + (x as f32 / ow as f32 * ink.w as f32) as i32;
            let sy = ink.y + (y as f32 / oh as f32 * ink.h as f32) as i32;
            if sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h {
                out[y * ow + x] = m[sy as usize * w + sx as usize];
            }
        }}
        out
    };
    let orig_f: Vec<f32> = fg_mask.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect();
    let orig_ink_local = BBox { x: st.ink.x - b.x, y: st.ink.y - b.y, w: st.ink.w, h: st.ink.h };
    let target = norm(&orig_f, b.w.max(1) as usize, b.h.max(1) as usize, orig_ink_local);
    let _ = img;
    let mut best = ("sans".to_string(), st.bold, -1f32);
    for style in ["sans", "serif", "kai", "fang"] {
        for bold in [false, true] {
            if style == "kai" && bold { continue; }
            let Ok(fd) = load_font(style, bold, None) else { continue };
            let Ok((m, mw, mh, mink)) = render_mask(&fd.0, fd.1, orig_text, st.ink.h as f32 * 1.15, 0.0)
                else { continue };
            let cand = norm(&m, mw, mh, mink);
            let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
            for i in 0..target.len() {
                dot += target[i] * cand[i]; na += target[i] * target[i]; nb += cand[i] * cand[i];
            }
            let score = dot / (na.sqrt() * nb.sqrt()).max(1e-6) * if bold { 0.97 } else { 1.0 };
            if score > best.2 { best = (style.to_string(), bold, score); }
        }
    }
    best
}

#[derive(Debug)]
pub struct Report { pub style: Style, pub used_style: String, pub used_bold: bool, pub match_score: f32,
    pub new_ink_h: i32, pub new_stroke: f32, pub angle: f32, pub note: String }

/// 核心替换(整框)
pub fn replace_core(img: &mut Img, b: BBox, text: &str, p: &Params, custom_font: Option<&str>)
    -> Result<Report, String> {
    if text.is_empty() { return Err("新文字为空".into()); }
    gpu::set_config(&p.accel, &p.quality);
    let qp = quality_profile(&p.quality);
    let line_ref = match (p.line_fg, &p.line_bg) { (Some(f),Some(m)) => Some((f,m)), _ => None };
    let (st, fg_mask) = analyze_with(img, b, line_ref);
    let (used_style, mut used_bold, match_score) = if p.style == "auto" && custom_font.is_none() {
        auto_style(img, b, &st, &fg_mask, &p.orig_text)
    } else if p.style == "auto" {
        ("sans".into(), st.bold, 0.0)
    } else {
        // kai/手写回退不用粗体: 掩膜占比含格线时 st.bold 误判粗,
        // 印刷粗楷面积可达手写细笔画3倍
        (p.style.clone(), if p.style=="kai" { false } else { st.bold }, 0.0)
    };
    let target_h = st.ink.h as f32 * p.size_pct / 100.0;
    // 中间字重: 原字笔画常介于 Regular 与 Bold 之间,二选一必粗或必细。
    // 按原笔画选基底(偏向 Regular+alpha 膨胀增重,字腔更干净),
    // 剩余差由连续 weight_shift 膨胀/腐蚀补齐。
    if let Some(fb) = p.force_bold { used_bold = fb; }
    if custom_font.is_none() && p.weight.is_none() && p.force_bold.is_none() && target_h >= 18.0 {
        let target_stroke = p.fit_stroke.unwrap_or(st.stroke)
            .min(p.fit_h.unwrap_or(target_h) * 0.20).max(1.0);
        let probe = |bold: bool| -> Option<f32> {
            let fd = load_font(&used_style, bold, None).ok()?;
            let (m, mw, mh, mink) = render_mask_ss(&fd.0, fd.1, text, target_h * 1.15, 0.0, qp.supersample).ok()?;
            Some(mask_stroke(&m, mw, mh) * target_h / mink.h.max(1) as f32)
        };
        if let (Some(reg), Some(bold_s)) = (probe(false), probe(true)) {
            // Regular 可膨胀约 2.4px 笔画;够得着就不用 Bold
            used_bold = !(reg <= target_stroke + 0.3 && target_stroke - reg <= 2.4)
                && (bold_s - target_stroke).abs() < (reg - target_stroke).abs() + 0.8;
        }
    }
    let font_data = load_font(&used_style, used_bold, custom_font)?;
    let n_chars = text.chars().count().max(1);
    // 字距: 手动优先;同字数时对齐原墨迹宽;超框先压字距
    let mut tracking = p.tracking.unwrap_or(0.0);
    let mut scale_px = target_h * 1.15;
    let mut rendered = render_mask_ss(&font_data.0, font_data.1, text, scale_px, tracking, qp.supersample)?;
    for _ in 0..3 {
        let ratio = target_h / rendered.3.h.max(1) as f32;
        if (ratio - 1.0).abs() < 0.02 { break; }
        scale_px *= ratio;
        rendered = render_mask_ss(&font_data.0, font_data.1, text, scale_px, tracking, qp.supersample)?;
    }
    if p.tracking.is_none() && n_chars > 1 {
        let orig_n = p.orig_text.chars().count();
        let target_w = if orig_n == n_chars { Some(st.ink.w as f32) }
            else if rendered.3.w > b.w { Some(b.w as f32) } else { None };
        if let Some(tw) = target_w {
            let need = (tw - rendered.3.w as f32) / (n_chars - 1) as f32;
            tracking = need.clamp(-0.16 * scale_px, 0.6 * scale_px);
            rendered = render_mask_ss(&font_data.0, font_data.1, text, scale_px, tracking, qp.supersample)?;
        }
    }
    let (mut mask, mw, mh, mink0) = rendered;
    // 先定最终宽高,再按最终尺度调字重/模糊(旧逻辑先膨胀字重再横压,
    // 小字竖笔画被压到粘连)。单字差异回退走邻字 contain-fit:
    // 目标宽=邻字墨迹宽、目标高=邻字墨迹高,各向异性只许 0.85~1.15,
    // 装不下就降高保宽高比,而不是把新字压成原差异字的窄宽。
    let (mut squeeze, mut vscale) = (1.0f32, 1.0f32);
    let fit = match (p.fit_w, p.fit_h) {
        (Some(fw), Some(fh)) if fw > 3.0 && fh > 3.0 && mink0.w > 0 && mink0.h > 0 => Some((fw, fh)),
        _ => None,
    };
    if let Some((fw, fh)) = fit {
        let aspect = mink0.w as f32 / mink0.h as f32;
        // 横向拉宽上限: 校准值优先;大字窄字形(卡)可拉到 1.28 填满字格,
        // 小字透视字 1.15,都不超邻字墨迹宽
        // 校准拉伸是下限不是上限: 卡等窄字形须拉宽填满邻字字格,
        // 旧逻辑拿校准值(约1.0)封顶,改动字比邻字小一号
        let stretch_cap = p.fit_stretch
            .map(|s| s.max(if fh >= 30.0 { 1.30 } else { 1.15 }))
            .unwrap_or(if fh >= 30.0 { 1.30 } else { 1.15 })
            .clamp(0.85, 1.35);
        let final_w = fw.min(fh * aspect * stretch_cap);
        // 实拍透视小字邻字宽高比可低至0.6,横压下限0.85会把新字压矮
        // (办公出高10 vs邻18);小字放宽到0.62匹配透视,大字保持0.85
        // 宽字形(誠/麵)横压下限0.85会连带降高变小;大字放宽到0.72
        // 保字高对齐邻字,宁横压不矮一截(海报溢格/偏小根因之一)
        let squeeze_floor = if fh < 34.0 { 0.62 } else { 0.72 };
        let final_h = fh.min(final_w / (aspect * squeeze_floor));
        vscale = (final_h / mink0.h as f32).clamp(0.3, 1.6);
        squeeze = (final_w / (mink0.w as f32 * vscale)).clamp(squeeze_floor, 1.35);
    } else if mink0.w > st.ink.w {
        // 整框替换: 横向压缩下限,小字不再放宽到 0.45(那会压扁变形),
        // 超宽改由等比缩小承担
        let want = st.ink.w as f32 / mink0.w as f32;
        let floor = if st.ink.h > 40 { 0.72 } else { 0.85 };
        if want >= floor {
            squeeze = want.min(1.0);
        } else {
            squeeze = floor;
            vscale = (want / floor).clamp(0.3, 1.0);
        }
    } else if mink0.w > 0 && (st.ink.w as f32 / mink0.w as f32) > 1.04 {
        squeeze = (st.ink.w as f32 / mink0.w as f32).min(1.15);
    }
    // 字重: 手动优先;fit 时目标笔画=邻字笔画但封顶最终字高 17%
    // (辉光字采样笔画虚高,照搬会膨胀到笔画粘连、字腔堵死)
    let cur_stroke = mask_stroke(&mask, mw, mh);
    let shift = match p.weight {
        Some(w) => w,
        None if fit.is_some() => {
            let fh = fit.unwrap().1;
            // 大字干净文本笔画可信封顶 20%;小字辉光字芯笔画约字高 24%,
            // 封顶太低会把发光字削淡,膨胀量另限 0.35 防粘连
            let cap = if fh >= 30.0 { 0.20 } else { 0.24 };
            let target = p.fit_stroke.unwrap_or(st.stroke).min(fh * cap).max(1.1);
            let eff = cur_stroke * vscale;
            let hi = if fh >= 30.0 { 1.15 } else if lum(st.fg)>200.0 && lum(st.bg)<120.0 { 0.85 } else { 0.35 }; // 发光小字邻字过曝连片,字重上限0.35回填发灰(办公出)
            ((target - eff) / (2.0 * vscale.max(0.3))).clamp(-0.5, hi)
        }
        None => {
            let target = st.stroke.min(target_h * 0.20);
            ((target - cur_stroke * vscale) / (2.0 * vscale.max(0.3))).clamp(-0.85, 1.15)
        }
    };
    weight_shift(&mut mask, mw, mh, shift);
    // 柔边/辉光: 模糊半径按最终尺度折算,避免缩小后仍糊成一团
    let blur_r = p.blur.map(|v| if fit.is_some() && fit.unwrap().1 < 34.0
        && lum(st.fg)>200.0 && lum(st.bg)<120.0 { v.max(0.45) } else { v }).unwrap_or_else(|| {
        // 构建24模仿原字边缘: 实拍模糊字边界带宽edge_w可达4px,
        // 旧模糊上限0.65新字边缘比邻字锐利一圈一眼假;大字按
        // edge_w折算模糊半径匹配邻字柔边,自查边界带宽再微调
        let base = if fit.map_or(false, |(_, fh)| fh >= 30.0) {
            (st.softness * st.ink.h as f32 * 0.028).clamp(0.15, 0.65)
                .max((st.edge_w * 0.16).clamp(0.15, 1.10))
        } else { (st.softness * st.ink.h as f32 * 0.028).clamp(0.15, 0.65) };
        // 小字辉光/模糊招牌: 新字重算法边缘更实,模糊下限抬高匹配邻字光晕
        if fit.is_some() && fit.unwrap().1 < 34.0 && lum(st.fg)>200.0 && lum(st.bg)<120.0 {
            base.max(0.60) // 发光小字PSF(1.05会把出字糊大一圈,人工验收): 邻字过曝连片,锐字一眼假(替换小字样本)
        } else if fit.is_some() && fit.unwrap().1 < 30.0 { base.max(0.30) } else { base }
    }) * vscale.clamp(0.45, 1.15);
    let glow_amt = p.glow.unwrap_or_else(|| {
        // LED发光字: 亮字+暗底时采样辉光常被低估,新字边缘锐利无光晕
        if lum(st.fg) > 200.0 && lum(st.bg) < 120.0 { st.glow.clamp(0.30, 0.42) } else { st.glow }
    });
    let mut glow_mask = mask.clone();
    if glow_amt > 0.03 { blur_f(&mut glow_mask, mw, mh,
        ((1.5 + glow_amt * 3.0) * 0.5 + st.glow_radius * 0.7).clamp(0.8, 5.0) * vscale.clamp(0.5, 1.15)); }
    if blur_r > 0.05 { blur_f(&mut mask, mw, mh, blur_r); }
    if p.alpha_erode.is_some() || p.alpha_gamma.is_some() || p.alpha_gain.is_some() {
        shape_alpha(&mut mask, p.alpha_erode.unwrap_or(0.0),
            p.alpha_gamma.unwrap_or(1.0), p.alpha_gain.unwrap_or(1.0));
    }
    if let Some(t) = p.sharpen { sharpen_alpha(&mut mask, t); }
    // 艺术/手写笔压: kai 回退时按笔画局部粗细调 alpha(粗处浓/细处淡+
    // 飞白),模拟毛笔提按;印刷体不做,防把截图字做脏
    if used_style=="kai" {
        let src=mask.clone();
        for y in 0..mh { for x in 0..mw {
            let a=src[y*mw+x]; if a<=0.02 { continue; }
            let mut nb=0f32; let mut nn=0f32;
            for dy in -2i32..=2 { for dx in -2i32..=2 {
                let (xx,yy)=(x as i32+dx,y as i32+dy);
                if xx>=0&&yy>=0&&(xx as usize)<mw&&(yy as usize)<mh { nb+=src[yy as usize*mw+xx as usize]; nn+=1.0; }
            }}
            let density=if nn>0.0 {nb/nn} else {0.0};
            mask[y*mw+x]=(a*(0.82+0.36*density)).clamp(0.0,1.0);
        }}
    }
    let mink = ink_of(&mask, mw, mh);
    let new_stroke = mask_stroke(&mask, mw, mh) * vscale;
    erase(img, b, &fg_mask, line_ref);
    let angle = p.rotate.unwrap_or(st.angle);
    let rad = angle * std::f32::consts::PI / 180.0;
    let (cos_a, sin_a) = (rad.cos(), rad.sin());
    let fg = p.color.unwrap_or(st.fg);
    let origin_x = match p.fit_cx {
        // 逐字 pitch 对齐: 字心落在原字格中心,而不是原差异字墨迹中心
        Some(cx) if fit.is_some() => cx - mink.w as f32 * squeeze * vscale / 2.0,
        _ => match p.align.as_str() {
            "center" => st.ink.x as f32 + (st.ink.w as f32 - mink.w as f32 * squeeze * vscale) / 2.0,
            "right" => st.ink.x as f32 + st.ink.w as f32 - mink.w as f32 * squeeze * vscale,
            _ => st.ink.x as f32,
        },
    } + p.dx;
    // fit 时按邻字墨迹中心线对齐(降高后顶对齐会悬空、底对齐会压小字)
    let origin_y = match p.fit_cy {
        Some(cy) if fit.is_some() => cy - mink.h as f32 * vscale / 2.0 + p.dy,
        _ => st.ink.y as f32 + p.dy,
    };
    // 干净大字水平绘制: 原点吸附到半像素网格。整数取整会吃掉校准
    // 搜出的半像素基线偏移;任意小数坐标双线性采样又把笔画二次抹灰。
    // 半像素吸附保留基线对齐精度,采样权重只有 0/0.5/1 不糊边。
    let (origin_x, origin_y) = if fit.is_some() && fit.unwrap().1 >= 32.0 && angle.abs() < 0.01 {
        ((origin_x * 2.0).round() / 2.0, (origin_y * 2.0).round() / 2.0)
    } else { (origin_x, origin_y) };
    let cx = mink.x as f32 + mink.w as f32 / 2.0;
    let cy = mink.y as f32 + mink.h as f32 / 2.0;
    // 颗粒: 块相关值噪声按坐标生成(见 grain_at),与纸面/JPEG 噪声融合
    let sample = |m: &[f32], fx: f32, fy: f32| -> f32 {
        // 双线性采样
        let (x0, y0) = (fx.floor() as i32, fy.floor() as i32);
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let g = |x: i32, y: i32| -> f32 {
            if x < 0 || y < 0 || x as usize >= mw || y as usize >= mh { 0.0 }
            else { m[y as usize * mw + x as usize] }
        };
        g(x0, y0) * (1.0 - tx) * (1.0 - ty) + g(x0 + 1, y0) * tx * (1.0 - ty)
            + g(x0, y0 + 1) * (1.0 - tx) * ty + g(x0 + 1, y0 + 1) * tx * ty
    };
    // 目标区域(旋转后包围盒+辉光边距)
    let pad = 8 + (glow_amt * 10.0) as i32;
    let (tx0, ty0) = ((origin_x as i32) - pad, (origin_y as i32) - pad);
    let (tx1, ty1) = (origin_x as i32 + (mink.w as f32 * squeeze * vscale) as i32 + pad,
                      origin_y as i32 + (mink.h as f32 * vscale) as i32 + pad);
    for dy in ty0..ty1 {
        for dx in tx0..tx1 {
            if dx < 0 || dy < 0 || dx >= img.width() as i32 || dy >= img.height() as i32 { continue; }
            if let Some(c) = p.clip {
                if dx < c.x || dx >= c.x + c.w || dy < c.y || dy >= c.y + c.h { continue; }
            }
            // 逆变换到蒙版坐标
            let rel_x = dx as f32 - (origin_x + mink.w as f32 * squeeze * vscale / 2.0);
            let rel_y = dy as f32 - (origin_y + mink.h as f32 * vscale / 2.0);
            let ux = rel_x * cos_a + rel_y * sin_a;
            let uy = -rel_x * sin_a + rel_y * cos_a;
            let fx = cx + ux / (squeeze * vscale);
            let fy = cy + uy / vscale;
            let mut a = sample(&mask, fx, fy);
            // 压掉低 alpha 晕染: 小字打开字腔防粘连;大字干净文本砍掉
            // 灰裙阴影(发光字有 glow 时不砍,光晕是效果的一部分)
            if fit.is_some() && fit.unwrap().1 < 30.0 && glow_amt <= 0.03 {
                a = ((a - 0.05) / 0.90).clamp(0.0, 1.0);
            } else if glow_amt <= 0.03 && target_h >= 32.0 {
                a = ((a - 0.08) / 0.88).clamp(0.0, 1.0);
            }
            // 发光字芯饱和: 邻字过曝连片,回填alpha峰值不足会显细显灰
            if glow_amt > 0.03 && fit.map_or(false,|(_,fh)| fh<34.0) {
                a = 1.0 - (1.0-a).powf(2.6);
            }
            let ga = if glow_amt > 0.03 { sample(&glow_mask, fx, fy) * glow_amt * 0.68 } else { 0.0 };
            let alpha = (a + ga * (1.0 - a)).clamp(0.0, 1.0) * p.opacity;
            if alpha <= 0.01 { continue; }
            let base = px(img, dx, dy);
            let grain = grain_at(dx, dy, (st.bg_model.noise * 1.2).clamp(0.3, 4.0)) * a;
            // 光照渲染: 字色随位置亮度梯度变化(受光面亮/背光面暗),
            // 辉光 alpha 已按半径衰减叠加;整字死色号在实拍里一眼假
            let light = (1.0 + st.light_gx * (dx - st.ink.x) as f32
                + st.light_gy * (dy - st.ink.y) as f32).clamp(0.85, 1.15); // 全量光照校正有害,限幅(alpha<=0.3等效)
            // 构建24梯度域简化融合(泊松思路自有实现): 保留擦除后
            // 背景的高频细节(纹理/噪声梯度)叠回新字笔画,新字不再
            // 是平滑色块贴在有纹理背景上;细节量随alpha衰减限幅
            let nb = [px(img, dx - 1, dy), px(img, dx + 1, dy),
                      px(img, dx, dy - 1), px(img, dx, dy + 1)];
            let mut c = [0u8; 3];
            for i in 0..3 {
                let avg = (nb[0][i] as f32 + nb[1][i] as f32
                    + nb[2][i] as f32 + nb[3][i] as f32) * 0.25;
                let detail = ((base[i] as f32 - avg) * 0.55 * a).clamp(-14.0, 14.0);
                c[i] = ((fg[i] as f32 * light).min(255.0) * alpha
                    + base[i] as f32 * (1.0 - alpha) + grain + detail)
                    .clamp(0.0, 255.0) as u8;
            }
            img.put_pixel(dx as u32, dy as u32, Rgba([c[0], c[1], c[2], 255]));
        }
    }
    Ok(Report { style: st, used_style, used_bold, match_score,
        new_ink_h: (mink.h as f32 * vscale) as i32, new_stroke, angle, note: String::new() })
}



/// 原字拼字(retype): 新字在原行已有同字时,复制其字形像素,只贴笔画 alpha。
/// 保留原墨色/字体/模糊/透视/光照;目标格只擦笔画掩膜,邻字不动。
pub fn glyph_copy(orig_img: &Img, img: &mut Img, src: BBox, dst: BBox,
    line: Option<([u8;3],&BgModel)>) -> Option<Report> { glyph_copy_at(orig_img,img,src,dst,line,None) }
pub fn glyph_copy_at(orig_img: &Img, img: &mut Img, src: BBox, dst: BBox,
    line: Option<([u8;3],&BgModel)>, target_center: Option<(f32,f32)>) -> Option<Report> {
    let (sst, _smask) = analyze_with(orig_img, src, line);
    let (dst_st, dst_mask) = analyze_with(img, dst, line);
    // 硬边界快照: 字格外像素最后逐字节恢复,擦除膨胀/绘制外扩
    // 一律不许影响下行/邻字(年年体检被糊根因)
    let outside_snapshot = img.clone();
    if sst.ink.w < 2 || sst.ink.h < 3 || dst_st.ink.w < 2 { return None; } // 扫描小数字墨迹仅数像素,门槛过高拼字误判失败
    // alpha: 像素在 bg->fg 轴上的投影(红字/发光字都适用)
    let (sw, sh) = (src.w.max(1) as usize, src.h.max(1) as usize);
    let axis = [sst.fg[0] as f32 - sst.bg[0] as f32,
                sst.fg[1] as f32 - sst.bg[1] as f32,
                sst.fg[2] as f32 - sst.bg[2] as f32];
    let denom = (axis[0]*axis[0] + axis[1]*axis[1] + axis[2]*axis[2]).max(1.0);
    let mut alpha = vec![0f32; sw * sh];
    for y in 0..sh { for x in 0..sw {
        let p = px(orig_img, src.x + x as i32, src.y + y as i32);
        let bg_at = sst.bg_model.at(src.x + x as i32, src.y + y as i32);
        let t = ((p[0] as f32 - bg_at[0] as f32) * axis[0]
               + (p[1] as f32 - bg_at[1] as f32) * axis[1]
               + (p[2] as f32 - bg_at[2] as f32) * axis[2]) / denom;
        alpha[y * sw + x] = t.clamp(0.0, 1.0);
    }}
    // 墨量守恒的浓度对齐: 旧映射 ((t-0.05)/0.45)^中调提升 把边缘
    // alpha 大面积顶饱和,拼出的字比源字粗一圈(面积虚高)。
    // 新法: 先按墨芯 t 的 98 分位归一(字色采样偏淡时芯部补到 1),
    // 再二分求指数 p 使 alpha=1-(1-t)^p 的总墨量与归一前一致——
    // 芯部浓度补足、边缘不增粗,逐像素墨量守恒。
    {
        let mut core: Vec<f32> = alpha.iter().cloned().filter(|&t| t > 0.3).collect();
        if core.len() >= 8 {
            core.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let t98 = core[(core.len() as f32 * 0.98) as usize].clamp(0.55, 1.0);
            let mass0: f32 = alpha.iter().map(|&t| (t / t98).clamp(0.0, 1.0)).sum();
            let mass_at = |p: f32| -> f32 {
                alpha.iter().map(|&t| {
                    let u = ((t / t98 - 0.03) / 0.97).clamp(0.0, 1.0);
                    1.0 - (1.0 - u).powf(p)
                }).sum()
            };
            let (mut lo, mut hi) = (0.6f32, 2.2f32);
            for _ in 0..24 {
                let mid = (lo + hi) / 2.0;
                if mass_at(mid) < mass0 { lo = mid; } else { hi = mid; }
            }
            let p = (lo + hi) / 2.0;
            for a in alpha.iter_mut() {
                let u = ((*a / t98 - 0.03) / 0.97).clamp(0.0, 1.0);
                *a = 1.0 - (1.0 - u).powf(p);
            }
        }
    }
    // 剔除源格底部窜入的下一行笔画碎片(贴底小连通域),
    // 否则拼出的字下方会多一颗星状残点
    {
        let mut seen = vec![false; sw * sh];
        for start in 0..sw * sh {
            if alpha[start] <= 0.30 || seen[start] { continue; }
            let mut stack = vec![start];
            seen[start] = true;
            let mut comp = Vec::new();
            let (mut miny, mut maxy) = (usize::MAX, 0usize);
            while let Some(i) = stack.pop() {
                comp.push(i);
                let (x, y) = (i % sw, i / sw);
                miny = miny.min(y); maxy = maxy.max(y);
                for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y),
                                 (x, y.wrapping_sub(1)), (x, y + 1)] {
                    if nx < sw && ny < sh {
                        let ni = ny * sw + nx;
                        if alpha[ni] > 0.30 && !seen[ni] { seen[ni] = true; stack.push(ni); }
                    }
                }
            }
            if maxy == sh - 1 && miny as f32 > sh as f32 * 0.72 {
                for i in comp { alpha[i] = 0.0; }
            }
        }
    }
    blur_f(&mut alpha, sw, sh, if sh<36 {0.15} else {0.35});
    // 擦除加强: 膨胀 3px 吃掉 JPEG 色度渗边(红字残留主因)
    erase_dilate(img, dst, &dst_mask, 3, line);
    // 红色残留清理: 目标格内仍偏红且与目标背景色偏大的像素,
    // 用背景色+局部纹理颗粒覆盖(只动目标格,不碰邻字)
    {
        let mut seed = 246813579u32;
        // 只清目标格内: 扩到格外会擦伤下一行/邻字(健康招牌样本体字被擦
        // 就是这处+4扩散)。残点靠格内清理+擦除膨胀解决,不越界。
        for dy in 0..dst.h { for dx in 0..dst.w {
            let (ix, iy) = (dst.x + dx, dst.y + dy);
            if ix < 0 || iy < 0 || ix >= img.width() as i32 || iy >= img.height() as i32 { continue; }
            let p = px(img, ix, iy);
            let red_excess = p[0] as i32 - p[1] as i32;
            let bg_at = dst_st.bg_model.at(ix, iy);
            let bg_red = bg_at[0] as i32 - bg_at[1] as i32;
            if red_excess - bg_red > 14 && lum(p) < 205.0 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let g = ((seed >> 24) as f32 / 255.0 - 0.5) * 5.0;
                img.put_pixel(ix as u32, iy as u32, Rgba([
                    (bg_at[0] as f32 + g).clamp(0.0, 255.0) as u8,
                    (bg_at[1] as f32 + g).clamp(0.0, 255.0) as u8,
                    (bg_at[2] as f32 + g).clamp(0.0, 255.0) as u8, 255]));
            }
        }}
    }
    // 墨迹对墨迹映射: 目标墨迹尺寸取源字墨迹尺寸(同字同行大小一致),
    // 不按字格宽缩放,避免格宽差把字形压窄变淡;中心对齐目标格墨迹中心
    // 同行同字同大小: 按源字墨迹尺寸原样贴,中心落在目标字格中心。
    // 旧映射把源字拉伸到目标旧字(美)墨迹宽高,美窄/矮时年就变小变形。
    // 对齐整行 pitch/基线回归字心,而非字格几何中心(切分边界吸附会
    // 让格中心偏离字心,拼字与邻字基线/间隔错位)
    let (dst_cx, dst_cy) = target_center.unwrap_or(
        (dst.x as f32 + dst.w as f32 / 2.0, dst.y as f32 + dst.h as f32 / 2.0));
    let src_cx = sst.ink.x as f32 + sst.ink.w as f32 / 2.0;
    let src_cy = sst.ink.y as f32 + sst.ink.h as f32 / 2.0;
    // 源/目标墨迹高差大时(扫描数字透视/字号漂移)按目标高缩放,同行同字差<15%保持1.0不形变
    let sy_raw = dst_st.ink.h as f32 / sst.ink.h.max(1) as f32;
    let (scale_x, scale_y) = if (sy_raw-1.0).abs()>0.15 {
        let sy=sy_raw.clamp(0.75,1.35); (1.0/sy, 1.0/sy)
    } else { (1.0f32, 1.0f32) };
    // 绘制范围: 只在目标字格内,不进邻字/下一行
    for iy in dst.y..dst.y + dst.h {
        for ix in dst.x..dst.x + dst.w {
            if ix < 0 || iy < 0 || ix >= img.width() as i32 || iy >= img.height() as i32 { continue; }
            let fx = src_cx + (ix as f32 + 0.5 - dst_cx) * scale_x - src.x as f32 - 0.5;
            let fy = src_cy + (iy as f32 + 0.5 - dst_cy) * scale_y - src.y as f32 - 0.5;
            let (x0, y0) = (fx.floor() as i32, fy.floor() as i32);
            let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
            let ga = |x: i32, y: i32| -> f32 {
                if x < 0 || y < 0 || x as usize >= sw || y as usize >= sh { 0.0 }
                else { alpha[y as usize * sw + x as usize] }
            };
            let a = ga(x0,y0)*(1.0-tx)*(1.0-ty) + ga(x0+1,y0)*tx*(1.0-ty)
                  + ga(x0,y0+1)*(1.0-tx)*ty + ga(x0+1,y0+1)*tx*ty;
            if a <= 0.02 { continue; }
            let sp = px(orig_img, src.x + fx.round() as i32, src.y + fy.round() as i32);
            let base = px(img, ix, iy);
            // 光照校正: 源位置与目标位置背景光照场比值,拼字亮度跟目标走
            let sb = sst.bg_model.at(src.x + fx.round() as i32, src.y + fy.round() as i32);
            let db = dst_st.bg_model.at(ix, iy);
            let light = [0,1,2].map(|i| (db[i] as f32 / sb[i].max(12) as f32).clamp(0.88, 1.12)); // 光照校正限幅,全量校正有害
            // 反混合源色: 去掉源背景晕染,笔画浓度与原字一致
            let denom_a = a.max(0.35);
            let mut c = [0u8; 3];
            for i in 0..3 {
                let fg_est = (sst.bg[i] as f32 + (sp[i] as f32 - sst.bg[i] as f32) / denom_a)
                    * light[i];
                c[i] = (fg_est.clamp(0.0, 255.0) * a + base[i] as f32 * (1.0 - a))
                    .clamp(0.0, 255.0) as u8;
            }
            img.put_pixel(ix as u32, iy as u32, Rgba([c[0], c[1], c[2], 255]));
        }
    }
    // 恢复字格外全部像素(擦除膨胀/红清越界在此兜底清零)
    for iy in dst.y - 4..dst.y + dst.h + 4 {
        for ix in dst.x - 4..dst.x + dst.w + 4 {
            if ix >= dst.x && ix < dst.x + dst.w && iy >= dst.y && iy < dst.y + dst.h { continue; }
            if ix < 0 || iy < 0 || ix >= img.width() as i32 || iy >= img.height() as i32 { continue; }
            let p = *outside_snapshot.get_pixel(ix as u32, iy as u32);
            img.put_pixel(ix as u32, iy as u32, p);
        }
    }
    // 旧字底横残留清理(年年首字底线多余部分根因): 目标旧字(美)比
    // 吸附主行带高,底横落在字格下沿外,擦除被字格裁掉、格外恢复又把
    // 它原样保留。只清与旧字主簇相连、伸出字格下沿<=6px的fg连通域,
    // 横向锁死字格内,下行独立笔画不相连不受影响。
    {
        // 新字基线: 源字墨迹底对齐目标字心;旧字伸到基线下的笔画全是残留
        // (擦除掩膜把美底横当下行碎片剔除,故在此按基线兜底清)
        let base_y = dst_cy + (sst.ink.y + sst.ink.h) as f32 - src_cy - 0.5;
        if std::env::var("SCANTEXT_DEBUG").is_ok() { eprintln!("[glyph] dst={:?} sst.ink={:?} dst_cy={:.1} src_cy={:.1} base_y={:.1}", dst, sst.ink, dst_cy, src_cy, base_y); }
        let strip_y0 = (base_y.floor() as i32 - 3).max(dst.y);
        let strip_y1 = (base_y.ceil() as i32 + 8).min(img.height() as i32);
        let (rw, rh) = (dst.w.max(1) as usize, (strip_y1 - strip_y0).max(1) as usize);
        let axis2 = [dst_st.fg[0] as f32 - dst_st.bg[0] as f32,
                     dst_st.fg[1] as f32 - dst_st.bg[1] as f32,
                     dst_st.fg[2] as f32 - dst_st.bg[2] as f32];
        let den2 = (axis2[0]*axis2[0] + axis2[1]*axis2[1] + axis2[2]*axis2[2]).max(1.0);
        let fg_like: Vec<bool> = (0..rw * rh).map(|i| {
            let (x, y) = (dst.x + (i % rw) as i32, strip_y0 + (i / rw) as i32);
            if x < 0 || y < 0 || x >= img.width() as i32 { return false; }
            let p = px(&outside_snapshot, x, y);
            let bg = dst_st.bg_model.at(x, y);
            let a = ((p[0] as f32 - bg[0] as f32) * axis2[0]
                + (p[1] as f32 - bg[1] as f32) * axis2[1]
                + (p[2] as f32 - bg[2] as f32) * axis2[2]) / den2;
            a > 0.30
        }).collect();
        let mut seen = vec![false; rw * rh];
        for start in 0..rw * rh {
            if !fg_like[start] || seen[start] { continue; }
            let mut stack = vec![start]; seen[start] = true;
            let mut comp = Vec::new();
            let mut touches = false;
            while let Some(i) = stack.pop() {
                comp.push(i);
                if (strip_y0 + ((i / rw) as i32)) as f32 <= base_y { touches = true; }
                let (x, y) = (i % rw, i / rw);
                for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y),
                                 (x, y.wrapping_sub(1)), (x, y + 1),
                                 (x.wrapping_sub(1), y + 1), (x + 1, y + 1)] {
                    if nx < rw && ny < rh {
                        let ni = ny * rw + nx;
                        if fg_like[ni] && !seen[ni] { seen[ni] = true; stack.push(ni); }
                    }
                }
            }
            if touches {
                for i in comp {
                    let (x, y) = (dst.x + (i % rw) as i32, strip_y0 + (i / rw) as i32);
                    if y as f32 > base_y - 1.5 && x >= 0 && y < img.height() as i32 {
                        let bg = dst_st.bg_model.at(x, y);
                        let g = grain_at(x, y, (dst_st.bg_model.noise * 1.2).clamp(0.3, 4.0));
                        img.put_pixel(x as u32, y as u32, Rgba([
                            (bg[0] as f32 + g).clamp(0.0, 255.0) as u8,
                            (bg[1] as f32 + g).clamp(0.0, 255.0) as u8,
                            (bg[2] as f32 + g).clamp(0.0, 255.0) as u8, 255]));
                    }
                }
            }
        }
    }
    Some(Report { style: dst_st.clone(), used_style: "原字拼字".into(), used_bold: dst_st.bold,
        match_score: 1.0, new_ink_h: dst_st.ink.h, new_stroke: sst.stroke, angle: dst_st.angle,
        note: String::new() })
}

pub fn median_f(mut v: Vec<f32>) -> f32 {
    if v.is_empty() { return 0.0; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// 整行自校准结果: 用未改动字渲染比对搜索出的参数
#[derive(Debug, Clone)]
pub struct Calib {
    pub style: String, pub bold: bool, pub shift: f32, pub size_f: f32,
    pub stretch: f32, pub dx: f32, pub dy: f32, pub err: f32,
    pub blur: f32, pub sharpen: f32,
    pub erode: f32, pub gamma: f32, pub gain: f32,
}

/// 单元格原字 alpha(墨迹框裁剪,bg->fg 投影)
fn cell_alpha(img: &Img, cell: BBox) -> Option<(Style, Vec<f32>, usize, usize)> {
    let (st, _) = analyze(img, cell);
    if st.ink.w < 4 || st.ink.h < 4 { return None; }
    let axis = [st.fg[0] as f32 - st.bg[0] as f32,
                st.fg[1] as f32 - st.bg[1] as f32,
                st.fg[2] as f32 - st.bg[2] as f32];
    let denom = (axis[0]*axis[0] + axis[1]*axis[1] + axis[2]*axis[2]).max(1.0);
    let (w, h) = (st.ink.w as usize, st.ink.h as usize);
    let mut a = vec![0f32; w * h];
    for y in 0..h { for x in 0..w {
        let (gx, gy) = (st.ink.x + x as i32, st.ink.y + y as i32);
        let p = px(img, gx, gy);
        // 逐像素位置背景色(渐变/光照背景下用框中心色会把背景梯度
        // 误算成 alpha,校准目标整体偏斜)
        let bg_at = st.bg_model.at_f(gx, gy);
        let t = ((p[0] as f32 - bg_at[0]) * axis[0]
               + (p[1] as f32 - bg_at[1]) * axis[1]
               + (p[2] as f32 - bg_at[2]) * axis[2]) / denom;
        a[y * w + x] = ((t - 0.02) / 0.96).clamp(0.0, 1.0);
    }}
    Some((st, a, w, h))
}

/// 单元格墨迹统计: (面积 alpha>0.5 像素数, 墨量 alpha 和, 边缘占比)
/// alpha 为像素在 bg->fg 轴上的投影,与校准同口径。
pub fn ink_stats(img: &Img, cell: BBox, fg: [u8; 3], bg: [u8; 3],
    bg_model: Option<&BgModel>) -> (f32, f32, f32) {
    let axis = [fg[0] as f32 - bg[0] as f32, fg[1] as f32 - bg[1] as f32,
                fg[2] as f32 - bg[2] as f32];
    let denom = (axis[0]*axis[0] + axis[1]*axis[1] + axis[2]*axis[2]).max(1.0);
    let (mut area, mut mass, mut edge, mut ink) = (0f32, 0f32, 0f32, 0f32);
    for y in cell.y - 2..cell.y + cell.h + 2 {
        for x in cell.x - 1..cell.x + cell.w + 1 {
            if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 { continue; }
            let p = px(img, x, y);
            let bg_at = bg_model.map(|m| m.at_f(x, y))
                .unwrap_or([bg[0] as f32, bg[1] as f32, bg[2] as f32]);
            let t = (((p[0] as f32 - bg_at[0]) * axis[0]
                + (p[1] as f32 - bg_at[1]) * axis[1]
                + (p[2] as f32 - bg_at[2]) * axis[2]) / denom).clamp(0.0, 1.0);
            mass += t;
            if t > 0.5 { area += 1.0; }
            if t > 0.08 { ink += 1.0; if t < 0.92 { edge += 1.0; } }
        }
    }
    (area, mass, if ink > 0.0 { edge / ink } else { 0.0 })
}


/// 候选并行评估取最小(线程数随质量档: 流畅1/均衡2/极致4)
pub fn parallel_min<T: Sync + Copy + Send>(cands: &[T], parallel: usize,
    eval: &(dyn Fn(&T) -> f32 + Sync)) -> Option<(f32, T)> {
    if cands.is_empty() { return None; }
    let threads = parallel.max(1).min(cands.len());
    if threads <= 1 {
        return cands.iter().map(|c| (eval(c), *c))
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    }
    let chunk = (cands.len() + threads - 1) / threads;
    let parts: Vec<Option<(f32, T)>> = std::thread::scope(|sc| {
        let handles: Vec<_> = cands.chunks(chunk).map(|ch| sc.spawn(move || {
            ch.iter().map(|c| (eval(c), *c))
                .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        })).collect();
        handles.into_iter().map(|h| h.join().unwrap_or(None)).collect()
    });
    parts.into_iter().flatten()
        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
}

/// PS 手工流程自动化之校准: 拿未改动字逐个试字体/粗细基底/连续字重/
/// 字号/横向拉伸/偏移,渲染与原字 alpha 比误差,取最小的一组参数,
/// 再用同一组参数只重绘改动字。
pub fn calibrate_line(img: &Img, cells: &[(BBox, char)], median_h: f32, allowed: &[&str],
    preferred: &str, qp: &QualityProfile) -> Option<Calib> {
    // 校准样本数随质量档: 流畅3/均衡5/极致8 个未改动字均匀采样
    let max_cells = qp.calib_cells.max(2);
    let mut picked: Vec<(BBox, char)> = Vec::new();
    if cells.len() <= max_cells { picked = cells.to_vec(); }
    else {
        for k in 0..max_cells { picked.push(cells[k * (cells.len() - 1) / (max_cells - 1)]); }
    }
    let targets: Vec<(Vec<f32>, usize, usize, char)> = picked.iter()
        .filter_map(|(c, ch)| cell_alpha(img, *c).map(|(_, a, w, h)| (a, w, h, *ch)))
        .collect();
    if targets.len() < 2 || median_h < 15.0 { return None; }
    // 误差评估: 渲染掩膜(已调重)按 stretch 拉伸、中心对齐+偏移后与原 alpha 比 MSE
    // 目标字笔画(与渲染笔画同口径)
    let target_strokes: Vec<f32> = targets.iter()
        .map(|(a, w, h, _)| mask_stroke(a, *w, *h)).collect();
    let eval = |rendered: &[(Vec<f32>, usize, usize, BBox)], shift: f32,
                stretch: f32, size_f: f32, dx: f32, dy: f32,
                blur: f32, sharpen: f32, erode: f32, gamma: f32, gain: f32| -> f32 {
        let mut total = 0f32;
        for (idx, (mask, mw, mh, mink)) in rendered.iter().enumerate() {
            let (ta, tw, th, _) = &targets[idx];
            let mut m = mask.clone();
            weight_shift(&mut m, *mw, *mh, shift);
            if blur > 0.03 { blur_f(&mut m, *mw, *mh, blur); }
            shape_alpha(&mut m, erode, gamma, gain);
            sharpen_alpha(&mut m, sharpen);
            // 与最终合成同口径: replace_core 对干净大字砍 alpha 地板
            // 0.08、小字 0.05。校准不做这步会系统性高估灰裙/面积,
            // 选出的字重偏细、边缘参数偏糊,应用后与校准预期不一致。
            if *th >= 32 {
                for a in m.iter_mut() { *a = ((*a - 0.08) / 0.88).clamp(0.0, 1.0); }
            } else if *th < 30 {
                for a in m.iter_mut() { *a = ((*a - 0.05) / 0.90).clamp(0.0, 1.0); }
            }
            // 与应用一致: 最终字高=原墨迹高*字号系数,宽=自然宽高比*高*拉伸
            let fh = *th as f32 * size_f;
            let fw = mink.w as f32 / mink.h.max(1) as f32 * fh * stretch;
            let ox = *tw as f32 / 2.0 + dx - fw / 2.0;
            let oy = *th as f32 / 2.0 + dy - fh / 2.0;
            let mut err = 0f32;
            for y in 0..*th { for x in 0..*tw {
                let fx = mink.x as f32 + (x as f32 + 0.5 - ox) * mink.w as f32 / fw.max(1.0) - 0.5;
                let fy = mink.y as f32 + (y as f32 + 0.5 - oy) * mink.h as f32 / fh.max(1.0) - 0.5;
                let (x0, y0) = (fx.floor() as i32, fy.floor() as i32);
                let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
                let g = |gx: i32, gy: i32| -> f32 {
                    if gx < 0 || gy < 0 || gx as usize >= *mw || gy as usize >= *mh { 0.0 }
                    else { m[gy as usize * mw + gx as usize] }
                };
                let a = g(x0,y0)*(1.0-tx)*(1.0-ty) + g(x0+1,y0)*tx*(1.0-ty)
                      + g(x0,y0+1)*(1.0-tx)*ty + g(x0+1,y0+1)*tx*ty;
                let d = a - ta[y * tw + x];
                err += d * d;
            }}
            // 惩罚笔画宽/墨迹宽高偏差: 只看像素 MSE 会选出笔画偏粗、
            // 字宽偏窄但重叠面积不差的参数,人眼一眼看出粗细间隔不一致
            let rs = mask_stroke(&m, *mw, *mh) * fh / mink.h.max(1) as f32;
            let ts = target_strokes[idx].max(1.0);
            // 墨芯浓度/边缘占比惩罚: 模糊过大时细横笔画峰值掉、整字发灰,
            // 像素 MSE 不敏感但人眼一眼看出比邻字淡
            // (墨芯, 边缘占比, 墨迹面积, 墨量, 饱和占比)
            let stats = |v: &[f32]| -> (f32, f32, f32, f32, f32, f32) {
                let (mut cs, mut cn, mut en, mut an, mut mass, mut sat, mut halo) =
                    (0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
                for &a in v {
                    mass += a;
                    if a > 0.5 { cs += a; cn += 1.0; }
                    if a > 0.08 { an += 1.0; if a < 0.92 { en += 1.0; } }
                    if a >= 0.99 { sat += 1.0; }
                    // 光晕带: 低 alpha 灰裙,肉眼看就是字边阴影
                    if a > 0.03 && a < 0.5 { halo += 1.0; }
                }
                (if cn > 0.0 { cs / cn } else { 0.0 },
                 if an > 0.0 { en / an } else { 0.0 }, cn, mass,
                 if an > 0.0 { sat / an } else { 0.0 }, halo)
            };
            // 渲染统计只取墨迹框内,与目标 alpha(墨迹框裁剪)同口径,
            // 否则蒙版边距里的光晕会系统性虚高
            let mut m_crop: Vec<f32> = Vec::new();
            for y in 0..mink.h.max(1) {
                for x in 0..mink.w.max(1) {
                    let (gx, gy) = ((mink.x + x).max(0) as usize, (mink.y + y).max(0) as usize);
                    m_crop.push(if gx < *mw && gy * *mw + gx < m.len() {
                        m[gy * *mw + gx]
                    } else { 0.0 });
                }
            }
            let (rc, re, ra, rm, rsat, rhalo) = stats(&m_crop);
            let (tc, te, ta_area, tm, tsat, thalo) = stats(ta);
            // 渲染面积/墨量按最终尺度折算(蒙版含边距,墨迹区缩放比)
            let scale_a = (fw / mink.w.max(1) as f32) * (fh / mink.h.max(1) as f32);
            let area_ratio = (ra * scale_a / ta_area.max(1.0)).max(0.05);
            let mass_ratio = (rm * scale_a / tm.max(1.0)).max(0.05);
            // 非对称惩罚: 墨迹面积/墨量超邻字=肉眼粗,比偏细更重罚。
            // 笔画中位相同也可能面积虚高(gain 顶饱和),只对笔画必翻车。
            let asym = |r: f32| -> f32 {
                let l = r.ln();
                if l > 0.0 { 2.2 * l * l } else { 1.1 * l * l }
            };
            // 光晕超标重罚: blur 选满时像素 MSE 反而更低,但字边多一圈
            // 灰色阴影(状态小字样本实测光晕比 0.42-0.56 vs 邻字 0.24)
            let halo_ratio = (rhalo * scale_a / thalo.max(1.0)).max(0.05);
            let halo_pen = 0.80 * (halo_ratio - 1.05).max(0.0).powi(2)
                + 4.0 * (re - te).max(0.0).powi(2);
            // 边界清晰度惩罚: 过渡带比邻字宽=边界模糊,重罚;
            // 比邻字窄太多=硬锐化假边,轻罚(发光/小字匹配原图清晰度)
            let (r_ew, r_eg) = edge_stats_alpha(&m_crop,
                mink.w.max(1) as usize, mink.h.max(1) as usize);
            let (t_ew, t_eg) = edge_stats_alpha(ta, *tw, *th);
            // 带宽按横纵缩放几何均值折算(拉伸字横向边缘更宽,
            // 只按纵向折算会低估模糊)
            let r_ew_final = r_ew * ((fw / mink.w.max(1) as f32)
                * (fh / mink.h.max(1) as f32)).sqrt();
            let ew_ratio = r_ew_final / t_ew.max(0.2);
            let edge_pen = if ew_ratio > 1.0 { 0.90 * (ew_ratio - 1.0).powi(2) }
                else { 0.25 * (1.0 - ew_ratio).powi(2) }
                + 0.50 * (r_eg - t_eg).powi(2);
            let pen = 2.0 * (rc - tc).powi(2) + 0.60 * (re - te).powi(2) + halo_pen + edge_pen
                + 0.50 * ((rs - ts) / ts).powi(2)
                + 0.30 * ((fw - *tw as f32) / (*tw as f32).max(1.0)).powi(2)
                + 0.30 * ((fh - *th as f32) / (*th as f32).max(1.0)).powi(2)
                + 0.55 * asym(area_ratio) + 0.45 * asym(mass_ratio)
                + 0.80 * (rsat - tsat).max(0.0).powi(2);
            total += err / (tw * th) as f32 + pen;
        }
        total / targets.len() as f32
    };
    // 粗搜并行随质量档: 流畅1/均衡2/极致4 线程分 (字体,粗细,字号) 组合
    let size_fs: &[f32] = match qp.grid { 0 => &[0.97, 1.0], 2 => &[0.92, 0.94, 0.97, 1.0, 1.03, 1.06], _ => &[0.94, 0.97, 1.0, 1.03] };
    let shifts: &[f32] = match qp.grid { 0 => &[-0.35, -0.1, 0.0, 0.15], 2 => &[-0.7, -0.55, -0.45, -0.35, -0.25, -0.17, -0.1, 0.0, 0.1, 0.2, 0.35], _ => &[-0.7, -0.45, -0.25, -0.1, 0.0, 0.1, 0.2, 0.35] };
    let stretches: &[f32] = match qp.grid { 0 => &[1.0, 1.08, 1.16], 2 => &[0.94, 0.97, 1.0, 1.03, 1.06, 1.09, 1.12, 1.15, 1.18], _ => &[0.94, 1.0, 1.06, 1.12, 1.18] };
    let mut combos: Vec<(&str, bool, f32)> = Vec::new();
    for &style in allowed { for bold in [false, true] {
        if bold && style != "sans" && style != "serif" { continue; }
        for &size_f in size_fs { combos.push((style, bold, size_f)); }
    }}
    let job = |style: &str, bold: bool, size_f: f32|
        -> Option<(Calib, Vec<(Vec<f32>, usize, usize, BBox)>)> {
        let fd = load_font(style, bold, None).ok()?;
        let mut rendered = Vec::new();
        for (_, _, _, ch) in &targets {
            rendered.push(render_mask_ss(&fd.0, fd.1, &ch.to_string(),
                median_h * 1.15, 0.0, qp.supersample.min(3.0)).ok()?);
        }
        let mut local: Option<Calib> = None;
        for &shift in shifts { for &stretch in stretches {
            let mut err = eval(&rendered, shift, stretch, size_f, 0.0, 0.0, 0.15, 0.06, 0.04, 1.08, 1.15);
            if style == preferred { err *= 0.90; }
            if shift > 0.10 { err += 0.012 * ((shift - 0.10) / 0.25).powi(2); }
            err += 0.004 * ((size_f - 1.0) / 0.04).powi(2)
                + 0.003 * ((stretch - 1.08) / 0.08).powi(2);
            if local.as_ref().map_or(true, |b| err < b.err) {
                local = Some(Calib { style: style.into(), bold, shift, size_f,
                    stretch, dx: 0.0, dy: 0.0, err, blur: 0.15, sharpen: 0.06,
                    erode: 0.04, gamma: 1.08, gain: 1.15 });
            }
        }}
        local.map(|c| (c, rendered))
    };
    let threads = qp.parallel.max(1).min(combos.len().max(1));
    let mut results: Vec<(Calib, Vec<(Vec<f32>, usize, usize, BBox)>)> = Vec::new();
    if threads <= 1 {
        for (style, bold, size_f) in &combos {
            if let Some(r) = job(style, *bold, *size_f) { results.push(r); }
        }
    } else {
        let chunk = (combos.len() + threads - 1) / threads;
        let job = &job;
        let parts: Vec<Vec<_>> = std::thread::scope(|sc| {
            let handles: Vec<_> = combos.chunks(chunk).map(|ch| sc.spawn(move || {
                ch.iter().filter_map(|(style, bold, size_f)| job(style, *bold, *size_f)).collect::<Vec<_>>()
            })).collect();
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        for part in parts { results.extend(part); }
    }
    results.sort_by(|a, b| a.0.err.partial_cmp(&b.0.err).unwrap_or(std::cmp::Ordering::Equal));
    let (best, best_rendered) = match results.into_iter().next() {
        Some((c, r)) => (Some(c), r), None => (None, Vec::new()),
    };
    let mut calib = best?;
    // 坐标下降两轮: 边缘精修与 alpha 细化交替。顺序一次定死时,
    // alpha 阶段改了 erode/gain 后先前选的 blur/sharpen 不再最优;
    // 第二轮在新 alpha 下重搜边缘,误差只降不升。流畅档一轮保速度。
    let passes = if qp.grid == 0 { 1 } else { 2 };
    for _pass in 0..passes {
    // 精修: 边缘模糊/锐化/字重/拉伸/字号邻域细搜(匹配原图灰度边缘)
    let (bs, bst, bsz) = (calib.shift, calib.stretch, calib.size_f);
    let blurs: &[f32] = match qp.grid { 0 => &[0.15, 0.3], 2 => &[0.0, 0.08, 0.15, 0.22, 0.3, 0.38, 0.45], _ => &[0.0, 0.15, 0.3, 0.45] };
    let sharps: &[f32] = match qp.grid { 0 => &[0.0, 0.06, 0.12], 2 => &[0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18], _ => &[0.0, 0.06, 0.12, 0.18] };
    let dshifts: &[f32] = match qp.grid { 0 => &[-0.075, 0.0, 0.075], 2 => &[-0.15, -0.11, -0.075, -0.04, 0.0, 0.04, 0.075, 0.11, 0.15], _ => &[-0.15, -0.075, 0.0, 0.075, 0.15] };
    let dstretches: &[f32] = match qp.grid { 0 => &[0.0], 2 => &[-0.04, -0.02, 0.0, 0.02, 0.04], _ => &[-0.04, 0.0, 0.04] };
    let dsizes: &[f32] = match qp.grid { 0 => &[0.0], 2 => &[-0.015, -0.008, 0.0, 0.008, 0.015], _ => &[-0.015, 0.0, 0.015] };
    // 精修并行随质量档(候选分块多线程评估取最小)
    let mut fine_cands: Vec<[f32; 5]> = Vec::new();
    for &blur in blurs { for &sharpen in sharps { for &dshift in dshifts {
        for &dstretch in dstretches { for &dsize in dsizes {
            fine_cands.push([blur, sharpen, dshift, dstretch, dsize]);
        }}
    }}}
    let (ce, cg, cgn) = (calib.erode, calib.gamma, calib.gain);
    let eval_fine = |c: &[f32; 5]| -> f32 {
        eval(&best_rendered, bs + c[2], bst + c[3], bsz + c[4], 0.0, 0.0, c[0], c[1], ce, cg, cgn)
    };
    let best_fine = parallel_min(&fine_cands, qp.parallel, &eval_fine);
    if let Some((err, c)) = best_fine { if err < calib.err {
        calib.err = err; calib.shift = bs + c[2]; calib.stretch = bst + c[3];
        calib.size_f = bsz + c[4]; calib.blur = c[0]; calib.sharpen = c[1];
    }}
    // alpha 细化精修: erode/gamma/gain 搜索,目标肉眼粗细=邻字。
    // gain 上限 1.30 防饱和;细化后墨芯靠 gain 提,不靠膨胀增粗边缘。
    let erodes: &[f32] = match qp.grid { 0 => &[0.03, 0.06, 0.09], 2 => &[0.0, 0.03, 0.06, 0.09, 0.11, 0.13], _ => &[0.0, 0.03, 0.06, 0.09, 0.13] };
    let gammas: &[f32] = match qp.grid { 0 => &[1.06, 1.12], 2 => &[1.0, 1.06, 1.12, 1.16, 1.20], _ => &[1.0, 1.06, 1.12, 1.20] };
    let gains: &[f32] = match qp.grid { 0 => &[1.08, 1.16], 2 => &[1.0, 1.08, 1.12, 1.16, 1.20, 1.24, 1.30], _ => &[1.0, 1.08, 1.16, 1.24, 1.30] };
    let ashifts: &[f32] = match qp.grid { 0 => &[0.0], 2 => &[-0.1, -0.05, 0.0, 0.05, 0.1], _ => &[-0.1, 0.0, 0.1] };
    let mut alpha_cands: Vec<[f32; 4]> = Vec::new();
    for &erode in erodes { for &gamma in gammas { for &gain in gains { for &dshift in ashifts {
        alpha_cands.push([erode, gamma, gain, dshift]);
    }}}}
    let (cs, cst, csz, cb, csh) = (calib.shift, calib.stretch, calib.size_f, calib.blur, calib.sharpen);
    let eval_alpha = |c: &[f32; 4]| -> f32 {
        eval(&best_rendered, cs + c[3], cst, csz, 0.0, 0.0, cb, csh, c[0], c[1], c[2])
    };
    if let Some((err, c)) = parallel_min(&alpha_cands, qp.parallel, &eval_alpha) {
        if err < calib.err {
            calib.err = err; calib.erode = c[0]; calib.gamma = c[1];
            calib.gain = c[2]; calib.shift = cs + c[3];
        }
    }
    } // 坐标下降轮次结束
    // 偏移精修: 基线/字心偏移半像素步进试(逐像素处理: 原字基线常落在
    // 半像素上,整数偏移会让笔画灰度分布整体错半格、边缘一侧实一侧虚),
    // 偏移越大惩罚越大防过拟合,上限 2px
    let off: i32 = match qp.grid { 0 => 2, _ => 4 }; // 半像素单位,上限2px
    for dy in -off..=off { for dx in -off..=off {
        let (fx, fy) = (dx as f32 * 0.5, dy as f32 * 0.5);
        let err = eval(&best_rendered, calib.shift, calib.stretch, calib.size_f,
            fx, fy, calib.blur, calib.sharpen,
            calib.erode, calib.gamma, calib.gain)
            + 0.002 * (fx.abs() + fy.abs());
        if err < calib.err { calib.err = err; calib.dx = fx; calib.dy = fy; }
    }}
    Some(calib)
}


/// 主行定位: 用户框选宽松时框内混入绿牌/柱子/下一行,整框采样背景必错。
/// 行投影分带: 明暗极性逐像素判墨迹,选墨量大且宽高比符合字数的主行带。
pub fn refine_line_box(img: &Img, b: BBox, n: usize) -> BBox {
    if n < 2 || b.w < 24 || b.h < 12 { return b; }
    let mut clusters: HashMap<(u8,u8,u8), Vec<[u8;3]>> = HashMap::new();
    for y in b.y..b.y+b.h { for x in b.x..b.x+b.w {
        if x<0||y<0||x>=img.width() as i32||y>=img.height() as i32 { continue; }
        let q=px(img,x,y); clusters.entry((q[0]/16,q[1]/16,q[2]/16)).or_default().push(q);
    }}
    let Some(dom)=clusters.values().max_by_key(|v|v.len()) else { return b };
    let bg=median3(dom); let lb=lum(bg);
    let ink_at=|x:i32,y:i32| -> bool {
        let q=px(img,x,y); let lq=lum(q);
        if lb>110.0 { lq<lb-42.0 || (q[0] as i32-q[1] as i32>22 && lq<175.0) }
        else { lq>lb+42.0 }
    };
    let rows: Vec<usize>=(0..b.h).map(|dy|
        (0..b.w).filter(|&dx| ink_at(b.x+dx,b.y+dy)).count()).collect();
    // 分带: 行墨量>=3,允许2行间隙
    let mut bands: Vec<(i32,i32)>=Vec::new();
    let mut y=0i32;
    while y<b.h {
        if rows[y as usize]>=4 {
            let start=y; let mut last=y; let mut gap=0;
            while y<b.h && gap<=1 {
                if rows[y as usize]>=4 { last=y; gap=0; } else { gap+=1; }
                y+=1;
            }
            bands.push((start,last));
        } else { y+=1; }
    }
    let (mut best,mut best_score)=(b,0f32);
    for (y0,y1) in bands {
        let hh=y1-y0+1; if hh<7 { continue; }
        let mut xs: Vec<i32>=Vec::new(); let mut ink_n=0usize;
        for dy in y0..=y1 { for dx in 0..b.w {
            if ink_at(b.x+dx,b.y+dy) { xs.push(dx); ink_n+=1; }
        }}
        if xs.len()<20 { continue; }
        xs.sort_unstable();
        let x_lo=xs[xs.len()/50]; let x_hi=xs[xs.len()*49/50];
        let extent=(x_hi-x_lo+1) as f32;
        let ratio=extent/(n as f32*hh as f32);
        if ratio<0.45 || ratio>1.9 { continue; }
        let score=ink_n as f32/(1.0+(ratio-0.95).abs()*1.4);
        if score>best_score { best_score=score;
            best=BBox{x:b.x+x_lo-2,y:b.y+y0-2,w:extent as i32+4,h:hh+4}; }
    }
    best
}

/// 只改差异字(整行自校准): 框选整行、只改一两个字。
/// 切分字格测 pitch/基线/字高/笔画 -> 未改字校准字体/字重/字号/拉伸/偏移
/// -> 只重绘改动字(裁剪区外逐字节不动) -> 自查邻字统计,不达标调参重试一轮。
pub fn replace_text(img: &mut Img, b: BBox, text: &str, p: &Params, custom_font: Option<&str>)
    -> Result<Report, String> {
    gpu::set_config(&p.accel, &p.quality);
    let qp = quality_profile(&p.quality);
    // 原文字自动识别: 用户只填新文字。框选沿边缘逐像素切字逐字 OCR,
    // 识别不对后续样式校准全错位,所以低置信只提示不硬改(界面已确认)。
    let p_owned;
    let p = if p.orig_text.is_empty() {
        match ocr::ocr_line_fast(img, b, &p.accel) {
            Ok(mut r) if !r.text.is_empty() => {
                ocr::correct_sign_phrase(&mut r);
                eprintln!("[motype] 自动识别原文字「{}」置信{:.2} backend={} {}",
                    r.text, r.conf, r.backend, r.note);
                let mut q = p.clone(); q.orig_text = r.text; p_owned = q; &p_owned
            }
            _ => p,
        }
    } else { p };
    let orig: Vec<char> = p.orig_text.chars().collect();
    let new: Vec<char> = text.chars().collect();
    // 构建24双行蓝牌拆行替换: 整牌当一行切格时字格高=整牌高,
    // 新字跨两行、pitch被压窄、原字残留(实测新字高88跨上下行)。
    // 结构判定(省份字+字母+字母数字串)+蓝底占比+框高宽比确认
    // 双行牌后,上行(前2字)/下行(其余)分别按行框递归替换,
    // 行内pitch/基线/字高各自校准,位置融合与残留清扫才成立。
    if orig.len() == new.len() && orig.len() >= 6
        && ('\u{4e00}'..='\u{9fff}').contains(&orig[0])
        && orig[1].is_ascii_alphabetic()
        && orig[2..].iter().all(|c| c.is_ascii_alphanumeric())
        && b.h as f32 > b.w as f32 * 0.45 {
        let (mut blue, mut tot) = (0usize, 0usize);
        for y in b.y..b.y + b.h { for x in b.x..b.x + b.w {
            let pxv = px(img, x, y); tot += 1;
            if pxv[2] > 90 && pxv[2] as i32 - pxv[0] as i32 > 35 { blue += 1; }
        }}
        if tot > 0 && blue as f32 / tot as f32 >= 0.35 {
            // 牌面范围由蓝底像素分位定: 用户框紧/偏时墨迹框会混入
            // 牌外白背景或切掉末字,pitch偏移一格新字落邻字位置。
            // 扩25%搜蓝底,2%-98%分位去噪点定牌面,再按行比例切。
            let (ex, ey) = (b.w / 4, b.h / 4);
            let (mut bxs, mut bys) = (Vec::new(), Vec::new());
            for y in b.y - ey..b.y + b.h + ey { for x in b.x - ex..b.x + b.w + ex {
                let pxv = px(img, x, y);
                if pxv[2] > 90 && pxv[2] as i32 - pxv[0] as i32 > 35 {
                    bxs.push(x); bys.push(y);
                }
            }}
            bxs.sort_unstable(); bys.sort_unstable();
            let pct = |v: &[i32], q: f32| -> i32 {
                if v.is_empty() { 0 } else { v[((v.len() as f32 * q) as usize).min(v.len() - 1)] }
            };
            let (px0, px1) = (pct(&bxs, 0.02), pct(&bxs, 0.98));
            let (py0, py1) = (pct(&bys, 0.02), pct(&bys, 0.98));
            let (pw, ph) = ((px1 - px0).max(b.w / 2), (py1 - py0).max(b.h / 2));
            let rows = [
                (0usize, 2usize, BBox { x: px0 + (pw as f32 * 0.14) as i32,
                    y: py0, w: (pw as f32 * 0.72) as i32, h: (ph as f32 * 0.44) as i32 }),
                (2usize, orig.len(), BBox { x: px0,
                    y: py0 + (ph as f32 * 0.44) as i32,
                    w: pw, h: (ph as f32 * 0.56) as i32 }),
            ];
            let mut last: Option<Report> = None;
            for (s, e, rb) in rows {
                if orig[s..e] == new[s..e] { continue; }
                let mut rp = p.clone();
                rp.orig_text = orig[s..e].iter().collect();
                let row_new: String = new[s..e].iter().collect();
                let r = replace_text(img, rb, &row_new, &rp, custom_font)?;
                last = Some(r);
            }
            if let Some(mut r) = last {
                r.note = format!("双行蓝牌拆行替换; {}", r.note);
                return Ok(r);
            }
        }
    }
    if orig.len() == new.len() && orig.len() > 1 {
        let diff: Vec<usize> = (0..orig.len()).filter(|&i| orig[i] != new[i]).collect();
        if !diff.is_empty() {
            // 宽松框选污染检测: 墨迹填满整框或背景噪声大时先定位主行
            let (st0, _) = analyze(img, b);
            let b = if st0.bg_model.noise > 9.0
                || (st0.ink.w >= b.w-2 && st0.ink.h >= b.h-2) {
                refine_line_box(img, b, orig.len())
            } else { b };
            let (mut st, fg_mask) = analyze(img, b);
            // 主行带裁剪: 框含下一行顶部/下方小字时 ink.h 虚高,字格高含
            // 下一行致拼字基线错位、擦除伤下行(年年体字糊/办公小字)。
            // 行投影找峰值行所在墨带,低行间隙>=2 即断带,只保留主行。
            {
                let bw0=b.w.max(1) as usize; let bh0=b.h.max(1) as usize;
                let rows:Vec<usize>=(0..bh0).map(|y|(0..bw0).filter(|&x|fg_mask[y*bw0+x]).count()).collect();
                if let Some((peak_y,&peak)) = rows.iter().enumerate().max_by_key(|(_,v)|*v) {
                    let thr=(peak as f32*0.06).max(3.0) as usize;
                    let (mut y0,mut y1,mut gap)=(peak_y,peak_y,0usize);
                    while y0>0 { if rows[y0-1]>=thr { y0-=1; gap=0; } else { gap+=1; if gap>=2 { break; } y0-=1; } }
                    gap=0;
                    while y1+1<bh0 { if rows[y1+1]>=thr { y1+=1; gap=0; } else { gap+=1; if gap>=2 { break; } y1+=1; } }
                    while y0<peak_y && rows[y0]<thr { y0+=1; }
                    while y1>peak_y && rows[y1]<thr { y1-=1; }
                    let band_h=(y1-y0+1) as i32;
                    if band_h>=10 && band_h < st.ink.h {
                        st.ink.y=b.y+y0 as i32; st.ink.h=band_h;
                    }
                }
            }
            let n = orig.len();
            let mut cell_w = st.ink.w as f32 / n as f32;
            // 列投影找字间谷底吸附边界(带距离惩罚,防吸到字内空隙)
            let bw = b.w.max(1) as usize;
            let col_ink: Vec<usize> = (0..bw).map(|cx| {
                (0..b.h.max(1) as usize).filter(|&cy| fg_mask[cy * bw + cx]).count()
            }).collect();
            let boundary = |i: usize| -> i32 {
                if i == 0 { return st.ink.x; }
                if i == n { return st.ink.x + st.ink.w; }
                let expect = st.ink.x as f32 + cell_w * i as f32;
                // 列投影谷底吸附: 窗口/惩罚经三图实测,收窄会让拼字源格
                // 切窄变形(健康招牌样本),保持 0.32 窗口+距离惩罚
                let lo = (expect - cell_w * 0.32) as i32;
                let hi = (expect + cell_w * 0.32) as i32;
                let mut best = expect as i32;
                let mut best_score = f32::MAX;
                for x in lo..=hi {
                    let cx = x - b.x;
                    if cx >= 0 && (cx as usize) < bw {
                        let score = col_ink[cx as usize] as f32 * 4.0
                            + (x as f32 - expect).abs();
                        if score < best_score { best_score = score; best = x; }
                    }
                }
                best
            };
            let orig_img = img.clone();
            let mut cells: Vec<BBox> = (0..n).map(|i| {
                let (x0, x1) = (boundary(i), boundary(i + 1));
                BBox { x: x0, y: st.ink.y, w: (x1 - x0).max(4), h: st.ink.h }
            }).collect();
            // 单字边缘吸附: 每格逐像素连通域只取主字簇,下行/小字/logo
            // 不进字格统计(框选过大根因)。吸附框定字高/基线/字心,
            // 字格 y/h 收缩到主行带,擦除/拼字/回填只在带内。
            let snapped: Vec<Option<BBox>> = cells.iter()
                .map(|c| snap_ink(&orig_img, *c, st.fg, &st.bg_model)).collect();
            let snap_ok: Vec<BBox> = snapped.iter().flatten().cloned().collect();
            if snap_ok.len() >= 2 {
                let top = median_f(snap_ok.iter().map(|s| s.y as f32).collect()) as i32;
                let sh = median_f(snap_ok.iter().map(|s| s.h as f32).collect()) as i32;
                if sh >= 6 && sh < st.ink.h {
                    for c in cells.iter_mut() { c.y = top - 1; c.h = sh + 2; }
                    st.ink.y = top - 1; st.ink.h = sh + 2;
                }
            }
            // 图标/logo混入墨迹框: cell_w与吸附字宽远超字高时,墨迹框含
            // 图标致pitch虚大、改动字错位压邻字且原字没擦净(发光小字样本:
            // pitch13.9/字宽17/字高12,真pitch约12)。按吸附字高重切格,
            // 左锚墨迹起点,图标落到末字格外。
            let (mut cells, mut snapped) = (cells, snapped);
            if snap_ok.len() >= 2 {
                let mh0 = median_f(snap_ok.iter().map(|s| s.h as f32).collect());
                let mw0 = median_f(snap_ok.iter().map(|s| s.w as f32).collect());
                if mh0 >= 8.0 && cell_w > mh0 * 1.18 && mw0 > mh0 * 1.20 {
                    let pw = mh0.max(6.0);
                    for i in 0..n {
                        cells[i].x = st.ink.x + (pw * i as f32).round() as i32;
                        cells[i].w = pw.round() as i32;
                    }
                    snapped = cells.iter()
                        .map(|c| snap_ink(&orig_img, *c, st.fg, &st.bg_model)).collect();
                    cell_w = pw;
                }
            }
            let mut cell_stats: Vec<Style> = cells.iter()
                .map(|c| analyze(&orig_img, *c).0).collect();
            for (i, s) in snapped.iter().enumerate() {
                if let Some(bb) = s { cell_stats[i].ink = *bb; }
            }
            let unchanged: Vec<usize> = (0..n).filter(|i| !diff.contains(i)).collect();
            let stat_idx: Vec<usize> = if unchanged.is_empty() { (0..n).collect() } else { unchanged.clone() };
            let sane = |s: &Style| s.ink.w as f32 > cell_w * 0.3
                && (s.ink.w as f32) < cell_w * 1.2
                && s.ink.h as f32 > st.ink.h as f32 * 0.4
                && s.ink.h as f32 <= st.ink.h as f32 * 1.1;
            let good: Vec<usize> = stat_idx.iter().cloned()
                .filter(|&i| sane(&cell_stats[i])).collect();
            let stat_idx = if good.len() >= 2 { good } else { stat_idx };
            let median_w = median_f(stat_idx.iter().map(|&i| cell_stats[i].ink.w as f32).collect());
            let median_h = median_f(stat_idx.iter().map(|&i| cell_stats[i].ink.h as f32).collect());
            let median_stroke = median_f(stat_idx.iter().map(|&i| cell_stats[i].stroke).collect());
            // pitch/基线: 未改字墨迹中心线性回归
            let (mut pitch, mut base_cx, mut base_cy, mut cy_slope) =
                (cell_w, st.ink.x as f32 + median_w / 2.0,
                 st.ink.y as f32 + median_h / 2.0, 0f32);
            if stat_idx.len() >= 2 {
                let (mut sx, mut sy, mut sxx, mut sxy, mut syy) = (0f64, 0f64, 0f64, 0f64, 0f64);
                for &i in &stat_idx {
                    let cx = cell_stats[i].ink.x as f64 + cell_stats[i].ink.w as f64 / 2.0;
                    let cy = cell_stats[i].ink.y as f64 + cell_stats[i].ink.h as f64 / 2.0;
                    sx += i as f64; sy += cx; sxx += (i * i) as f64;
                    sxy += i as f64 * cx; syy += cy;
                }
                let m = stat_idx.len() as f64;
                let den = m * sxx - sx * sx;
                if den.abs() > 0.5 {
                    let slope = (m * sxy - sx * sy) / den;
                    if slope > cell_w as f64 * 0.6 && slope < cell_w as f64 * 1.45 {
                        // 与字格宽先验混合: 辉光连片时墨迹中心回归偏小,
                        // 单用回归 pitch 会让改动字偏位挤邻字
                        // 高字形(数字/字母高≈1.6*pitch)墨心回归易被
                        // 边框/辉光压缩(蓝底白字牌面字格间距实测),更信字格宽先验
                        let tall = median_h > cell_w * 1.35;
                        pitch = if tall {
                            (slope as f32 * 0.25 + cell_w * 0.75)
                                .clamp(cell_w * 0.90, cell_w * 1.10)
                        } else {
                            (slope as f32 * 0.5 + cell_w * 0.5)
                                .clamp(cell_w * 0.82, cell_w * 1.18)
                        };
                        base_cx = ((sy - slope * sx) / m) as f32;
                    }
                }
                base_cy = (syy / m) as f32;
                // 基线斜率(整行倾斜时字心 y 随位置漂移)
                let (mut sxy2, mut sy2) = (0f64, 0f64);
                for &i in &stat_idx {
                    let cy = cell_stats[i].ink.y as f64 + cell_stats[i].ink.h as f64 / 2.0;
                    sxy2 += i as f64 * cy; sy2 += cy;
                }
                if den.abs() > 0.5 {
                    cy_slope = (((m * sxy2 - sx * sy2) / den) as f32).clamp(-pitch * 0.2, pitch * 0.2);
                    base_cy = ((sy2 - (cy_slope as f64) * sx) / m) as f32;
                }
            }
            // 整行自校准(大字干净文本;小字用邻字统计 fit,校准误差不可信)
            let calib = if custom_font.is_none() && unchanged.len() >= 2 && median_h >= 17.0 {
                let allowed: Vec<&str> = if p.style == "auto" {
                    vec!["sans", "serif", "kai", "fang"]
                } else { vec![match p.style.as_str() {
                    "serif" => "serif", "kai" => "kai", "fang" => "fang", _ => "sans" }] };
                let preferred = if p.style == "auto" {
                    auto_style(&orig_img, b, &st, &fg_mask,
                        &unchanged.iter().map(|&i| orig[i]).collect::<String>()).0
                } else { p.style.clone() };
                calibrate_line(&orig_img,
                    &unchanged.iter().map(|&i| (cells[i], orig[i])).collect::<Vec<_>>(),
                    median_h, &allowed, &preferred, &qp)
            } else { None };
            // 校准误差过大(发光小字掩膜连片)参数不可信,弃用走邻字统计
            let calib = calib.filter(|c| c.err < 0.45);
            // 字心回归防漂移: 吸附格混入下行时回归字心会跑出框选(蓝底白字牌面)
            base_cx = base_cx.clamp(st.ink.x as f32, (st.ink.x + st.ink.w) as f32);
            base_cy = base_cy.clamp(b.y as f32 + b.h as f32 / 2.0 - median_h * 0.35,
                b.y as f32 + b.h as f32 / 2.0 + median_h * 0.35);
            // 构建24: 小pitch时吸附字心噪声使斜率符号翻转,末字被推偏
            // 十余px;斜率钳制1.8px/字(约4度),真倾斜靠rotate补
            cy_slope = cy_slope.clamp(-pitch * 0.07, pitch * 0.07)
                .clamp(if pitch < 32.0 { -1.8 } else { -99.0 },
                       if pitch < 32.0 { 1.8 } else { 99.0 });
            let mut notes: Vec<String> = Vec::new();
            notes.push(format!("质量档{} 校准样本{} 搜索密度{} 重试上限{} 超采样{:.0}x 像素上限{}万 并行{} {}",
                qp.label, qp.calib_cells, qp.grid, qp.retry_rounds, qp.supersample,
                qp.max_pixels / 10000, qp.parallel, qp.model));
            if let Some(c) = &calib {
                notes.push(format!("校准 字体{}{} 字重偏移{:.2} 字号x{:.2} 拉伸x{:.2} 模糊{:.2} 锐化{:.2} 细化erode{:.2}/gamma{:.2}/gain{:.2} 偏移({:.1},{:.1}) 误差{:.4}",
                    c.style, if c.bold { "粗" } else { "" }, c.shift, c.size_f, c.stretch,
                    c.blur, c.sharpen, c.erode, c.gamma, c.gain, c.dx, c.dy, c.err));
            }
            notes.push(format!("背景{} #{:02x}{:02x}{:02x} 字色#{:02x}{:02x}{:02x} 色差ΔE{:.1} 渐变{:.1}/10px 噪声{:.1} 置信{:.2} 边界带宽{:.2}px 梯度{:.2}",
                st.bg_model.kind, st.bg[0], st.bg[1], st.bg[2],
                st.fg[0], st.fg[1], st.fg[2], st.delta_e,
                st.bg_model.grad, st.bg_model.noise, st.bg_model.confidence,
                st.edge_w, st.edge_grad));
            notes.push(format!("字格 pitch{:.1} 字宽{:.0} 字高{:.0} 笔画{:.2} 基线({:.1},{:.1})斜率{:.2} 格{:?}",
                pitch, median_w, median_h, median_stroke, base_cx, base_cy, cy_slope,
                cells.iter().map(|c|(c.x,c.y,c.w,c.h)).collect::<Vec<_>>()));
            let mut last: Option<Report> = None;
            for &i in &diff {
                let sub = cells[i];
                // 原字拼字优先: 新字在原行已有同字
                if let Some(j) = (0..n).find(|&j| j != i && orig[j] == new[i] && !diff.contains(&j)) {
                    // 拼字硬锁pitch槽: 只许在目标字槽内绘制/擦除,槽外
                    // glyph_copy逐字节恢复,邻字/下行零变化(年年边界)
                    let slot = BBox { x: (base_cx + pitch * i as f32 - pitch / 2.0).round() as i32,
                        y: sub.y, w: pitch.round() as i32, h: sub.h };
                    if let Some(r) = glyph_copy_at(&orig_img, img, cells[j], slot, Some((st.fg,&st.bg_model)), Some((base_cx + pitch * i as f32, base_cy + cy_slope * i as f32))) {
                        last = Some(r);
                        continue;
                    }
                }
                let snapshot = img.clone();
                let mut sp = p.clone();
                let (sub_st, _) = analyze_with(&orig_img, sub, Some((st.fg,&st.bg_model)));
                // 多场景自验(路牌/海报/手写/霓虹/包装): fit 超邻字格会让
                // 简单字形(车/大/皇)渲染溢格盖邻字、与擦除残留叠字。
                // 字高硬顶邻字中位*1.05,字宽硬顶 pitch*0.98,宁略小不溢格。
                // 字高硬顶 pitch*1.08: 手写本格线/图标把 median_h 撑到
                // 134(pitch102),新字大一号盖邻行;汉字近方形,高不超 pitch
                // 字高硬顶按字形: 汉字方字 pitch*1.08;数字/字母高
                // ≈1.6*pitch(蓝底白字样本被压到24px真高约40),放宽到2.1
                let h_cap = if orig[i].is_ascii_alphanumeric() { pitch * 1.65 }
                    else { pitch * 1.08 };
                let fit_h = (median_h * calib.as_ref().map_or(1.0, |c| c.size_f))
                    .min(median_h * 1.05).min(h_cap);
                sp.fit_w = Some(median_w.max(pitch*0.88).min(pitch * 0.98));
                sp.line_fg = Some(st.fg); sp.line_bg = Some(st.bg_model.clone());
                sp.fit_h = Some(fit_h);
                sp.fit_cx = Some((base_cx + pitch * i as f32).clamp(b.x as f32, (b.x + b.w) as f32));
                sp.fit_cy = Some((base_cy + cy_slope * i as f32).clamp(b.y as f32, (b.y + b.h) as f32));
                sp.fit_stroke = Some(median_stroke.min(median_h*0.24).max(1.0));
                // 裁剪硬边界: 横向出字格1px,纵向只在吸附主行带内,
                // 辉光再大不许盖图标/小字/邻行
                // clip 与用户框选求交: 字格定位漂移时新字不许画到框外(蓝底白字样本画到框外)
                let cx0 = (sub.x - 1).max(b.x - 2); let cy0 = (sub.y - 4).max(b.y - 6);
                let cx1 = (sub.x + sub.w + 1).min(b.x + b.w + 2);
                let cy1 = (sub.y + sub.h).min(b.y + b.h + 2);
                sp.clip = Some(BBox { x: cx0, y: cy0,
                    w: (cx1 - cx0).max(4), h: (cy1 - cy0).max(4) });
                if p.rotate.is_none() {
                    // 基线斜率优先(实拍透视倾斜),无斜率才用整行倾斜角
                    let slope_deg = (cy_slope / pitch.max(1.0)).atan() * 180.0 / std::f32::consts::PI;
                    sp.rotate = Some(if slope_deg.abs() > 0.4 || median_h < 24.0 { slope_deg.clamp(-4.0,4.0) } else { st.angle }); // 小字列质心倾斜误判可达6度致字歪,只信字心回归
                }
                if let Some(c) = &calib {
                    sp.style = c.style.clone();
                    sp.force_bold = Some(if p.style=="kai" { false } else { c.bold });
                    sp.weight = Some(c.shift);
                    sp.fit_stretch = Some(c.stretch);
                    if p.blur.is_none() { sp.blur = Some(c.blur); }
                    sp.sharpen = Some(c.sharpen);
                    sp.alpha_erode = Some(c.erode);
                    sp.alpha_gamma = Some(c.gamma);
                    sp.alpha_gain = Some(c.gain);
                    sp.dx = p.dx + c.dx;
                    sp.dy = p.dy + c.dy;
                }
                if sub_st.ink.h > 0 {
                    sp.size_pct = (p.size_pct * fit_h / sub_st.ink.h as f32).clamp(50.0, 170.0);
                }
                sp.orig_text = orig[i].to_string();
                sp.align = "center".into();
                let mut report = replace_core(img, sub, &new[i].to_string(), &sp, custom_font)?;
                // 自动放大自查: 改动字墨迹宽/高/笔画/中心 vs 邻字中位,
                // 不达标多轮调参重试保留更优(PS 来回检查的自动化)。
                // 大字用低阈值墨迹框量宽高: 灰边光环也算墨迹,人眼看得见;
                // 只量核心墨迹会把发灰偏宽误判成达标。
                let measure = |im: &Img, cell: BBox| -> (f32, f32, f32, f32, f32, f32, f32, f32, f32) {
                    let (m, _) = analyze(im, cell);
                    if median_h >= 32.0 {
                        let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
                        for y in cell.y - 4..cell.y + cell.h + 4 {
                            for x in cell.x - 2..cell.x + cell.w + 2 {
                                if x < 0 || y < 0 || x >= im.width() as i32
                                    || y >= im.height() as i32 { continue; }
                                if dist2(px(im, x, y), st.bg_model.at(x, y)) > 900 {
                                    x0 = x0.min(x); y0 = y0.min(y);
                                    x1 = x1.max(x); y1 = y1.max(y);
                                }
                            }
                        }
                        if x1 >= x0 {
                            let (area, mass, edge) = ink_stats(im, cell, st.fg, st.bg, Some(&st.bg_model));
                            return ((x1 - x0 + 1) as f32, (y1 - y0 + 1) as f32, m.stroke,
                                (x0 + x1) as f32 / 2.0, (y0 + y1) as f32 / 2.0,
                                area, mass, edge, m.edge_w);
                        }
                    }
                    let (area, mass, edge) = ink_stats(im, cell, st.fg, st.bg, Some(&st.bg_model));
                    (m.ink.w as f32, m.ink.h as f32, m.stroke,
                     m.ink.x as f32 + m.ink.w as f32 / 2.0,
                     m.ink.y as f32 + m.ink.h as f32 / 2.0, area, mass, edge, m.edge_w)
                };
                // 邻字低阈值墨迹中位(与改动字同口径;小字沿用核心墨迹中位)
                let bg_sat = st.bg.iter().max().unwrap().saturating_sub(*st.bg.iter().min().unwrap());
                let (target_w, target_h) = if median_h >= 32.0 { let _ = bg_sat;
                    let (mut ws, mut hs) = (Vec::new(), Vec::new());
                    for &j in &stat_idx {
                        let c = cells[j];
                        let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
                        for y in c.y - 4..c.y + c.h + 4 {
                            for x in c.x - 2..c.x + c.w + 2 {
                                if x < 0 || y < 0 || x >= orig_img.width() as i32
                                    || y >= orig_img.height() as i32 { continue; }
                                if dist2(px(&orig_img, x, y), st.bg_model.at(x, y)) > 900 {
                                    x0 = x0.min(x); y0 = y0.min(y);
                                    x1 = x1.max(x); y1 = y1.max(y);
                                }
                            }
                        }
                        if x1 >= x0 { ws.push((x1 - x0 + 1) as f32); hs.push((y1 - y0 + 1) as f32); }
                    }
                    if ws.len() >= 2 { (median_f(ws), median_f(hs)) } else { (median_w, median_h) }
                } else { (median_w, median_h) };
                // 邻字墨迹面积/墨量/边缘中位(同口径): 肉眼粗细看面积墨量,
                // 不只看笔画中位。不同字形面积天然有差,权重放软、超标重罚。
                let (mut areas, mut masses, mut edges, mut ews) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for &j in &stat_idx {
                    let (_, _, _, _, _, a, mm, e, ew) = measure(&orig_img, cells[j]);
                    if a > 0.0 { areas.push(a); masses.push(mm); edges.push(e); ews.push(ew); }
                }
                let (med_area, med_mass, med_edge, med_ew) =
                    (median_f(areas), median_f(masses), median_f(edges), median_f(ews));
                let score_of = |mw: f32, mh: f32, ms: f32, area: f32, mass: f32, edge: f32, ew: f32, mcx: f32, mcy: f32| -> f32 {
                    // 简单字形(卡)面积天然低于邻字中位,只重罚超标(肉眼粗)
                    // 与极端偏低(发淡),不拿面积比硬凑 1.0
                    let asym = |r: f32| -> f32 {
                        let l = r.max(0.05).ln();
                        if l > 0.14 { 1.6 * (l - 0.14) }
                        else if l < -0.60 { 0.8 * (-0.60 - l) } else { 0.0 }
                    };
                    // 构建21位置惩罚: 新字中心偏离pitch/基线回归(蓝底白字样本偏低)
                    ((mcx - (base_cx + pitch * i as f32)).abs()
                        + (mcy - (base_cy + cy_slope * i as f32)).abs()) / pitch.max(1.0) * 0.5
                    + (mw - target_w).abs() / target_w.max(1.0)
                        + (mh - target_h).abs() / target_h.max(1.0)
                        + (ms - median_stroke).abs() / median_stroke.max(1.0)
                        + if med_area > 0.0 { 0.45 * asym(area / med_area) } else { 0.0 }
                        + if med_mass > 0.0 { 0.35 * asym(mass / med_mass) } else { 0.0 }
                        + 0.40 * (edge - med_edge).abs()
                        + 1.20 * (edge - med_edge).max(0.0) // 光晕超标=阴影,重罚
                        // 边界带宽超邻字=模糊,重罚;过窄=假边轻罚
                        + if med_ew > 0.1 && ew / med_ew > 1.0 {
                            0.60 * (ew / med_ew - 1.0) } else if med_ew > 0.1 {
                            0.15 * (1.0 - ew / med_ew) } else { 0.0 }
                };
                let (mut mw, mut mh, mut ms, mut mcx, mut mcy,
                     mut marea, mut mmass, mut medge, mut mew) = measure(img, sub);
                let mut best_score = score_of(mw, mh, ms, marea, mmass, medge, mew, mcx, mcy);
                notes.push(format!("自查{} 宽{:.0}({:.0}%) 高{:.0}({:.0}%) 笔画{:.2}({:.0}%) 面积比{:.2} 墨量比{:.2} 边缘{:.2}/{:.2} 边界带宽{:.2}/{:.2}px",
                    new[i], mw, (mw - target_w).abs() / target_w.max(1.0) * 100.0,
                    mh, (mh - target_h).abs() / target_h.max(1.0) * 100.0,
                    ms, (ms - median_stroke).abs() / median_stroke.max(1.0) * 100.0,
                    if med_area > 0.0 { marea / med_area } else { 0.0 },
                    if med_mass > 0.0 { mmass / med_mass } else { 0.0 },
                    medge, med_edge, mew, med_ew));
                let mut best_img = img.clone();
                let mut cur_sp = sp.clone();
                for round in 0..qp.retry_rounds {
                    // 小字辉光笔画中位虚高,笔画误差不可信,只看宽高极端偏差才重试
                    // 发光小字自查量高易崩(辉光阈值把字芯量成5px),量测
                    // 低于目标一半视为不可信,不据此放大重试洗掉字形
                    let need = mw > target_w*0.5 && mh > target_h*0.5 && ((median_h >= 24.0 && best_score > 0.24)
                        || (median_h >= 24.0 && medge - med_edge > 0.07) // 阴影触发收边重试
                        || (median_h >= 24.0 && med_ew > 0.1 && mew / med_ew > 1.35) // 边界模糊触发收边
                        || (mw - target_w).abs() / target_w.max(1.0) > 0.38
                        || (mh - target_h).abs() / target_h.max(1.0) > 0.38);
                    if !need { break; }
                    *img = snapshot.clone();
                    let mut sp2 = cur_sp.clone();
                    // 构建24: 量测含原字残留时宽高虚大,照单收缩会把新字
                    // 缩小一号;收缩下限按pitch/字高钳制,宁留残留待清扫
                    let w_floor = if orig[i].is_ascii_alphanumeric() {
                        (median_w * 0.70).max(pitch * 0.78)
                    } else { median_w * 0.70 };
                    sp2.fit_w = Some((cur_sp.fit_w.unwrap_or(median_w) * target_w / mw)
                        .clamp(w_floor, (median_w * 1.35).max(w_floor)));
                    sp2.fit_h = Some((cur_sp.fit_h.unwrap_or(fit_h) * target_h / mh)
                        .clamp(fit_h * 0.85, fit_h * 1.35));
                    if let Some(w0) = cur_sp.weight {
                        sp2.weight = Some((w0 - (ms - median_stroke) / 2.0).clamp(-0.9, 0.6));
                    }
                    // 面积/墨量超邻字=肉眼粗: 加细化降增益;偏细则反向
                    if med_area > 0.0 {
                        let ar = marea / med_area;
                        if ar > 1.15 {
                            sp2.alpha_erode = Some((cur_sp.alpha_erode.unwrap_or(0.04) + 0.03).min(0.18));
                            sp2.alpha_gain = Some((cur_sp.alpha_gain.unwrap_or(1.15) - 0.06).max(0.95));
                            if let Some(w0) = sp2.weight { sp2.weight = Some((w0 - 0.08).max(-0.9)); }
                        } else if ar < 0.45 {
                            sp2.alpha_erode = Some((cur_sp.alpha_erode.unwrap_or(0.04) - 0.02).max(0.0));
                            sp2.alpha_gain = Some((cur_sp.alpha_gain.unwrap_or(1.15) + 0.05).min(1.30));
                        }
                    }
                    // 光晕超标收边: 降模糊/提锐化/加腐蚀 gamma,只贴笔画不贴灰裙
                    if medge - med_edge > 0.05 || (med_ew > 0.1 && mew / med_ew > 1.25) {
                        if let Some(b0) = cur_sp.blur { sp2.blur = Some((b0 * 0.5).max(0.0)); }
                        sp2.sharpen = Some((cur_sp.sharpen.unwrap_or(0.0) + 0.07).min(0.24));
                        sp2.alpha_erode = Some((cur_sp.alpha_erode.unwrap_or(0.04) + 0.02).min(0.18));
                        sp2.alpha_gamma = Some((cur_sp.alpha_gamma.unwrap_or(1.08) + 0.04).min(1.30));
                    }
                    // 量测中心混入残留旧字/邻行时偏差可达十余px,照单
                    // 修正会把新字推离字格(蓝底白字样本下漂);单轮修正钳制
                    sp2.dx += ((base_cx + pitch * i as f32) - mcx).clamp(-1.5, 1.5);
                    sp2.dy += ((base_cy + cy_slope * i as f32) - mcy).clamp(-1.5, 1.5);
                    report = replace_core(img, sub, &new[i].to_string(), &sp2, custom_font)?;
                    let (w2, h2, s2, cx2, cy2, a2, mm2, e2, ew2) = measure(img, sub);
                    let sc2 = score_of(w2, h2, s2, a2, mm2, e2, ew2, cx2, cy2);
                    notes.push(format!("重试{}{} 宽{:.0} 高{:.0} 笔画{:.2} 面积比{:.2} 分{:.2}",
                        new[i], round + 1, w2, h2, s2,
                        if med_area > 0.0 { a2 / med_area } else { 0.0 }, sc2));
                    if sc2 < best_score {
                        best_score = sc2; best_img = img.clone(); cur_sp = sp2;
                        mw = w2; mh = h2; ms = s2; mcx = cx2; mcy = cy2;
                        marea = a2; mmass = mm2; medge = e2; mew = ew2;
                    } else {
                        notes.push("重试未改善,保留更优版".into());
                        break;
                    }
                }
                *img = best_img;
                // 硬边界兜底: 裁剪区外逐字节恢复原图,擦除膨胀不伤邻行
                if let Some(c) = sp.clip {
                    for iy in c.y - 4..c.y + c.h + 4 {
                        for ix in c.x - 4..c.x + c.w + 4 {
                            if ix >= c.x && ix < c.x + c.w && iy >= c.y && iy < c.y + c.h { continue; }
                            if ix < 0 || iy < 0 || ix >= img.width() as i32
                                || iy >= img.height() as i32 { continue; }
                            let p = *snapshot.get_pixel(ix as u32, iy as u32);
                            img.put_pixel(ix as u32, iy as u32, p);
                        }
                    }
                }
                last = Some(report);
            }
            // 整行硬锁: 差异字pitch槽外逐字节恢复原图,边界锁死,
            // 其他字/图标/下行零变化(diff可验)
            {
                // 构建26槽收紧: 旧槽横向出pitch槽1px/纵向+12px会改到
                // 邻字边缘与下行正常像素;收为pitch槽内+纵向2px辉光带
                let slots: Vec<BBox> = diff.iter().map(|&i| BBox {
                    x: (base_cx + pitch * i as f32 - pitch / 2.0).round() as i32,
                    y: cells[i].y - 2, w: pitch.round() as i32, h: cells[i].h + 4 }).collect();
                // 只恢复框选行附近区域,不全图逐像素(大图几十MB性能)
                let (rx0, ry0) = ((b.x - 8).max(0), (b.y - 8).max(0));
                let (rx1, ry1) = ((b.x + b.w + 8).min(img.width() as i32),
                                  (b.y + b.h + 16).min(img.height() as i32));
                for iy in ry0..ry1 { for ix in rx0..rx1 {
                    if slots.iter().any(|c| ix >= c.x && ix < c.x + c.w && iy >= c.y && iy < c.y + c.h) { continue; }
                    let p0 = *orig_img.get_pixel(ix as u32, iy as u32);
                    if *img.get_pixel(ix as u32, iy as u32) != p0 {
                        img.put_pixel(ix as u32, iy as u32, p0);
                    }
                }}
            }
            let mut report = last.unwrap();
            report.note = notes.join("; ");
            return Ok(report);
        }
    }
    replace_core(img, b, text, p, custom_font)
}

// ---------- PDF 导入(纯Rust hayro 渲染) / 导出(图片PDF) ----------
/// 带签名检测: 签名字典/ByteRange。导出为图片 PDF 后签名必然失效,UI 须提示。
pub fn pdf_signed(data: &[u8]) -> bool {
    let has = |pat: &[u8]| data.windows(pat.len()).any(|w| w == pat);
    has(b"/ByteRange") || has(b"/Sig") || has(b"/AcroForm")
}
pub fn pdf_pages(data: &[u8]) -> Result<usize, String> {
    let pdf = hayro::hayro_syntax::Pdf::new(data.to_vec())
        .map_err(|e| format!("PDF 打开失败: {e:?}"))?;
    Ok(pdf.pages().len())
}
/// 未嵌入字体回退(构建31修PDF文字丢失): 国产PDF常用STSong/SimSun等
/// 未嵌入CID字体,旧hayro直接丢字。升级hayro0.10(embed-cmaps)+
/// 回退到系统中文宋体/黑体/雅黑渲染,文字完整出现。
fn pdf_settings() -> hayro::hayro_interpret::InterpreterSettings {
    use hayro::hayro_interpret::font::FontQuery;
    use std::sync::OnceLock;
    // 系统字体只读一次缓存(宋体/黑体各一份),避免每页重读几十MB
    static SERIF: OnceLock<Option<(hayro::hayro_interpret::font::FontData, u32)>> = OnceLock::new();
    static SANS: OnceLock<Option<(hayro::hayro_interpret::font::FontData, u32)>> = OnceLock::new();
    fn load(paths: &[&str]) -> Option<(hayro::hayro_interpret::font::FontData, u32)> {
        for p in paths {
            if let Ok(d) = std::fs::read(p) {
                let idx = if p.contains("NotoSerifCJK") || p.contains("NotoSansCJK") { 2 } else { 0 };
                return Some((Arc::new(d) as hayro::hayro_interpret::font::FontData, idx));
            }
        }
        None
    }
    hayro::hayro_interpret::InterpreterSettings {
        font_resolver: Arc::new(|q| match q {
            FontQuery::Standard(s) => Some(s.get_font_data()),
            FontQuery::Fallback(f) => {
                let cached = if f.is_serif {
                    SERIF.get_or_init(|| load(&[
                        "C:\\Windows\\Fonts\\simsun.ttc",
                        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
                        "C:\\Windows\\Fonts\\simhei.ttf"]))
                } else {
                    SANS.get_or_init(|| load(&[
                        "C:\\Windows\\Fonts\\msyh.ttc",
                        "C:\\Windows\\Fonts\\simhei.ttf",
                        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                        "C:\\Windows\\Fonts\\simsun.ttc"]))
                };
                cached.clone().or_else(|| Some(f.pick_standard_font().get_font_data()))
            }
        }),
        ..Default::default()
    }
}
pub fn pdf_render_page(data: &[u8], page: usize, dpi: f32) -> Result<Img, String> {
    let pdf = hayro::hayro_syntax::Pdf::new(data.to_vec())
        .map_err(|e| format!("PDF 打开失败: {e:?}"))?;
    let pages = pdf.pages();
    let pg = pages.get(page).ok_or_else(|| format!("页码超出范围,共 {} 页", pages.len()))?;
    let scale = (dpi / 72.0).clamp(0.5, 6.0);
    let cache = hayro::RenderCache::new();
    let pixmap = hayro::render(pg, &cache, &pdf_settings(),
        &hayro::RenderSettings::default(),
        &hayro::PixmapSettings { x_scale: scale, y_scale: scale,
            bg_color: hayro::vello_cpu::color::palette::css::WHITE });
    let (w, h) = (pixmap.width() as u32, pixmap.height() as u32);
    // 预乘RGBA白底合成后即普通RGBA
    ImageBuffer::from_raw(w, h, pixmap.data_as_u8_slice().to_vec())
        .ok_or_else(|| "PDF 渲染解码失败".to_string())
}
/// 多页图片 -> PDF(每页 JPEG 嵌入,页尺寸按 200dpi 换算)
pub fn images_to_pdf(pages: &[Img], dpi: f32) -> Result<Vec<u8>, String> {
    images_to_pdf_q(pages, dpi, 2)
}
/// 批量并行随质量档: 流畅1/均衡2/极致4 线程编码 PDF 页面
pub fn images_to_pdf_q(pages: &[Img], dpi: f32, parallel: usize) -> Result<Vec<u8>, String> {
    if pages.is_empty() { return Err("没有页面".into()); }
    let encode = |img: &Img| -> Result<Vec<u8>, String> {
        let mut buf = std::io::Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(img.clone())
            .write_to(&mut buf, image::ImageFormat::Jpeg).map_err(|e| e.to_string())?;
        Ok(buf.into_inner())
    };
    let threads = parallel.max(1).min(pages.len());
    let mut jpegs: Vec<Vec<u8>> = vec![Vec::new(); pages.len()];
    if threads <= 1 {
        for (i, img) in pages.iter().enumerate() { jpegs[i] = encode(img)?; }
    } else {
        let chunk = (pages.len() + threads - 1) / threads;
        let results: Vec<Result<Vec<(usize, Vec<u8>)>, String>> = std::thread::scope(|sc| {
            let handles: Vec<_> = pages.chunks(chunk).enumerate().map(|(ci, ch)| {
                let encode = &encode;
                sc.spawn(move || ch.iter().enumerate()
                    .map(|(j, img)| encode(img).map(|b| (ci * chunk + j, b)))
                    .collect::<Result<Vec<_>, String>>())
            }).collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("编码线程失败".into()))).collect()
        });
        for r in results { for (i, b) in r? { jpegs[i] = b; } }
    }
    let mut out: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets: Vec<usize> = Vec::new();
    let mut obj = |out: &mut Vec<u8>, offsets: &mut Vec<usize>, body: &[u8]| {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    };
    // 对象布局: 1=Catalog 2=Pages, 每页 i: 3+3i=Page 4+3i=Content 5+3i=Image
    let kids: Vec<String> = (0..pages.len()).map(|i| format!("{} 0 R", 3 + 3 * i)).collect();
    obj(&mut out, &mut offsets, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut out, &mut offsets,
        format!("<< /Type /Pages /Kids [{}] /Count {} >>", kids.join(" "), pages.len()).as_bytes());
    for (i, img) in pages.iter().enumerate() {
        let (w_pt, h_pt) = (img.width() as f32 * 72.0 / dpi, img.height() as f32 * 72.0 / dpi);
        obj(&mut out, &mut offsets, format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w_pt:.2} {h_pt:.2}] \
             /Resources << /XObject << /Im0 {} 0 R >> >> /Contents {} 0 R >>",
            5 + 3 * i, 4 + 3 * i).as_bytes());
        let content = format!("q {w_pt:.2} 0 0 {h_pt:.2} 0 0 cm /Im0 Do Q");
        let mut body = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        body.extend_from_slice(content.as_bytes());
        body.extend_from_slice(b"\nendstream");
        obj(&mut out, &mut offsets, &body);
        let mut body = format!(
            "<< /Type /XObject /Subtype /Image /Width {} /Height {} \
             /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n",
            img.width(), img.height(), jpegs[i].len()).into_bytes();
        body.extend_from_slice(&jpegs[i]);
        body.extend_from_slice(b"\nendstream");
        obj(&mut out, &mut offsets, &body);
    }
    let xref_pos = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes());
    for o in &offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n",
        offsets.len() + 1).as_bytes());
    Ok(out)
}

/// OCR: 调用系统 tesseract(需自行安装,中文需 chi_sim 语言包)
pub fn ocr(img: &Img) -> Result<Vec<(BBox, String, f32)>, String> {
    let tmp = std::env::temp_dir().join("scanps_ocr.png");
    img.save(&tmp).map_err(|e| e.to_string())?;
    let out = std::process::Command::new("tesseract")
        .args([tmp.to_str().unwrap(), "stdout", "--psm", "6", "-l", "chi_sim+eng", "tsv"])
        .output()
        .map_err(|_| "未安装 tesseract OCR。请安装 tesseract 及中文语言包,或手动框选文字。".to_string())?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut res = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 { continue; }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 12 { continue; }
        let conf: f32 = f[10].parse().unwrap_or(-1.0);
        let word = f[11].trim();
        if conf < 0.0 || word.is_empty() { continue; }
        let g = |k: usize| f[k].parse::<i32>().unwrap_or(0);
        res.push((BBox { x: g(6), y: g(7), w: g(8), h: g(9) }, word.to_string(), conf));
    }
    Ok(res)
}

// ---------- base64 ----------
const B64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
pub fn b64_encode(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len() * 4 / 3 + 4);
    for ch in data.chunks(3) {
        let n = ch.len();
        let v = ((ch[0] as u32) << 16) | ((if n > 1 { ch[1] } else { 0 } as u32) << 8)
            | (if n > 2 { ch[2] } else { 0 } as u32);
        s.push(B64[(v >> 18) as usize & 63] as char);
        s.push(B64[(v >> 12) as usize & 63] as char);
        s.push(if n > 1 { B64[(v >> 6) as usize & 63] as char } else { '=' });
        s.push(if n > 2 { B64[v as usize & 63] as char } else { '=' });
    }
    s
}
pub fn b64_decode(s: &str) -> Vec<u8> {
    let mut rev = [255u8; 256];
    for (i, &c) in B64.iter().enumerate() { rev[c as usize] = i as u8; }
    let bytes: Vec<u8> = s.bytes().filter(|&c| rev[c as usize] != 255).collect();
    let mut out = Vec::new();
    for ch in bytes.chunks(4) {
        if ch.len() < 2 { break; }
        let v: Vec<u32> = ch.iter().map(|&c| rev[c as usize] as u32).collect();
        out.push(((v[0] << 2) | (v[1] >> 4)) as u8);
        if ch.len() > 2 { out.push((((v[1] & 15) << 4) | (v[2] >> 2)) as u8); }
        if ch.len() > 3 { out.push((((v[2] & 3) << 6) | v[3]) as u8); }
    }
    out
}
// ---------- 极简 JSON ----------
pub fn json_num(s: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let i = s.find(&pat)?;
    let rest = &s[i + pat.len()..];
    let j = rest.find(':')?;
    let num: String = rest[j + 1..].chars().skip_while(|c| c.is_whitespace())
        .take_while(|c| c.is_ascii_digit() || *c == '-' || *c == '.').collect();
    num.parse().ok()
}
pub fn json_str(s: &str, key: &str) -> String {
    let pat = format!("\"{key}\"");
    let Some(i) = s.find(&pat) else { return String::new() };
    let rest = &s[i + pat.len()..];
    let Some(j) = rest.find('"') else { return String::new() };
    let rest = &rest[j + 1..];
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('u') => {
                    let hex: String = chars.by_ref().take(4).collect();
                    if let Some(ch) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                        out.push(ch);
                    }
                }
                Some(other) => out.push(other),
                None => break,
            },
            _ => out.push(c),
        }
    }
    out
}
pub fn json_str_array(s: &str, key: &str) -> Vec<String> {
    let pat = format!("\"{key}\"");
    let Some(i) = s.find(&pat) else { return Vec::new() };
    let rest = &s[i + pat.len()..];
    let Some(start) = rest.find('[') else { return Vec::new() };
    let rest = &rest[start..];
    let mut out = Vec::new();
    let mut chars = rest.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            ']' => break,
            '"' => {
                let mut cur = String::new();
                for c2 in chars.by_ref() {
                    if c2 == '"' { break; }
                    cur.push(c2);
                }
                out.push(cur);
            }
            _ => {}
        }
    }
    out
}
pub fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}
pub fn parse_params(body: &str) -> Params {
    let mut p = Params::default();
    if let Some(v) = json_num(body, "size_pct") { p.size_pct = v as f32; }
    if let Some(v) = json_num(body, "dx") { p.dx = v as f32; }
    if let Some(v) = json_num(body, "dy") { p.dy = v as f32; }
    p.tracking = json_num(body, "tracking").map(|v| v as f32);
    p.weight = json_num(body, "weight").map(|v| v as f32);
    p.blur = json_num(body, "blur").map(|v| v as f32);
    p.rotate = json_num(body, "rotate").map(|v| v as f32);
    p.glow = json_num(body, "glow").map(|v| v as f32);
    if let Some(v) = json_num(body, "opacity") { p.opacity = (v as f32).clamp(0.0, 1.0); }
    let style = json_str(body, "style");
    if !style.is_empty() { p.style = style; }
    p.orig_text = json_str(body, "orig_text");
    let accel = json_str(body, "accel");
    if ["auto","gpu","cpu"].contains(&accel.as_str()) { p.accel = accel; }
    let quality = json_str(body, "quality");
    if ["auto","fluid","balanced","extreme"].contains(&quality.as_str()) { p.quality = quality; }
    let align = json_str(body, "align");
    if !align.is_empty() { p.align = align; }
    let color = json_str(body, "color");
    if color.len() == 7 && color.starts_with('#') {
        let h = |a: usize| u8::from_str_radix(&color[a..a + 2], 16).unwrap_or(0);
        p.color = Some([h(1), h(3), h(5)]);
    }
    p
}
pub fn png_b64(img: &Img) -> String {
    let mut buf = std::io::Cursor::new(Vec::new());
    let _ = DynamicImage::ImageRgba8(img.clone()).write_to(&mut buf, image::ImageFormat::Png);
    b64_encode(&buf.into_inner())
}
pub fn err_json(e: &str) -> (String, String) {
    ("application/json".into(), format!("{{\"error\":\"{}\"}}", json_escape(e)))
}

pub const UI: &str = include_str!("ui.html");

/// 手写样本来源: 图片或 PDF(多页逐页渲染合并学习),构建32
pub fn sample_from_body(body: &str) -> Option<hand::HandSample> {
    // 令牌复用: 学过一次后书写只传令牌,不重传大图、不重跑 OCR
    if let Ok(tok) = json_str(body, "sample_token").parse::<u64>() {
        if tok > 0 {
            if let Some(s) = hand::sample_by_token(tok) { return Some(s); }
        }
    }
    let known = json_str(body, "sample_text");
    let tier = json_str(body, "sample_tier");
    let pdf_b64 = json_str(body, "sample_pdf");
    if !pdf_b64.is_empty() {
        let data = b64_decode(&pdf_b64);
        let pages = pdf_pages(&data).unwrap_or(0).min(4);
        let mut list = Vec::new();
        for i in 0..pages {
            if let Ok(img) = pdf_render_page(&data, i, 150.0) {
                list.push(hand::analyze_sample_tier(&img,
                    if pages == 1 { &known } else { "" }, &tier));
            }
        }
        return hand::merge_samples(list);
    }
    let b64 = json_str(body, "sample");
    let b64 = if b64.is_empty() { json_str(body, "image") } else { b64 };
    if b64.is_empty() { return None; }
    image::load_from_memory(&b64_decode(&b64)).ok().map(|i| {
        let img = i.to_rgba8();
        // 构建32样本确认: 只学用户框选确认是自己写的那块
        let (cx, cy, cw, ch) = (json_num(body, "crop_x").unwrap_or(0.0) as i32,
            json_num(body, "crop_y").unwrap_or(0.0) as i32,
            json_num(body, "crop_w").unwrap_or(0.0) as i32,
            json_num(body, "crop_h").unwrap_or(0.0) as i32);
        if cw > 20 && ch > 20 {
            let x0 = cx.clamp(0, img.width() as i32 - 1) as u32;
            let y0 = cy.clamp(0, img.height() as i32 - 1) as u32;
            let w = (cw as u32).min(img.width() - x0);
            let h = (ch as u32).min(img.height() - y0);
            let crop = image::imageops::crop_imm(&img, x0, y0, w, h).to_image();
            // 学到的字高/行距换算回原图坐标,续写同图才对得上大小
            let ds = downscale_for_sample(&crop);
            let k = crop.width() as f32 / ds.width().max(1) as f32;
            let mut sm = hand::analyze_sample_tier(&ds, &known, &tier);
            sm.char_h_px *= k; sm.line_pitch_px *= k; sm.other_h_px *= k; sm.src_w = img.width() as f32;
            sm
        } else {
            let ds = downscale_for_sample(&img);
            let k = img.width() as f32 / ds.width().max(1) as f32;
            let mut sm = hand::analyze_sample_tier(&ds, &known, &tier);
            sm.char_h_px *= k; sm.line_pitch_px *= k; sm.other_h_px *= k; sm.src_w = img.width() as f32;
            sm
        }
    })
}

/// 样本分析限幅: 长边压到 1800,照片/PDF 整页不再拖慢学习;
/// 字形写入时本就按目标字号缩放,精度损失可忽略。
fn downscale_for_sample(img: &Img) -> Img {
    let (w, h) = (img.width(), img.height());
    let m = w.max(h);
    if m <= 1800 { return img.clone(); }
    let s = 1800.0 / m as f32;
    image::imageops::resize(img, (w as f32 * s) as u32, (h as f32 * s) as u32,
        image::imageops::FilterType::Triangle)
}

pub fn handle(req: &str, body: &str) -> (String, String) {
    if req.starts_with("GET / ") || req.starts_with("GET /index") {
        return ("text/html; charset=utf-8".into(), UI.into());
    }
    if req.starts_with("POST /api/accel") {
        // 本机加速能力: 真建 MI-GAN session 探测后端(DirectML>CUDA>CPU模型),
        // EP 不可用显式失败降级,不假报 GPU 加速。
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let (backend, model, note) = gpu::probe();
        return ("application/json".into(), format!(
            "{{\"backend\":\"{backend}\",\"cores\":{cores},\"gpu_model\":{model},\"note\":\"{}\"}}",
            json_escape(&note)));
    }
    if req.starts_with("POST /api/pdf-info") {
        let data = b64_decode(&json_str(body, "pdf"));
        return match pdf_pages(&data) {
            Ok(n) => ("application/json".into(), format!("{{\"pages\":{n},\"signed\":{}}}", pdf_signed(&data))),
            Err(e) => err_json(&e),
        };
    }
    if req.starts_with("POST /api/pdf-page") {
        let data = b64_decode(&json_str(body, "pdf"));
        let page = json_num(body, "page").unwrap_or(0.0) as usize;
        let dpi = json_num(body, "dpi").unwrap_or(200.0) as f32;
        return match pdf_render_page(&data, page, dpi) {
            Ok(img) => ("application/json".into(), format!(
                "{{\"image\":\"{}\",\"width\":{},\"height\":{}}}",
                png_b64(&img), img.width(), img.height())),
            Err(e) => err_json(&e),
        };
    }
    if req.starts_with("POST /api/export-pdf") {
        let dpi = json_num(body, "dpi").unwrap_or(200.0) as f32;
        let mut pages = Vec::new();
        for s in json_str_array(body, "images") {
            match image::load_from_memory(&b64_decode(&s)) {
                Ok(i) => pages.push(i.to_rgba8()),
                Err(e) => return err_json(&format!("页面解码失败: {e}")),
            }
        }
        let qp = quality_profile(&json_str(body, "quality"));
        return match images_to_pdf_q(&pages, dpi, qp.parallel) {
            Ok(pdf) => ("application/json".into(),
                format!("{{\"pdf\":\"{}\"}}", b64_encode(&pdf))),
            Err(e) => err_json(&e),
        };
    }

    if req.starts_with("POST /api/paper") {
        let kind = json_str(body, "kind");
        let img = hand::paper_template(&kind, 1240, 1754);
        return ("application/json".into(), format!(
            "{{\"image\":\"{}\",\"width\":{},\"height\":{}}}",
            png_b64(&img), img.width(), img.height()));
    }
    if req.starts_with("POST /api/hand-sample") {
        // 学习存入用户选的配置文件
        let save_to = json_str(body, "save_profile");
        if !save_to.is_empty() { hand::glyph_profile_set_active(&save_to); }
        let Some(s) = sample_from_body(body) else {
            return err_json("样本解码失败,换图片或 PDF 再试");
        };
        return ("application/json".into(), format!(
            "{{\"ink\":\"#{:02X}{:02X}{:02X}\",\"stroke_ratio\":{:.3},\"slant\":{:.1},\"size_cv\":{:.2},\"spacing\":{:.2},\"aspect\":{:.2},\"wobble\":{:.2},\"glyphs\":{},\"style\":\"{}\",\"token\":\"{}\",\"elapsed_ms\":{},\"bands\":{},\"ocr_bands\":{},\"char_h\":{:.0},\"line_pitch\":{:.0},\"pitch_ratio\":{:.2},\"est_chars\":{},\"body_lines\":{},\"other_h\":{:.0},\"other_lines\":{},\"deskew\":{:.0},\"lib_count\":{},\"recognized\":\"{}\"}}",
            s.ink[0], s.ink[1], s.ink[2], s.stroke_ratio, s.slant_deg,
            s.size_cv, s.spacing, s.aspect, s.wobble,
            s.glyphs.len(), s.style, s.token, s.elapsed_ms, s.bands,
            s.ocr_bands, s.char_h_px, s.line_pitch_px, s.line_pitch_ratio,
            s.est_chars, s.body_lines, s.other_h_px, s.other_lines,
            s.deskew_deg, hand::glyph_lib_count(), json_escape(&s.recognized)));
    }
    if req.starts_with("POST /api/glyph-lib") {
        // 个人字形库多配置文件: 本地存储不外发
        let action = json_str(body, "action");
        let profile = json_str(body, "profile");
        let mut extra = String::new();
        match action.as_str() {
            "clear" => hand::glyph_lib_clear(),
            "create" | "switch" => { hand::glyph_profile_set_active(&profile); }
            "delete" => hand::glyph_profile_delete(&profile),
            "rename" => { hand::glyph_profile_rename(&profile,
                              &json_str(body, "new_name")); }
            "export" => extra = format!(",\"data\":\"{}\"",
                hand::glyph_profile_export(&profile)),
            "import" => { hand::glyph_profile_import(&profile,
                              &json_str(body, "data")); }
            _ => {}
        }
        let list: Vec<String> = hand::glyph_profiles_list().iter()
            .map(|(n, c)| format!("{{\"name\":\"{}\",\"count\":{}}}",
                                  json_escape(n), c)).collect();
        return ("application/json".into(), format!(
            "{{\"count\":{},\"active\":\"{}\",\"profiles\":[{}]{}}}",
            hand::glyph_lib_count(),
            json_escape(&hand::glyph_profile_active()),
            list.join(","), extra));
    }
    if req.starts_with("POST /api/handwrite") {
        let data = b64_decode(&json_str(body, "image"));
        let Ok(dyn_img) = image::load_from_memory(&data) else {
            return err_json("图片解码失败");
        };
        let mut img = dyn_img.to_rgba8();
        let b = BBox { x: json_num(body, "x").unwrap_or(0.0) as i32,
            y: json_num(body, "y").unwrap_or(0.0) as i32,
            w: json_num(body, "w").unwrap_or(0.0) as i32,
            h: json_num(body, "h").unwrap_or(0.0) as i32 };
        // 没学样本时用个人字形库拼字(越喂越像),库空则纯字体
        let use_p = json_str(body, "use_profile");
        let sample = sample_from_body(body).or_else(|| {
            if use_p.is_empty() { hand::glyph_lib_sample() }
            else { hand::glyph_lib_sample_profile(&use_p) }
        });
        let text = json_str(body, "text");
        let style = json_str(body, "style");
        // 基线漂移默认 0(不传/传 0 都零漂移),只有高级设置手动开才传正数
        let drift = json_num(body, "drift").unwrap_or(0.0) as f32;
        let ink_hex = json_str(body, "ink_color");
        let ink_override = if ink_hex.len() == 7 && ink_hex.starts_with('#') {
            let v = u32::from_str_radix(&ink_hex[1..], 16).unwrap_or(0);
            Some([(v >> 16) as u8, (v >> 8) as u8, v as u8])
        } else { None };
        return match hand::write_handwriting(&mut img, b, &text, &style, sample.as_ref(), &json_str(body, "pen"), drift, ink_override, json_num(body, "snap").map_or(true, |v| v > 0.5), json_num(body, "lineGen").map_or(false, |v| v > 0.5)) {
            Ok((reused, total, size, pitch)) => ("application/json".into(), format!(
                "{{\"image\":\"{}\",\"reused\":{},\"total\":{},\"size_px\":{:.0},\"pitch_px\":{:.0}}}",
                png_b64(&img), reused, total, size, pitch)),
            Err(e) => err_json(&e),
        };
    }
    if req.starts_with("POST /api/analyze") {
        let data = b64_decode(&json_str(body, "image"));
        let Ok(dyn_img) = image::load_from_memory(&data) else {
            return err_json("图片解码失败");
        };
        let img = dyn_img.to_rgba8();
        let b = BBox { x: json_num(body, "x").unwrap_or(0.0) as i32,
            y: json_num(body, "y").unwrap_or(0.0) as i32,
            w: json_num(body, "w").unwrap_or(0.0) as i32,
            h: json_num(body, "h").unwrap_or(0.0) as i32 };
        let (st, mask) = analyze(&img, b);
        let orig = json_str(body, "orig_text");
        let (style, bold, score) = auto_style(&img, b, &st, &mask, &orig);
        return ("application/json".into(), format!(
            "{{\"fg\":\"#{:02x}{:02x}{:02x}\",\"bg\":\"#{:02x}{:02x}{:02x}\",\
             \"ink\":{{\"x\":{},\"y\":{},\"w\":{},\"h\":{}}},\"bold\":{},\"stroke\":{:.2},\
             \"angle\":{:.2},\"glow\":{:.2},\"softness\":{:.2},\"components\":{},\
             \"auto_style\":\"{style}\",\"auto_bold\":{bold},\"match_score\":{score:.3}}}",
            st.fg[0], st.fg[1], st.fg[2], st.bg[0], st.bg[1], st.bg[2],
            st.ink.x, st.ink.y, st.ink.w, st.ink.h, st.bold, st.stroke,
            st.angle, st.glow, st.softness, st.components));
    }
    if req.starts_with("POST /api/replace") {
        let data = b64_decode(&json_str(body, "image"));
        let Ok(dyn_img) = image::load_from_memory(&data) else {
            return err_json("图片解码失败");
        };
        let mut img = dyn_img.to_rgba8();
        let b = BBox { x: json_num(body, "x").unwrap_or(0.0) as i32,
            y: json_num(body, "y").unwrap_or(0.0) as i32,
            w: json_num(body, "w").unwrap_or(0.0) as i32,
            h: json_num(body, "h").unwrap_or(0.0) as i32 };
        let text = json_str(body, "text");
        let p = parse_params(body);
        return match replace_text(&mut img, b, &text, &p, None) {
            Ok(r) => ("application/json".into(), format!(
                "{{\"image\":\"{}\",\"fg\":\"#{:02x}{:02x}{:02x}\",\"bg\":\"#{:02x}{:02x}{:02x}\",\
                 \"ink_h\":{},\"new_ink_h\":{},\"stroke\":{:.2},\"new_stroke\":{:.2},\
                 \"used_style\":\"{}\",\"used_bold\":{},\"match_score\":{:.3},\"angle\":{:.2},\"note\":\"{}\"}}",
                png_b64(&img), r.style.fg[0], r.style.fg[1], r.style.fg[2],
                r.style.bg[0], r.style.bg[1], r.style.bg[2], r.style.ink.h, r.new_ink_h,
                r.style.stroke, r.new_stroke, r.used_style, r.used_bold, r.match_score, r.angle,
                json_escape(&r.note))),
            Err(e) => err_json(&e),
        };
    }
    if req.starts_with("POST /api/ocr-line") {
        let data = b64_decode(&json_str(body, "image"));
        let Ok(dyn_img) = image::load_from_memory(&data) else {
            return err_json("图片解码失败");
        };
        let img = dyn_img.to_rgba8();
        let b = BBox { x: json_num(body, "x").unwrap_or(0.0) as i32,
            y: json_num(body, "y").unwrap_or(0.0) as i32,
            w: json_num(body, "w").unwrap_or(0.0) as i32,
            h: json_num(body, "h").unwrap_or(0.0) as i32 };
        let accel = json_str(body, "accel");
        let accel = if ["auto","gpu","cpu"].contains(&accel.as_str()) { accel } else { "auto".into() };
        return match ocr::ocr_line(&img, b, &accel) {
            Ok(r) => {
                let chars: Vec<String> = r.chars.iter().map(|c| format!(
                    "{{\"x\":{},\"y\":{},\"w\":{},\"h\":{},\"text\":\"{}\",\"conf\":{:.3}}}",
                    c.cell.x, c.cell.y, c.cell.w, c.cell.h, json_escape(&c.text), c.conf)).collect();
                ("application/json".into(), format!(
                    "{{\"text\":\"{}\",\"conf\":{:.3},\"backend\":\"{}\",\"note\":\"{}\",\"chars\":[{}]}}",
                    json_escape(&r.text), r.conf, r.backend, json_escape(&r.note), chars.join(",")))
            }
            Err(e) => err_json(&e),
        };
    }
    // PDF多页扫描查验(Noah令):逐页分行OCR,逐字置信度,
    // 把握不准(conf<阈值)前端标红,点击定位原图高亮修正回填
    if req.starts_with("POST /api/pdf-scan") {
        let pdf = b64_decode(&json_str(body, "pdf"));
        let find = json_str(body, "find");
        let pages = match pdf_pages(&pdf) { Ok(n) => n, Err(e) => return err_json(&e) };
        let mut out_pages = Vec::new();
        let mut total_match = 0usize;
        for pi in 0..pages {
            let img = match pdf_render_page(&pdf, pi, 200.0) {
                Ok(i) => i, Err(e) => return err_json(&e) };
            let lines = scan_page_lines(&img);
            let mut lj = Vec::new();
            for (lb, r) in &lines {
                let misalign = r.chars.len() != r.text.chars().count();
                let chars: Vec<String> = r.chars.iter().map(|c| {
                    // OCR80集成门控(构建41):PP-OCR与三模型双过才
                    // 放行降误红;集成不一致强制标红防漏检。
                    let mut conf = if misalign { c.conf.min(0.5) } else { c.conf };
                    if !misalign && c.cell.w > 4 && c.cell.h > 4 {
                        let mut cell = vec![1f32; 48 * 48];
                        for yy in 0..48 { for xx in 0..48 {
                            let px = c.cell.x + (xx as i32 * c.cell.w / 48);
                            let py = c.cell.y + (yy as i32 * c.cell.h / 48);
                            if px >= 0 && py >= 0
                                && (px as u32) < img.width()
                                && (py as u32) < img.height() {
                                let p = img.get_pixel(px as u32, py as u32);
                                cell[yy * 48 + xx] = (p[0] as f32
                                    + p[1] as f32 + p[2] as f32) / 765.0;
                            }
                        }}
                        // 构建42双引擎互证:OCR80独立解码与PP-OCR
                        // 同字才放行降误红,不一致必红防漏检
                        if let Ok(d) = engine::ocr_decode(&cell) {
                            let pp_ch = c.text.chars().next().unwrap_or('?');
                            if engine::ocr_accept(pp_ch, conf, &d) {
                                conf = conf.max(0.93);
                            } else {
                                conf = conf.min(0.5);
                            }
                        }
                    }
                    format!(
                    "{{\"x\":{},\"y\":{},\"w\":{},\"h\":{},\"text\":\"{}\",\"conf\":{:.3}}}",
                    c.cell.x, c.cell.y, c.cell.w, c.cell.h,
                    json_escape(&c.text), conf) }).collect();
                let matches = if find.is_empty() { 0 }
                    else { r.text.matches(&find).count() };
                total_match += matches;
                lj.push(format!(
                    "{{\"x\":{},\"y\":{},\"w\":{},\"h\":{},\"text\":\"{}\",\"conf\":{:.3},\"matches\":{},\"chars\":[{}]}}",
                    lb.x, lb.y, lb.w, lb.h, json_escape(&r.text), r.conf,
                    matches, chars.join(",")));
            }
            out_pages.push(format!("{{\"page\":{},\"w\":{},\"h\":{},\"lines\":[{}]}}",
                pi, img.width(), img.height(), lj.join(",")));
        }
        return ("application/json".into(), format!(
            "{{\"pages\":[{}],\"total_matches\":{}}}", out_pages.join(","), total_match));
    }
    // PDF多页全局查找替换:逐页扫描定位,命中处融合替换,其余像素不动
    if req.starts_with("POST /api/pdf-replace-all") {
        let pdf = b64_decode(&json_str(body, "pdf"));
        let find = json_str(body, "find");
        let repl = json_str(body, "replace");
        if find.is_empty() { return err_json("先填要查找的文字"); }
        let pages = match pdf_pages(&pdf) { Ok(n) => n, Err(e) => return err_json(&e) };
        let mut out_pages = Vec::new();
        let mut total = 0usize;
        for pi in 0..pages {
            let mut img = match pdf_render_page(&pdf, pi, 200.0) {
                Ok(i) => i, Err(e) => return err_json(&e) };
            let lines = scan_page_lines(&img);
            let mut hits = 0usize;
            for (lb, r) in &lines {
                // 在行内找命中子串,按逐字格定位替换框
                let chars: Vec<char> = r.text.chars().collect();
                let fchars: Vec<char> = find.chars().collect();
                if fchars.is_empty() || chars.len() < fchars.len() { continue; }
                for s in 0..=chars.len() - fchars.len() {
                    if chars[s..s + fchars.len()] != fchars[..] { continue; }
                    let (bx, bw) = if r.chars.len() == chars.len() {
                        let c0 = &r.chars[s].cell;
                        let c1 = &r.chars[s + fchars.len() - 1].cell;
                        (c0.x, c1.x + c1.w - c0.x)
                    } else {
                        (lb.x + lb.w * s as i32 / chars.len() as i32,
                         lb.w * fchars.len() as i32 / chars.len() as i32)
                    };
                    let b = BBox { x: bx, y: lb.y, w: bw, h: lb.h };
                    let mut p = Params::default();
                    p.orig_text = find.clone();
                    if replace_text(&mut img, b, &repl, &p, None).is_ok() {
                        hits += 1;
                    }
                }
            }
            total += hits;
            out_pages.push(format!("{{\"page\":{},\"hits\":{},\"image\":\"{}\"}}",
                pi, hits, png_b64(&img)));
        }
        return ("application/json".into(), format!(
            "{{\"pages\":[{}],\"total_hits\":{}}}", out_pages.join(","), total));
    }
    if req.starts_with("POST /api/ocr") {
        let data = b64_decode(&json_str(body, "image"));
        let Ok(dyn_img) = image::load_from_memory(&data) else {
            return err_json("图片解码失败");
        };
        return match ocr(&dyn_img.to_rgba8()) {
            Ok(words) => {
                let items: Vec<String> = words.iter().map(|(b, t, c)| format!(
                    "{{\"x\":{},\"y\":{},\"w\":{},\"h\":{},\"text\":\"{}\",\"conf\":{:.0}}}",
                    b.x, b.y, b.w, b.h, json_escape(t), c)).collect();
                ("application/json".into(), format!("{{\"words\":[{}]}}", items.join(",")))
            }
            Err(e) => err_json(&e),
        };
    }
    ("text/plain".into(), "404".into())
}

/// 整页分行扫描:墨迹行投影切行带,逐行OCR(神经引擎多变体投票),
/// 返回行框+逐字置信度,供标红查验与查找替换定位。
pub fn scan_page_lines(img: &Img) -> Vec<(BBox, ocr::OcrLine)> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut row_ink = vec![0usize; h];
    for y in 0..h { for x in 0..w {
        let p = img.get_pixel(x as u32, y as u32);
        if (p[0] as u32 + p[1] as u32 + p[2] as u32) < 420 { row_ink[y] += 1; }
    }}
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut y = 0;
    while y < h {
        if row_ink[y] > 2 {
            let y0 = y;
            let mut gap = 0;
            while y < h && gap <= 6 {
                if row_ink[y] > 2 { gap = 0; } else { gap += 1; }
                y += 1;
            }
            let y1 = y - gap;
            if y1 > y0 + 8 { bands.push((y0, y1)); }
        } else { y += 1; }
    }
    let mut out = Vec::new();
    for (y0, y1) in bands {
        // 行带横向墨迹范围
        let (mut x0, mut x1) = (w, 0usize);
        for yy in y0..y1 { for x in 0..w {
            let p = img.get_pixel(x as u32, yy as u32);
            if (p[0] as u32 + p[1] as u32 + p[2] as u32) < 420 {
                x0 = x0.min(x); x1 = x1.max(x);
            }
        }}
        if x1 <= x0 { continue; }
        let pad = 6usize;
        let b = BBox { x: x0.saturating_sub(pad) as i32,
            y: y0.saturating_sub(pad) as i32,
            w: (x1 - x0 + pad * 2) as i32, h: (y1 - y0 + pad * 2) as i32 };
        if let Ok(r) = ocr::ocr_line(img, b, "auto") {
            if !r.text.trim().is_empty() { out.push((b, r)); }
        }
    }
    out
}

pub fn serve(port: u16) {
    let listener = TcpListener::bind(("127.0.0.1", port)).expect("端口绑定失败");
    println!("摹字 MoType 已启动: http://127.0.0.1:{port}  (浏览器打开,Ctrl+C 退出)");
    for stream in listener.incoming() {
        let Ok(mut s) = stream else { continue };
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 65536];
            let mut header_end = None;
            let mut content_len = 0usize;
            loop {
                match s.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        buf.extend_from_slice(&chunk[..n]);
                        if header_end.is_none() {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                header_end = Some(pos + 4);
                                let head = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                                for line in head.lines() {
                                    if let Some(v) = line.strip_prefix("content-length:") {
                                        content_len = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                        if let Some(he) = header_end {
                            if buf.len() >= he + content_len { break; }
                        }
                    }
                    Err(_) => break,
                }
            }
            let text = String::from_utf8_lossy(&buf).to_string();
            let (head, body) = match text.split_once("\r\n\r\n") {
                Some((h, b)) => (h.to_string(), b.to_string()),
                None => (text.clone(), String::new()),
            };
            let (ctype, resp) = handle(&head, &body);
            let out = format!("HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp.len(), resp);
            let _ = s.write_all(out.as_bytes());
        });
    }
}


pub fn save_img(img: &Img, path: &str) -> Result<(), String> { save_img_mode(img, path, "original") }
/// 导出模式 original=原图质量(JPG98/PNG无损) high=95 compressed=80。
/// 始终重新编码像素,不复制源文件元数据: EXIF/GPS定位/设备信息默认去除防隐私泄露。
pub fn save_img_mode(img: &Img, path: &str, mode: &str) -> Result<(), String> {
    let lower = path.to_lowercase();
    if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        let q = match mode { "compressed" => 80, "high" => 95, _ => 98 };
        let rgb = DynamicImage::ImageRgba8(img.clone()).to_rgb8();
        let mut f = std::fs::File::create(path).map_err(|e| e.to_string())?;
        let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut f, q);
        rgb.write_with_encoder(enc).map_err(|e| e.to_string())
    } else {
        img.save(path).map_err(|e| e.to_string())
    }
}
