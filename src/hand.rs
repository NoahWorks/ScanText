//! 模仿手写字(手写页): 内置手写字体+纸张模板+用户样本模仿。
//! 样本模仿两层: ①样本里出现过的字直接复用原字形(拼字,最像本人)
//! ②没出现过的字用手写字体渲染,按样本测得的墨色/笔画粗细/倾斜/
//! 字号波动/基线抖动逐字扰动,贴近本人书写习惯。
use crate::core::{BBox, Img};
use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use image::Rgba;
use std::collections::HashMap;

#[derive(Clone)]
pub struct HandSample {
    pub ink: [u8; 3],
    pub stroke_ratio: f32, // 笔画宽 / 字高
    pub slant_deg: f32,
    pub size_cv: f32,      // 字大小波动(普通人随手写明显不齐)
    pub spacing: f32,      // 字距系数(<1紧凑粘连感)
    pub aspect: f32,       // 字宽/字高(样本瘦高约0.55-0.7)
    pub wobble: f32,       // 基线上下漂移/字高
    pub glyphs: HashMap<char, (Vec<f32>, usize, usize, f32, f32)>, // alpha,w,h,墨高/行高,字底距基线/行高
    pub recognized: String,
    pub style: String,      // 与样本最像的内置字体(没学过字的新字用它)
    pub token: u64,         // 样本缓存令牌: 书写时凭令牌复用,不重传重学
    pub elapsed_ms: u64,
    pub bands: usize,
    pub ocr_bands: usize,
    // 构建36多行大小学习: 框选3-5行一起学,量出典型字高/行距,
    // 续写按学到的大小落字,不再只按框大小定字号。
    pub char_h_px: f32,      // 典型字墨高(px,样本图坐标系)
    pub line_pitch_px: f32,  // 行距(px,单行样本为0)
    pub line_pitch_ratio: f32, // 行距/字高
    pub est_chars: usize,    // 约学到多少字(切格数)
    pub body_lines: usize,   // 按哪一档学的行数
    pub other_h_px: f32,     // 另一档字高(标题/脚注,0=只有一档)
    pub other_lines: usize,
    pub deskew_deg: f32,     // 斜拍旋正角度
    pub src_w: f32,          // 样本原图宽(续写到不同宽画布时按比例换算字号)
}

fn lum(p: &Rgba<u8>) -> f32 {
    0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
}

/// 纸张模板: blank空白 / lined横线 / grid方格 / letter米黄信纸
pub fn paper_template(kind: &str, w: u32, h: u32) -> Img {
    let (w, h) = (w.clamp(200, 4000), h.clamp(200, 4000));
    let bg = match kind {
        "letter" => [250, 246, 236, 255],
        _ => [253, 252, 249, 255],
    };
    let mut img = Img::from_pixel(w, h, Rgba(bg));
    // 纸纹颗粒: 确定性伪随机微噪,避免死白
    for y in 0..h { for x in 0..w {
        let n = ((x.wrapping_mul(2654435761) ^ y.wrapping_mul(40503)) >> 24) as i32 % 7 - 3;
        let p = img.get_pixel_mut(x, y);
        for c in 0..3 { p[c] = (p[c] as i32 + n).clamp(0, 255) as u8; }
    }}
    let line = Rgba([178, 196, 214, 255]);
    let margin = Rgba([222, 150, 140, 255]);
    match kind {
        "lined" | "letter" => {
            let gap = 64u32;
            let mut y = 96;
            while y < h - 40 {
                for x in 48..w - 48 { img.put_pixel(x, y, line); }
                y += gap;
            }
            if kind == "letter" {
                for y in 40..h - 40 { img.put_pixel(72, y, margin); }
            }
        }
        "grid" => {
            let gap = 56u32;
            let mut x = 48;
            while x < w - 40 { for y in 48..h - 48 { img.put_pixel(x, y, line); } x += gap; }
            let mut y = 48;
            while y < h - 40 { for x in 48..w - 48 { img.put_pixel(x, y, line); } y += gap; }
        }
        _ => {}
    }
    img
}


// ---------- 个人字形库(谁用谁喂样本,本地存储不外发,增量学习) ----------
// 学到的原字形存本机数据目录,下次打开软件直接复用;越喂越全。
// 只存字形 alpha,不存样本原图;用户可在界面一键清空。
fn glyph_data_dir() -> std::path::PathBuf {
    if let Ok(d) = std::env::var("MOTYPE_DATA_DIR") {
        if !d.is_empty() { return std::path::PathBuf::from(d); }
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE")).unwrap_or_else(|_| ".".into());
    std::path::PathBuf::from(home).join(".motype")
}
/// 多配置文件: 用户可建多个字形库(如自己/家人/客户),学习存入选的
/// 配置,续写调用选的配置。配置名只留文字数字下划线防路径穿越。
pub fn profile_sanitize(name: &str) -> String {
    let n: String = name.chars()
        .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
        .take(24).collect();
    if n.is_empty() { "默认".into() } else { n }
}
fn glyph_lib_path_profile(profile: &str) -> std::path::PathBuf {
    glyph_data_dir().join("profiles")
        .join(format!("{}.tsv", profile_sanitize(profile)))
}
fn glyph_lib_path() -> std::path::PathBuf {
    glyph_lib_path_profile(&glyph_profile_active())
}
pub fn glyph_profile_active() -> String {
    std::fs::read_to_string(glyph_data_dir().join("active-profile.txt"))
        .map(|t| profile_sanitize(t.trim())).unwrap_or_else(|_| "默认".into())
}
pub fn glyph_profile_set_active(name: &str) -> String {
    let n = profile_sanitize(name);
    let dir = glyph_data_dir();
    let _ = std::fs::create_dir_all(dir.join("profiles"));
    let _ = std::fs::write(dir.join("active-profile.txt"), &n);
    let f = glyph_lib_path_profile(&n);
    if !f.exists() { let _ = std::fs::write(&f, ""); }
    n
}
pub fn glyph_profiles_list() -> Vec<(String, usize)> {
    let dir = glyph_data_dir().join("profiles");
    let _ = std::fs::create_dir_all(&dir);
    let mut out: Vec<(String, usize)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if let Some(stem) = name.strip_suffix(".tsv") {
                out.push((stem.to_string(), glyph_lib_load_profile(stem).len()));
            }
        }
    }
    if !out.iter().any(|(n, _)| n == "默认") { out.push(("默认".into(), 0)); }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}
pub fn glyph_profile_delete(name: &str) {
    let n = profile_sanitize(name);
    if n == "默认" { return; }
    let _ = std::fs::remove_file(glyph_lib_path_profile(&n));
    if glyph_profile_active() == n { glyph_profile_set_active("默认"); }
}
pub fn glyph_profile_rename(old: &str, new: &str) -> String {
    let (o, n) = (profile_sanitize(old), profile_sanitize(new));
    if o != n {
        let _ = std::fs::rename(glyph_lib_path_profile(&o),
                                glyph_lib_path_profile(&n));
        if glyph_profile_active() == o { glyph_profile_set_active(&n); }
    }
    n
}
pub fn glyph_lib_load() -> HashMap<char, (Vec<f32>, usize, usize, f32, f32)> {
    glyph_lib_load_profile(&glyph_profile_active())
}
pub fn glyph_lib_load_profile(profile: &str)
    -> HashMap<char, (Vec<f32>, usize, usize, f32, f32)> {
    let mut out = HashMap::new();
    let Ok(text) = std::fs::read_to_string(glyph_lib_path_profile(profile))
        else { return out };
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 6 { continue; }
        let Some(ch) = f[0].chars().next() else { continue };
        let (Ok(w), Ok(h)) = (f[1].parse::<usize>(), f[2].parse::<usize>()) else { continue };
        let bytes = crate::core::b64_decode(f[5]);
        if w == 0 || h == 0 || bytes.len() != w * h { continue; }
        out.insert(ch, (bytes.iter().map(|&b| b as f32 / 255.0).collect(), w, h,
                        f[3].parse().unwrap_or(0.8), f[4].parse().unwrap_or(0.1)));
    }
    out
}
/// 增量学习: 新字形并入库(已有字保留旧的,防一次差样本污染),返回库内字数
pub fn glyph_lib_merge(glyphs: &HashMap<char, (Vec<f32>, usize, usize, f32, f32)>) -> usize {
    glyph_lib_merge_profile(glyphs, &glyph_profile_active())
}
pub fn glyph_lib_merge_profile(
    glyphs: &HashMap<char, (Vec<f32>, usize, usize, f32, f32)>, profile: &str)
    -> usize {
    let mut lib = glyph_lib_load_profile(profile);
    for (ch, g) in glyphs {
        // 防污染: 尺寸异常/全空字形不入库
        if g.1 < 4 || g.2 < 4 || g.1 > 400 || g.2 > 400 { continue; }
        if g.0.iter().filter(|&&v| v > 0.5).count() < 12 { continue; }
        lib.entry(*ch).or_insert_with(|| g.clone());
    }
    // 体积控制 LRU: 单库上限 3000 字,超了淘汰最旧(文件序靠前)
    const LIB_CAP: usize = 3000;
    if lib.len() > LIB_CAP {
        let mut keys: Vec<char> = lib.keys().cloned().collect();
        keys.sort_unstable();
        for ch in keys.into_iter().take(lib.len() - LIB_CAP) {
            lib.remove(&ch);
        }
    }
    let path = glyph_lib_path_profile(profile);
    if let Some(dir) = path.parent() { let _ = std::fs::create_dir_all(dir); }
    let mut text = String::new();
    let mut keys: Vec<char> = lib.keys().cloned().collect();
    keys.sort_unstable();
    for ch in &keys {
        let (a, w, h, hf, bo) = &lib[ch];
        let bytes: Vec<u8> = a.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
        text.push_str(&format!("{}\t{}\t{}\t{:.3}\t{:.3}\t{}\n",
            ch, w, h, hf, bo, crate::core::b64_encode(&bytes)));
    }
    let _ = std::fs::write(&path, text);
    lib.len()
}
pub fn glyph_profile_export(profile: &str) -> String {
    std::fs::read_to_string(glyph_lib_path_profile(profile))
        .map(|t| crate::core::b64_encode(t.as_bytes())).unwrap_or_default()
}
pub fn glyph_profile_import(profile: &str, b64: &str) -> usize {
    let bytes = crate::core::b64_decode(b64);
    let Ok(text) = String::from_utf8(bytes) else { return 0 };
    // 只收合法行,防导入脏文件污染库
    let mut glyphs = HashMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 6 { continue; }
        let Some(ch) = f[0].chars().next() else { continue };
        let (Ok(w), Ok(h)) = (f[1].parse::<usize>(), f[2].parse::<usize>())
            else { continue };
        let raw = crate::core::b64_decode(f[5]);
        if w == 0 || h == 0 || raw.len() != w * h { continue; }
        glyphs.insert(ch, (raw.iter().map(|&b| b as f32 / 255.0).collect(),
                           w, h, f[3].parse().unwrap_or(0.8),
                           f[4].parse().unwrap_or(0.1)));
    }
    glyph_lib_merge_profile(&glyphs, profile)
}
pub fn glyph_lib_clear() { let _ = std::fs::remove_file(glyph_lib_path()); }
pub fn glyph_lib_count() -> usize { glyph_lib_load().len() }
/// 没学样本时用个人库拼字: 风格参数取中性值,字形复用优先
pub fn glyph_lib_sample() -> Option<HandSample> {
    glyph_lib_sample_profile(&glyph_profile_active())
}
pub fn glyph_lib_sample_profile(profile: &str) -> Option<HandSample> {
    let glyphs = glyph_lib_load_profile(profile);
    if glyphs.is_empty() { return None; }
    Some(HandSample {
        ink: [32, 32, 40], stroke_ratio: 0.09, slant_deg: 2.0, size_cv: 0.12,
        spacing: 1.0, aspect: 0.85, wobble: 0.08, glyphs,
        recognized: String::new(), style: "maoken".into(), token: 0,
        elapsed_ms: 0, bands: 0, ocr_bands: 0, char_h_px: 0.0,
        line_pitch_px: 0.0, line_pitch_ratio: 0.0, est_chars: 0,
        body_lines: 0, other_h_px: 0.0, other_lines: 0, deskew_deg: 0.0,
        src_w: 0.0,
    })
}

// ---------- 风格编码器: 样本风格向量(倾斜/笔画/字距/宽高/波动) ----------
pub fn style_vector(s: &HandSample) -> [f32; 5] {
    [s.slant_deg / 10.0, s.stroke_ratio * 8.0, s.spacing,
     s.aspect, s.size_cv * 4.0]
}
pub fn style_distance(a: &[f32; 5], b: &[f32; 5]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt()
}

// ---------- 笔画骨架(Zhang-Suen细化): 骨架长/墨面积比判笔画健康度 ----------
fn skeleton_len(alpha: &[f32], w: usize, h: usize) -> usize {
    if w < 3 || h < 3 { return 0; }
    let mut img: Vec<bool> = alpha.iter().map(|&a| a > 0.5).collect();
    loop {
        let mut changed = false;
        for step in 0..2 {
            let mut kill = Vec::new();
            for y in 1..h - 1 { for x in 1..w - 1 {
                if !img[y * w + x] { continue; }
                let p = [img[(y - 1) * w + x], img[(y - 1) * w + x + 1],
                         img[y * w + x + 1], img[(y + 1) * w + x + 1],
                         img[(y + 1) * w + x], img[(y + 1) * w + x - 1],
                         img[y * w + x - 1], img[(y - 1) * w + x - 1]];
                let n = p.iter().filter(|&&v| v).count();
                if !(2..=6).contains(&n) { continue; }
                let trans = (0..8).filter(|&i| !p[i] && p[(i + 1) % 8]).count();
                if trans != 1 { continue; }
                let (a, b, c, d) = if step == 0 {
                    (p[0] && p[2] && p[4], p[2] && p[4] && p[6], false, false)
                } else {
                    (p[0] && p[2] && p[6], p[0] && p[4] && p[6], false, false)
                };
                if !a && !b && !c && !d { kill.push(y * w + x); }
            }}
            if !kill.is_empty() { changed = true; }
            for i in kill { img[i] = false; }
        }
        if !changed { break; }
    }
    img.iter().filter(|&&v| v).count()
}

// ---------- 真人判别器(启发式): 墨量分布/笔画均匀/骨架健康综合分 ----------
// 分越高越像真人落笔: 主体实墨但边缘有过渡、笔画不断不堆、骨架连贯。
fn realness(alpha: &[f32], w: usize, h: usize) -> f32 {
    if alpha.is_empty() { return 0.0; }
    let ink: Vec<f32> = alpha.iter().cloned().filter(|&a| a > 0.1).collect();
    if ink.len() < 20 { return 0.0; }
    let core = ink.iter().filter(|&&a| a > 0.8).count() as f32 / ink.len() as f32;
    let edge = ink.iter().filter(|&&a| a <= 0.5).count() as f32 / ink.len() as f32;
    // 主体实墨(core高)+边缘过渡(edge适中)最像真人;全灰或全黑都扣分
    let ink_score = (core * 1.4).min(1.0) * 0.7
        + (1.0 - (edge - 0.25).abs() * 2.0).clamp(0.0, 1.0) * 0.3;
    let area = alpha.iter().filter(|&&a| a > 0.5).count().max(1) as f32;
    let skel = skeleton_len(alpha, w, h) as f32;
    // 骨架长/面积: 笔画越细长比值越高;断笔/堆墨都会拉低
    let skel_score = (skel / area * 6.0).clamp(0.0, 1.0);
    ink_score * 0.6 + skel_score * 0.4
}

fn ink_mask(img: &Img) -> (Vec<f32>, f32) {
    // 构建32真样本: 照片里有桌面/横线/笔,旧四角背景法把它们全当墨。
    // 改暗墨提取: 纸面亮度取90分位,只认明显暗于纸面的像素,
    // 蓝色横线(B-R大)压制,桌面木纹(亮)自然排除。
    let mut lums: Vec<f32> = img.pixels().step_by(13).map(|p| lum(p)).collect();
    lums.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bg = lums[(lums.len() as f32 * 0.90) as usize].clamp(140.0, 255.0);
    let mut mask: Vec<f32> = img.pixels().map(|p| {
        let mut a = ((bg * 0.80 - lum(p)) / (bg * 0.48)).clamp(0.0, 1.0);
        // 构建35: 只压浅蓝横线/蓝格(亮),深蓝墨水(暗)是真字迹
        // 不能压——旧规则把蓝笔样本整页压没,字形学不到、墨色发灰
        if p[2] as i32 - p[0] as i32 > 18 && lum(p) > bg * 0.55 { a *= 0.12; }
        a
    }).collect();
    // 扫描退化去噪: 小连通域(<10px)清掉,防噪声把行带粘成一带;
    // 真笔画连通域远大于此,标点也通常>10px
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w > 2 && h > 2 {
        let mut seen = vec![false; w * h];
        for start in 0..w * h {
            if mask[start] <= 0.3 || seen[start] { continue; }
            let mut stack = vec![start];
            seen[start] = true;
            let mut comp = Vec::new();
            while let Some(p) = stack.pop() {
                comp.push(p);
                let (x, y) = (p % w, p / w);
                for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y),
                                 (x, y.wrapping_sub(1)), (x, y + 1)] {
                    if nx < w && ny < h {
                        let q = ny * w + nx;
                        if !seen[q] && mask[q] > 0.3 {
                            seen[q] = true; stack.push(q);
                        }
                    }
                }
            }
            if comp.len() < 10 {
                for p in comp { mask[p] = 0.0; }
            }
        }
    }
    (mask, bg)
}

/// 多页样本合并(PDF多页/多张): 字形并集,风格参数平均
pub fn merge_samples(list: Vec<HandSample>) -> Option<HandSample> {
    let mut it = list.into_iter();
    let mut out = it.next()?;
    let mut n = 1f32;
    for s in it {
        n += 1.0;
        for c in 0..3 { out.ink[c] = ((out.ink[c] as f32 * (n - 1.0) + s.ink[c] as f32) / n) as u8; }
        out.stroke_ratio += (s.stroke_ratio - out.stroke_ratio) / n;
        out.slant_deg += (s.slant_deg - out.slant_deg) / n;
        out.size_cv += (s.size_cv - out.size_cv) / n;
        out.spacing += (s.spacing - out.spacing) / n;
        out.aspect += (s.aspect - out.aspect) / n;
        out.wobble += (s.wobble - out.wobble) / n;
        for (k, v) in s.glyphs { out.glyphs.entry(k).or_insert(v); }
        out.elapsed_ms += s.elapsed_ms;
        out.bands += s.bands;
        out.ocr_bands += s.ocr_bands;
        out.char_h_px += (s.char_h_px - out.char_h_px) / n;
        out.line_pitch_px += (s.line_pitch_px - out.line_pitch_px) / n;
        out.line_pitch_ratio += (s.line_pitch_ratio - out.line_pitch_ratio) / n;
        out.est_chars += s.est_chars;
        out.body_lines += s.body_lines;
        out.other_lines += s.other_lines;
        if s.other_h_px > out.other_h_px { out.other_h_px = s.other_h_px; }
        if !s.recognized.is_empty() {
            if !out.recognized.is_empty() { out.recognized.push('\n'); }
            out.recognized.push_str(&s.recognized);
        }
    }
    Some(out)
}

/// 分析用户手写样本: 墨色/笔画/倾斜 + 逐字字形提取(OCR对位)
pub const SAMPLE_SENTENCE: &str = "永和九年岁在癸丑暮春";
pub fn analyze_sample(img: &Img) -> HandSample { analyze_sample_known(img, "") }
pub fn sample_by_token(token: u64) -> Option<HandSample> {
    CACHE.lock().ok().and_then(|g| g.iter()
        .find(|(h, _, _)| *h == token).map(|(_, _, v)| v.clone()))
}
use std::sync::Mutex;
// 构建36样本缓存改多份: 旧单份缓存学完第二个样本,第一个令牌就
// 失效,续写悄悄退回没样本的大小。保留最近6份。
static CACHE: Mutex<Vec<(u64, String, HandSample)>> = Mutex::new(Vec::new());
pub fn analyze_sample_known(img: &Img, known: &str) -> HandSample {
    analyze_sample_tier(img, known, "auto")
}
/// tier: auto=学正文(占多数那档) / large=学大字档 / small=学小字档。
/// 标题+正文混框时分簇,不默默把两种字号拉平。
pub fn analyze_sample_tier(img: &Img, known: &str, tier: &str) -> HandSample {
    // 样本分析缓存: 同一样本重复书写不重复OCR(大模型CPU贵)
    let mut hash: u64 = 1469598103934665603;
    for p in img.pixels().step_by(37) {
        hash ^= p[0] as u64; hash = hash.wrapping_mul(1099511628211);
    }
    if let Ok(g) = CACHE.lock() {
        if let Some((_, _, v)) = g.iter()
            .find(|(h, k, _)| *h == hash && k == &format!("{known}|{tier}")) {
            return v.clone();
        }
    }
    let mut out = analyze_sample_inner2(img, known, true, tier, 0.0);
    out.token = hash;
    // 个人字形库增量学习: 新字形入库,库里旧字形并入本次样本
    if !out.glyphs.is_empty() { glyph_lib_merge(&out.glyphs); }
    for (ch, g) in glyph_lib_load() { out.glyphs.entry(ch).or_insert(g); }
    if let Ok(mut g) = CACHE.lock() {
        g.retain(|(h, k, _)| !(*h == hash && k == &format!("{known}|{tier}")));
        g.push((hash, format!("{known}|{tier}"), out.clone()));
        while g.len() > 6 { g.remove(0); }
    }
    out
}
fn analyze_sample_inner2(img: &Img, known: &str, allow_deskew: bool,
                         tier: &str, deskew_deg: f32) -> HandSample {
    let t0 = std::time::Instant::now();
    // 构建35斜拍样本自动旋正: 随手拍整页手写行线倾斜时行投影
    // 把多行并成一带,字形一个都学不到(实测 bands=1 glyphs=0)。
    // 先用行投影方差估行倾角,超过2.5度就旋正整图再分析。
    if allow_deskew {
        let (w0, h0) = (img.width() as usize, img.height() as usize);
        let (mask0, bg0) = ink_mask(img);
        // 估角只用深色偏蓝墨点(蓝笔/黑笔都算): 桌面键盘等水平
        // 背景结构会把行倾角估成0;蓝墨点不够才退回全部墨点
        let mut blue_pts: Vec<(f32, f32, f32)> = Vec::new();
        let mut pts: Vec<(f32, f32, f32)> = Vec::new();
        for yy in (0..h0).step_by(2) { for xx in (0..w0).step_by(2) {
            let a = mask0[yy * w0 + xx];
            if a > 0.3 { pts.push((xx as f32, yy as f32, a)); }
            let p = img.get_pixel(xx as u32, yy as u32);
            if p[2] as i32 - p[0] as i32 > 8 && lum(p) < bg0 * 0.7 {
                blue_pts.push((xx as f32, yy as f32, 1.0));
            }
        }}
        if blue_pts.len() > 2000 { pts = blue_pts; }
        if pts.len() > 200 {
            let cx = w0 as f32 / 2.0;
            let score = |deg: f32| -> f32 {
                let t = deg.to_radians().tan();
                // 4px分箱: 1px分箱时采样步长与箱宽混叠,0度方差虚高
                let mut hist = vec![0f32; (h0 + w0) / 4 + 2];
                for &(xx, yy, a) in &pts {
                    let ny = ((yy - t * (xx - cx)) / 4.0) as i32
                        + (w0 / 8) as i32;
                    if ny >= 0 && (ny as usize) < hist.len() {
                        hist[ny as usize] += a;
                    }
                }
                let mean = hist.iter().sum::<f32>() / hist.len() as f32;
                hist.iter().map(|v| (v - mean) * (v - mean)).sum()
            };
            let base = score(0.0);
            let mut best = (0f32, base);
            for d in -25..=25i32 {
                let deg = d as f32;
                let s = score(deg);
                if s > best.1 { best = (deg, s); }
            }
            for d in [-0.75f32, -0.5, -0.25, 0.25, 0.5, 0.75] {
                let deg = best.0 + d;
                let s = score(deg);
                if s > best.1 { best = (deg, s); }
            }
            if best.0.abs() >= 2.5 && best.1 > base * 1.15 {
                let theta = best.0.to_radians();
                let (sin_t, cos_t) = (theta.sin(), theta.cos());
                let (cx, cy) = (w0 as f32 / 2.0, h0 as f32 / 2.0);
                let mut out = Img::from_pixel(w0 as u32, h0 as u32,
                    Rgba([253, 252, 249, 255]));
                for oy in 0..h0 { for ox in 0..w0 {
                    let qx = ox as f32 - cx;
                    let qy = oy as f32 - cy;
                    let sx = cos_t * qx - sin_t * qy + cx;
                    let sy = sin_t * qx + cos_t * qy + cy;
                    if sx < 0.0 || sy < 0.0
                        || sx >= (w0 - 1) as f32 || sy >= (h0 - 1) as f32 {
                        continue;
                    }
                    let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
                    let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
                    let p = out.get_pixel_mut(ox as u32, oy as u32);
                    for c in 0..3 {
                        let v = img.get_pixel(x0 as u32, y0 as u32)[c] as f32
                            * (1.0 - fx) * (1.0 - fy)
                            + img.get_pixel((x0 + 1) as u32, y0 as u32)[c] as f32
                            * fx * (1.0 - fy)
                            + img.get_pixel(x0 as u32, (y0 + 1) as u32)[c] as f32
                            * (1.0 - fx) * fy
                            + img.get_pixel((x0 + 1) as u32, (y0 + 1) as u32)[c]
                            as f32 * fx * fy;
                        p[c] = v.clamp(0.0, 255.0) as u8;
                    }
                }}
                if std::env::var("SCANTEXT_DEBUG").is_ok() {
                    eprintln!("[hand-deskew] angle={:.2} score_ratio={:.2}",
                        best.0, best.1 / base.max(1.0));
                }
                return analyze_sample_inner2(&out, known, false, tier, best.0);
            }
        }
    }
    let (w, h) = (img.width() as usize, img.height() as usize);
    let (mask, _bg) = ink_mask(img);
    // 墨色: alpha>0.6 像素中位色
    let mut cols: Vec<[u8; 3]> = Vec::new();
    for (i, p) in img.pixels().enumerate().step_by(3) {
        if mask[i] > 0.6 { cols.push([p[0], p[1], p[2]]); }
    }
    let ink = if cols.is_empty() { [35, 32, 40] } else {
        // 构建37墨色: alpha>0.6像素中位含笔画边缘抗锯齿灰,
        // 续写再alpha混合一遍就发灰不像黑墨。取最暗35%像素的
        // 中位色=笔画芯色,续写浓淡由jink控制。
        cols.sort_by_key(|p| (0.299 * p[0] as f32 + 0.587 * p[1] as f32
            + 0.114 * p[2] as f32) as i32);
        let dark = &cols[..(cols.len() * 35 / 100).max(1)];
        let mut med = [0u8; 3];
        for c in 0..3 {
            let mut v: Vec<u8> = dark.iter().map(|p| p[c]).collect();
            v.sort_unstable();
            med[c] = v[v.len() / 2];
        }
        med
    };
    // 行带分割(行投影)。构建35自适应阈值: 照片纸面明暗渐变让
    // 每行都有底噪墨量,固定小阈值把整页并成一带;阈值取行墨量
    // 中位的45%(干净样本中位近0,退回固定下限)
    let row_ink: Vec<f32> = (0..h).map(|y| mask[y * w..(y + 1) * w].iter().sum()).collect();
    let row_thr = {
        let mut s = row_ink.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = if s.is_empty() { 0.0 } else { s[s.len() / 2] };
        (w as f32 * 0.002).max(2.0).max(med * 0.45)
    };
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut y = 0;
    while y < h {
        if row_ink[y] > row_thr {
            let top = y;
            let mut gap = 0;
            while y < h && gap < 10 {
                if row_ink[y] > row_thr { gap = 0; } else { gap += 1; }
                y += 1;
            }
            bands.push((top, y - gap));
        } else { y += 1; }
    }
    // 笔画宽: 横向游程中位; 字高: 行带高中位
    let mut runs: Vec<usize> = Vec::new();
    for yy in 0..h {
        let mut run = 0;
        for xx in 0..w {
            if mask[yy * w + xx] > 0.5 { run += 1; }
            else { if run > 0 && run < 40 { runs.push(run); } run = 0; }
        }
    }
    runs.sort_unstable();
    let stroke = if runs.is_empty() { 3.0 } else { runs[runs.len() / 2] as f32 };
    let mut heights: Vec<usize> = bands.iter().map(|b| b.1 - b.0).collect();
    heights.sort_unstable();
    let char_h = if heights.is_empty() { 48.0 } else { heights[heights.len() / 2] as f32 };
    // 倾斜: 墨点集上剪切角搜索(粗扫1度+细扫0.25度),不再全图逐角扫描
    // 倾斜测量修(构建38自评): 旧版用绝对yy,多行样本剪切把行与
    // 行错开,列投影方差惩罚真倾斜;下划线长横行又把角度拉向0。
    // 改yy相对所在行带中心,并排除长横线行(游程>图宽25%)。
    let mut line_rows = vec![false; h];
    for yy in 0..h {
        let mut run = 0usize;
        for xx in 0..w {
            if mask[yy * w + xx] > 0.5 { run += 1; if run > w / 4 { line_rows[yy] = true; break; } }
            else { run = 0; }
        }
    }
    let mut ink_pts: Vec<(f32, f32, f32)> = Vec::new();
    for yy in (0..h).step_by(2) {
        if line_rows[yy] { continue; }
        let rel_y = bands.iter()
            .find(|b| yy >= b.0 && yy < b.1)
            .map(|b| yy as f32 - (b.0 + b.1) as f32 / 2.0);
        let Some(rel_y) = rel_y else { continue };
        for xx in (0..w).step_by(2) {
            let a = mask[yy * w + xx];
            if a > 0.3 { ink_pts.push((xx as f32, rel_y, a)); }
        }
    }
    // 构建37倾斜双bug修复: ①采样步长3与1px列宽混叠,0度方差
    // 虚高把倾斜钉死在0(样本明明右斜约4度测出0);改4px分箱。
    // ②剪切符号以合成真值校准(train_style_calib): 字顶偏右
    // (slant_deg为正,合成剪切同号)拉直须nx=xx+tan*yy。
    let slant_score = |deg: f32| -> f32 {
        let sh = deg.to_radians().tan();
        let mut col = vec![0f32; (w + h) / 4 + 2];
        for &(xx, yy, a) in &ink_pts {
            let nx = ((xx + sh * yy) / 4.0) as usize;
            if nx < col.len() { col[nx] += a; }
        }
        let mean = col.iter().sum::<f32>() / col.len() as f32;
        col.iter().map(|v| (v - mean) * (v - mean)).sum()
    };
    let mut best = (0f32, -1f32);
    for deg10 in (-120..=120i32).step_by(10) {
        let deg = deg10 as f32 / 10.0;
        let var = slant_score(deg);
        if var > best.1 { best = (deg, var); }
    }
    for d in [-0.75f32, -0.5, -0.25, 0.25, 0.5, 0.75] {
        let deg = best.0 + d;
        let var = slant_score(deg);
        if var > best.1 { best = (deg, var); }
    }
    // 逐字字形: 行带内列投影切字 + OCR整行对位
    let mut glyphs: HashMap<char, (Vec<f32>, usize, usize, f32, f32)> = HashMap::new();
    let mut recognized = String::new();
    let (mut cell_ws, mut cell_gaps, mut cell_bots) = (Vec::new(), Vec::new(), Vec::new());
    let known_lines: Vec<String> = known.lines().map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty()).collect();
    // 过滤杂带(横线/桌面残留): 只留高度>=中位一半的行带再对位
    let bands: Vec<(usize, usize)> = {
        let mut hs: Vec<usize> = bands.iter().map(|b| b.1 - b.0).collect();
        hs.sort_unstable();
        let med_h = if hs.is_empty() { 0 } else { hs[hs.len() / 2] };
        bands.into_iter().filter(|b| b.1 - b.0 >= med_h / 2 && b.1 - b.0 >= 12).collect()
    };
    let band_total = bands.len();
    // 构建36字号分簇: 行带高取对数找最大间隙,间隙>1.45倍且少数档
    // 不超过总行数1/3才算两档(透视渐变是连续变化,不误拆)。
    // 默认学正文=行数多的一档(平局学小字档),另一档记下给UI明说。
    let (chosen_bands, other_h_px, other_lines): (Vec<bool>, f32, usize) = {
        let hs: Vec<f32> = bands.iter().map(|b| (b.1 - b.0) as f32).collect();
        let mut idx: Vec<usize> = (0..hs.len()).collect();
        idx.sort_by(|a, b| hs[*a].partial_cmp(&hs[*b]).unwrap());
        let (mut split, mut gap) = (0usize, 0f32);
        for i in 1..idx.len() {
            let g = (hs[idx[i]] / hs[idx[i - 1]].max(1.0)).ln();
            if g > gap { gap = g; split = i; }
        }
        let minority = split.min(hs.len() - split);
        if hs.len() >= 3 && gap > 1.45f32.ln() && minority >= 1
            && minority * 3 <= hs.len() + 2 {
            let small: Vec<usize> = idx[..split].to_vec();
            let large: Vec<usize> = idx[split..].to_vec();
            let med = |v: &[usize]| hs[v[v.len() / 2]];
            let body_is_small = small.len() >= large.len();
            let pick_large = match tier {
                "large" => true,
                "small" => false,
                _ => !body_is_small,
            };
            let (pick, other) = if pick_large { (&large, &small) }
                                else { (&small, &large) };
            let mut chosen = vec![false; hs.len()];
            for &i in pick { chosen[i] = true; }
            // 另一档字高同样按墨高口径折算(行带高x0.81,训练校准)
            // 另一档高出2.8倍多半是透视/并带杂带,不是真标题档,
            // 不向用户报一个荒唐字号;仍排除在学习外
            if med(other) > med(pick) * 2.8 {
                (chosen, 0.0, 0)
            } else {
                (chosen, med(other) * 0.81, other.len())
            }
        } else {
            (vec![true; hs.len()], 0.0, 0)
        }
    };
    let body_lines = chosen_bands.iter().filter(|c| **c).count();
    let char_h = {
        let mut hs: Vec<usize> = bands.iter().enumerate()
            .filter(|(i, _)| chosen_bands[*i]).map(|(_, b)| b.1 - b.0).collect();
        hs.sort_unstable();
        if hs.is_empty() { char_h } else { hs[hs.len() / 2] as f32 }
    };
    let mut cell_hs: Vec<f32> = Vec::new();
    let mut ocr_done = 0usize;
    for (bi, &(top, bot)) in bands.iter().enumerate() {
        if bot - top < 12 || !chosen_bands[bi] { continue; }
        let col_ink: Vec<f32> = (0..w).map(|x| (top..bot).map(|yy| mask[yy * w + x]).sum()).collect();
        // 构建35列阈值自适应: 纸面渐变底噪让每列都有墨量,固定
        // 阈值1.0把整行连成一格;取列墨量中位35%为界
        let col_thr = {
            let mut s = col_ink.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = if s.is_empty() { 0.0 } else { s[s.len() / 2] };
            (1.0f32).max(med * 0.35)
        };
        let mut cells: Vec<(usize, usize)> = Vec::new();
        let mut x = 0;
        while x < w {
            if col_ink[x] > col_thr {
                let l = x; let mut gap = 0;
                while x < w && gap < 4 {
                    if col_ink[x] > col_thr { gap = 0; } else { gap += 1; }
                    x += 1;
                }
                if x - gap - l >= 4 { cells.push((l, x - gap)); }
            } else { x += 1; }
        }
        if cells.is_empty() { continue; }
        for (i, &(l, r)) in cells.iter().enumerate() {
            let cw = (r - l) as f32;
            if cw > char_h * 0.15 && cw < char_h * 1.7 {
                cell_ws.push(cw);
                // 字底位置: 该格最下墨行,测基线漂移
                let (mut btm, mut tp) = (top, bot);
                for yy in top..bot {
                    if (l..r).any(|xx| mask[yy * w + xx] > 0.12) {
                        btm = yy; if tp == bot { tp = yy; }
                    }
                }
                cell_bots.push((btm - top) as f32);
                if btm > tp { cell_hs.push((btm - tp + 1) as f32); }
            }
            if i > 0 { cell_gaps.push((l - cells[i - 1].1) as f32); }
        }
        let band_known: String = if known_lines.len() >= 2 {
            known_lines.get(bi).cloned().unwrap_or_default()
        } else if bands.len() == 1 { known.to_string() } else { String::new() };
        let known_n = band_known.chars().filter(|c| !c.is_whitespace()).count();
        // 标准短句: 切字数对不上时按墨迹范围等分(手写粘连/间距不均兜底)
        let mut cells = cells;
        let natural_match = known_n == 0 || cells.len() == known_n;
        if known_n > 1 {
            // 构建37切格DP全局最优: 连笔样本自然切格数远少于
            // 字数,合并/拆分贪心切出7px碎片与188px多字格,字形
            // 张冠李戴。改DP选known_n-1条边界: 代价=边界谷底
            // 墨量 + 字宽偏离期望字距的惩罚,全局最优。
            let l0 = cells.first().map(|c| c.0).unwrap_or(0);
            let r0 = cells.last().map(|c| c.1).unwrap_or(w);
            let pitch = (r0 - l0) as f32 / known_n as f32;
            if pitch > 12.0 {
                // 谷底墨量平滑(5px窗最小值,边界落在笔画间隙)
                let valley = |x: usize| -> f32 {
                    let lo = x.saturating_sub(2);
                    let hi = (x + 2).min(w - 1);
                    (lo..=hi).map(|i| col_ink[i]).fold(f32::MAX, f32::min)
                };
                let min_w = (pitch * 0.42) as usize;
                let max_w = (pitch * 1.85) as usize;
                // dp[k][x]: 前k个字切到x的最小代价
                let width = r0 - l0;
                let inf = f32::MAX / 4.0;
                let mut dp = vec![vec![inf; width + 1]; known_n + 1];
                let mut par = vec![vec![0usize; width + 1]; known_n + 1];
                dp[0][0] = 0.0;
                for k in 1..=known_n {
                    for x in 0..=width {
                        if k == known_n && x != width { continue; }
                        let lo = x.saturating_sub(max_w);
                        let hi = x.saturating_sub(min_w);
                        if hi < lo && x >= min_w { continue; }
                        let mut best = inf;
                        let mut best_p = 0usize;
                        for px in lo..=hi.min(width) {
                            if dp[k - 1][px] >= inf { continue; }
                            let seg_w = (x - px) as f32;
                            let dev = (seg_w - pitch) / pitch;
                            let mut cost = dp[k - 1][px] + dev * dev * 26.0;
                            if k < known_n {
                                cost += valley(l0 + x) * 0.55;
                            }
                            if cost < best { best = cost; best_p = px; }
                        }
                        dp[k][x] = best;
                        par[k][x] = best_p;
                    }
                }
                if dp[known_n][width] < inf {
                    let mut bounds = vec![0usize; known_n + 1];
                    bounds[known_n] = width;
                    let mut x = width;
                    for k in (1..=known_n).rev() {
                        x = par[k][x];
                        bounds[k - 1] = x;
                    }
                    cells = (0..known_n)
                        .map(|i| (l0 + bounds[i], l0 + bounds[i + 1]))
                        .collect();
                }
            }
        }
        let bb = BBox { x: cells.first().map(|c| c.0 as i32).unwrap_or(0),
            y: top as i32,
            w: (cells.last().map(|c| c.1).unwrap_or(w)
                - cells.first().map(|c| c.0).unwrap_or(0)) as i32,
            h: (bot - top) as i32 };
        // OCR 预算: 最多认 8 行、总耗时 18 秒封顶。PDF 整页几十行
        // 逐行大模型识别是学习一分钟没好的主因;超预算的行只学风格,
        // 不拖死整次学习(界面另有进度与超时兜底)。
        let mut ocr_chars: Vec<(char, f32, BBox)> = Vec::new();
        let text = if known_n > 0 { band_known.clone() }
        else if ocr_done >= 8 || t0.elapsed().as_secs() >= 18 { String::new() }
        else {
            ocr_done += 1;
            match crate::core::ocr::ocr_line_fast(img, bb, "auto") {
                Ok(r) => {
                    ocr_chars = r.chars.iter()
                        .filter_map(|c| c.text.chars().next()
                            .map(|ch| (ch, c.conf, c.cell))).collect();
                    r.text.chars().filter(|c| !c.is_whitespace()).collect()
                }
                Err(_) => String::new(),
            }
        };
        recognized.push_str(&text);
        recognized.push('\n');
        // 标准短句样本: 已知文字与切字数对上就按已知文字对位,不依赖OCR读对
        let known_chars: Vec<char> = band_known.chars().filter(|c| !c.is_whitespace()).collect();
        let chars: Vec<char> = if known_chars.len() == cells.len() && !known_chars.is_empty() {
            known_chars
        } else { text.chars().collect() };
        // 已知文字时等分谷底切格提取(连笔粘连的真实样本靠这个);
        // OCR 对位则须自然切格数对齐,否则碎片错位不如只学风格
        let can_extract = chars.len() == cells.len() && !chars.is_empty()
            && (natural_match || known_n > 0);
        if std::env::var("SCANTEXT_DEBUG").is_ok() {
            eprintln!("[hand-band] bi={bi} top={top} bot={bot} cells={} known_n={known_n} natural={natural_match} widths={:?} chars={:?}",
                cells.len(), cells.iter().map(|c| c.1 - c.0).collect::<Vec<_>>(),
                chars.iter().collect::<String>());
        }
        if can_extract {
            for (ch, &(l, r)) in chars.iter().zip(cells.iter()) {
                // 裁到墨迹包围盒: 整行高当字高会把「一/口」拉满格,不像本人
                let (mut x0, mut x1, mut y0, mut y1) = (r, l, bot, top);
                for yy in top..bot { for xx in l..r {
                    if mask[yy * w + xx] > 0.12 {
                        x0 = x0.min(xx); x1 = x1.max(xx + 1);
                        y0 = y0.min(yy); y1 = y1.max(yy + 1);
                    }
                }}
                if x1 <= x0 || y1 <= y0 { continue; }
                let pad = 2usize;
                let x0 = x0.saturating_sub(pad).max(l);
                let x1 = (x1 + pad).min(r);
                let y0 = y0.saturating_sub(pad).max(top);
                let y1 = (y1 + pad).min(bot);
                let (gw, gh) = (x1 - x0, y1 - y0);
                let mut alpha = vec![0f32; gw * gh];
                for yy in 0..gh { for xx in 0..gw {
                    alpha[yy * gw + xx] = (mask[(y0 + yy) * w + x0 + xx] * 1.35).clamp(0.0, 1.0);
                }}
                let hfrac = (gh as f32 / (bot - top) as f32).clamp(0.25, 1.0);
                // 对位: 字底距行基线(行带底)的比例。「一/口」这类
                // 小字在原行里悬在中间,写入时按底边贴基线会沉底,
                // 记住这个偏移,续写时悬回原高度
                let boff = ((bot - y1) as f32 / (bot - top) as f32).clamp(0.0, 0.6);
                // 构建37同字多实例择优: 首现切格错位会让该字
                // 每次都错(更切成得)。宽高比接近0.75且墨量
                // 正常的实例胜出。
                let quality = |a: &Vec<f32>, w: usize, h: usize| -> f32 {
                    let aspect = w as f32 / h.max(1) as f32;
                    let cov = a.iter().filter(|v| **v > 0.3).count() as f32
                        / a.len().max(1) as f32;
                    -((aspect - 0.75).abs() * 1.6
                      + (cov - 0.16).abs() * 2.2)
                };
                let better = match glyphs.get(ch) {
                    None => true,
                    Some((oa, ow, oh, _, _)) =>
                        quality(&alpha, gw, gh) > quality(oa, *ow, *oh),
                };
                if better { glyphs.insert(*ch, (alpha, gw, gh, hfrac, boff)); }
            }
        } else if known_n == 0 && !ocr_chars.is_empty() {
            // 构建37: 不填样本文字时整行切格数与识别字数常对不上,
            // 旧逻辑整行字形全丢(真样本6行只学到9字)。改按OCR
            // 逐字格提取高置信字,低置信宁丢不误标。
            for (ch, conf, cell) in &ocr_chars {
                // 中文OCR读英文连笔会把碎片误标成a/r/s且置信不低,
                // 复用后英文续写满是错字形。OCR路径不提取ASCII字形,
                // 英文字形只认用户填的已知样本文字。
                if *conf < 0.65 || glyphs.contains_key(ch)
                    || !ch.is_alphanumeric() || ch.is_ascii() { continue; }
                let l = (cell.x.max(0) as usize).min(w);
                let r = ((cell.x + cell.w).max(0) as usize).min(w);
                if r <= l { continue; }
                let (mut x0, mut x1, mut y0, mut y1) = (r, l, bot, top);
                for yy in top..bot { for xx in l..r {
                    if mask[yy * w + xx] > 0.12 {
                        x0 = x0.min(xx); x1 = x1.max(xx + 1);
                        y0 = y0.min(yy); y1 = y1.max(yy + 1);
                    }
                }}
                if x1 <= x0 || y1 <= y0 { continue; }
                let pad = 2usize;
                let x0 = x0.saturating_sub(pad).max(l);
                let x1 = (x1 + pad).min(r);
                let y0 = y0.saturating_sub(pad).max(top);
                let y1 = (y1 + pad).min(bot);
                let (gw, gh) = (x1 - x0, y1 - y0);
                let mut alpha = vec![0f32; gw * gh];
                for yy in 0..gh { for xx in 0..gw {
                    alpha[yy * gw + xx] =
                        (mask[(y0 + yy) * w + x0 + xx] * 1.35).clamp(0.0, 1.0);
                }}
                let hfrac = (gh as f32 / (bot - top) as f32).clamp(0.25, 1.0);
                let boff = ((bot - y1) as f32 / (bot - top) as f32).clamp(0.0, 0.6);
                glyphs.insert(*ch, (alpha, gw, gh, hfrac, boff));
            }
        }
    }
    let mean = |v: &[f32]| if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 };
    let cv = |v: &[f32]| { let m = mean(v);
        if m <= 0.0 || v.len() < 3 { 0.16 }
        else { (v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / v.len() as f32).sqrt() / m } };
    let med = |v: &mut Vec<f32>, d: f32| { if v.is_empty() { d } else {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] } };
    // 墨高归一: 以样本字形墨高中位为 1,写入时小字不拉满大字不压扁
    if !glyphs.is_empty() {
        let mut hs: Vec<f32> = glyphs.values().map(|g| g.2 as f32).collect();
        hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_h = hs[hs.len() / 2].max(1.0);
        for g in glyphs.values_mut() {
            g.3 = (g.2 as f32 / med_h).clamp(0.45, 1.15);
        }
    }
    let spacing_est = ((med(&mut cell_ws.clone(), char_h * 0.61)
        + med(&mut cell_gaps.clone(), char_h * 0.12))
        / (char_h * 0.81).max(1.0)).clamp(0.70, 1.35);
    let style = match_style(&glyphs, (stroke / char_h).clamp(0.03, 0.30),
        best.0, med(&mut cell_ws.clone(), char_h * 0.6) / (char_h * 0.81).max(1.0),
        spacing_est, cv(&cell_ws).clamp(0.06, 0.28));
    // 字高口径(构建36训练校准 tools/train_size_calib.py): 逐字墨高
    // 中位估真字高误差约7%,行带高直接当字高误差约29%(含上下伸
    // 笔画极值)。切不到字格时退回行带高x0.81。
    let char_h_px = if cell_hs.len() >= 3 {
        med(&mut cell_hs.clone(), char_h * 0.81)
    } else { char_h * 0.81 };
    let pitch_px = {
        let tops: Vec<f32> = bands.iter().enumerate()
            .filter(|(i, _)| chosen_bands[*i]).map(|(_, b)| b.0 as f32).collect();
        let mut diffs: Vec<f32> = tops.windows(2).map(|t| t[1] - t[0])
            .filter(|d| *d > char_h_px * 0.8 && *d < char_h_px * 4.5).collect();
        if diffs.is_empty() { 0.0 } else { med(&mut diffs, 0.0) }
    };
    HandSample {
        ink,
        stroke_ratio: (stroke / char_h).clamp(0.03, 0.30),
        slant_deg: best.0.clamp(-12.0, 12.0),
        size_cv: cv(&cell_ws).clamp(0.06, 0.28),
        // 字距/宽高比以字墨高(约行带高0.58)为基准: 以行带高为基准
        // 会把字距压到0.62导致复用字形互相重叠
        // 字距=字格推进/字墨高(构建36校准口径,旧分母行带高x0.58
        // 把正常间距算成偏松顶格1.25)
        spacing: ((med(&mut cell_ws.clone(), char_h_px * 0.75)
            + med(&mut cell_gaps.clone(), char_h_px * 0.15))
            / char_h_px.max(1.0)).clamp(0.70, 1.35),
        aspect: (med(&mut cell_ws.clone(), char_h_px * 0.75)
            / char_h_px.max(1.0)).clamp(0.50, 1.20),
        wobble: (cv(&cell_bots) * 0.55).clamp(0.03, 0.22),
        glyphs,
        recognized: recognized.trim().to_string(),
        style,
        token: 0,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        bands: band_total,
        ocr_bands: ocr_done,
        char_h_px,
        line_pitch_px: pitch_px,
        line_pitch_ratio: if pitch_px > 0.0 && char_h_px > 0.0 {
            (pitch_px / char_h_px).clamp(1.05, 2.6)
        } else { 0.0 },
        est_chars: cell_ws.len(),
        body_lines,
        other_h_px,
        other_lines,
        deskew_deg,
        src_w: w as f32,
    }
}

/// 新字字体自动匹配(构建37): 旧版只比拉伸归一IoU,粗工整字体
/// 靠覆盖率取胜(细行草样本匹配成站酷快乐体,续写完全不像)。
/// 改复合评分: 字形IoU(保宽高比归一)+行草度先验与样本行草度
/// 接近程度+笔画粗细接近程度。样本行草度由笔画细/倾斜/字形
/// 瘦窄估。
fn match_style(glyphs: &HashMap<char, (Vec<f32>, usize, usize, f32, f32)>,
               stroke_ratio: f32, slant_deg: f32, aspect: f32,
               spacing: f32, size_cv: f32) -> String {
    // 字体行草度先验: 龙藏/柳建毛草最行草,快乐/黄油工整
    let cursive_prior = |style: &str| match style {
        "longcang" => 1.0, "liujian" => 0.95, "zhimang" => 0.80,
        "mashan" => 0.55, "maoken" => 0.32, "lxgw" => 0.24,
        "xiaowei" => 0.25, "kuaile" => 0.10, "kai" => 0.15,
        _ => 0.05,
    };
    let thin = ((0.10 - stroke_ratio) / 0.07).clamp(0.0, 1.0);
    let narrow = ((0.95 - aspect) / 0.45).clamp(0.0, 1.0);
    let slanted = (slant_deg.abs() / 6.0).clamp(0.0, 1.0);
    // 连笔度实测: 逐字墨迹连通域中位。工整字笔画分离(域多),
    // 行草字笔画粘连(域少)。只靠细/瘦/斜会把细笔工整的
    // 学生字误判行草(公开样本实测匹配成志莽行书,不像)。
    let mut comps: Vec<f32> = Vec::new();
    for (a, w, h, _, _) in glyphs.values() {
        if *w < 4 || *h < 4 { continue; }
        // 下划线/横线成分不算连笔: 宽度占满字格的横向成分在
        // 计数时跳过,否则考试样本整字被下划线连成1域误判行草
        let (w, h) = (*w, *h);
        let mut seen = vec![false; w * h];
        let mut n = 0usize;
        for i in 0..w * h {
            if a[i] <= 0.3 || seen[i] { continue; }
            let mut stack = vec![i];
            seen[i] = true;
            let (mut minx, mut maxx, mut miny, mut maxy) =
                (i % w, i % w, i / w, i / w);
            while let Some(p) = stack.pop() {
                let (x, y) = (p % w, p / w);
                minx = minx.min(x); maxx = maxx.max(x);
                miny = miny.min(y); maxy = maxy.max(y);
                for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y),
                                 (x, y.wrapping_sub(1)), (x, y + 1)] {
                    if nx < w && ny < h {
                        let q = ny * w + nx;
                        if !seen[q] && a[q] > 0.3 {
                            seen[q] = true;
                            stack.push(q);
                        }
                    }
                }
            }
            // 宽扁成分(下划线)不计入连笔度
            let wide_flat = ((maxx - minx + 1) as f32) > (w as f32 * 0.8)
                && ((maxy - miny + 1) as f32) < (h as f32 * 0.25);
            if !wide_flat { n += 1; }
        }
        if n > 0 { comps.push(n as f32); }
    }
    comps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_comp = if comps.is_empty() { 2.5 }
        else { comps[comps.len() / 2] };
    let connected = ((4.0 - med_comp) / 2.5).clamp(0.0, 1.0);
    // 大小波动大=随手写行草(工整硬笔字号齐);倾斜测不准时靠它补
    let loose = ((size_cv - 0.10) / 0.18).clamp(0.0, 1.0);
    let mut target = (thin * 0.12 + narrow * 0.16 + slanted * 0.12
        + connected * 0.35 + loose * 0.25).clamp(0.0, 1.0);
    // 松散宽字格(spacing/aspect都大)=行草挥洒,连通域被切格碎片
    // 污染时target虚低(蓝笔行草实测0.21误判硬笔);紧凑窄字格
    // 才是硬笔工整。松散样本行草度下限抬到0.72。
    if spacing > 0.95 && aspect > 0.82 { target = target.max(0.72); }
    if std::env::var("SCANTEXT_DEBUG").is_ok() {
        eprintln!("[match_style] med_comp={med_comp} target={target:.2}");
    }
    if glyphs.len() < 3 {
        return if target > 0.55 { "longcang".into() }
               else { "maoken".into() };
    }
    // 保宽高比归一到40x40(旧版拉伸把瘦字拉胖,IoU失真)
    let norm = |a: &[f32], w: usize, h: usize| -> Vec<f32> {
        let n = 40usize;
        let mut out = vec![0f32; n * n];
        let scale = (n as f32 / w.max(1) as f32).min(n as f32 / h.max(1) as f32);
        let (tw, th) = ((w as f32 * scale) as usize, (h as f32 * scale) as usize);
        let (ox, oy) = ((n - tw) / 2, (n - th) / 2);
        for y in 0..th { for x in 0..tw {
            out[(oy + y) * n + ox + x] =
                a[(y * h / th.max(1)) * w + (x * w / tw.max(1))];
        }}
        out
    };
    // 硬笔/工整样本(target低)只在硬笔字体里选,书法体(马善政/
    // 志莽/龙藏/柳建)毛笔粗细变化再像也不是硬笔,直接排除;
    // 行草样本才进书法/行书池。构建38自评: 公开硬笔样本匹配
    // 马善政,续写带毛笔味完全不像。
    // 全池评分但硬笔样本对书法体加重惩罚(见score): 硬池一刀切
    // 会把蓝笔行草(宽字格/细笔画)误判硬笔,全池+惩罚更稳
    let pool: &[&str] = &["maoken", "lxgw", "zhimang", "longcang",
        "liujian", "mashan"];
    let mut best = (pool[0].to_string(), -1f32);
    for style in pool.iter().copied() {
        let Some(data) = hand_font(style) else { continue };
        let Ok(font) = FontRef::try_from_slice(&data) else { continue };
        let (mut inter, mut union) = (0f32, 0f32);
        let mut font_runs: Vec<usize> = Vec::new();
        for (ch, (a, w, h, _, _)) in glyphs.iter().take(16) {
            let sf = font.as_scaled(PxScale::from(40.0));
            let gid = font.glyph_id(*ch);
            if gid.0 == 0 { continue; }
            let mut fa = vec![0f32; 40 * 40];
            let g = gid.with_scale_and_position(PxScale::from(40.0),
                ab_glyph::point(0.0, sf.ascent()));
            if let Some(out) = font.outline_glyph(g) {
                let bb = out.px_bounds();
                out.draw(|gx, gy, cov| {
                    let x = bb.min.x as i32 + gx as i32;
                    let y = bb.min.y as i32 + gy as i32;
                    if x >= 0 && y >= 0 && x < 40 && y < 40 {
                        let i = y as usize * 40 + x as usize;
                        fa[i] = (fa[i] + cov).min(1.0);
                    }
                });
            }
            for y in 0..40 {
                let mut run = 0usize;
                for x in 0..40 {
                    if fa[y * 40 + x] > 0.5 { run += 1; }
                    else { if run > 0 && run < 16 { font_runs.push(run); } run = 0; }
                }
            }
            // 字体字形同样保宽高比归一再比
            let (mut x0, mut x1, mut y0, mut y1) = (40usize, 0usize, 40usize, 0usize);
            for y in 0..40 { for x in 0..40 {
                if fa[y * 40 + x] > 0.12 {
                    x0 = x0.min(x); x1 = x1.max(x + 1);
                    y0 = y0.min(y); y1 = y1.max(y + 1);
                }
            }}
            let fa = if x1 > x0 && y1 > y0 {
                let (fw, fh) = (x1 - x0, y1 - y0);
                let mut crop = vec![0f32; fw * fh];
                for y in 0..fh { for x in 0..fw {
                    crop[y * fw + x] = fa[(y0 + y) * 40 + x0 + x];
                }}
                norm(&crop, fw, fh)
            } else { fa };
            let sa = norm(a, *w, *h);
            for i in 0..1600 {
                inter += sa[i].min(fa[i]);
                union += sa[i].max(fa[i]);
            }
        }
        let iou = if union > 0.0 { inter / union } else { 0.0 };
        font_runs.sort_unstable();
        let font_stroke = if font_runs.is_empty() { 0.08 }
            else { font_runs[font_runs.len() / 2] as f32 / 40.0 };
        let stroke_close = 1.0 - ((font_stroke - stroke_ratio).abs() / 0.08).clamp(0.0, 1.0);
        // 笔画均匀度: 硬笔粗细均匀,毛笔体游程宽分布散。样本细
        // 笔画时惩罚粗细变化大的字体(毛笔化)。
        let run_cv = if font_runs.len() > 8 {
            let m = font_runs.iter().sum::<usize>() as f32 / font_runs.len() as f32;
            let v = font_runs.iter().map(|r| (*r as f32 - m).powi(2)).sum::<f32>()
                / font_runs.len() as f32;
            if m > 0.0 { v.sqrt() / m } else { 0.0 }
        } else { 0.0 };
        let uniform = (1.0 - ((run_cv - 0.55) / 0.55).clamp(0.0, 1.0))
            * if target < 0.58 { 1.0 } else { 0.3 };
        let cursive_close = 1.0 - (cursive_prior(style) - target).abs();
        let brush_pen = if target < 0.35
            && matches!(style, "mashan" | "zhimang" | "longcang" | "liujian")
            { 0.18 } else { 0.0 };
        let score = iou * 0.50 + cursive_close * 0.25 + stroke_close * 0.10
            + uniform * 0.15 - brush_pen;
        if std::env::var("SCANTEXT_DEBUG").is_ok() {
            eprintln!("[match_style] {style} iou={iou:.3} font_stroke={font_stroke:.3} run_cv={run_cv:.2} cursive_close={cursive_close:.2} target={target:.2} score={score:.3}");
        }
        if score > best.1 { best = (style.to_string(), score); }
    }
    best.0
}

fn hand_font(style: &str) -> Option<Vec<u8>> {
    let file = match style {
        "zhimang" => "ZhiMangXing-Regular.ttf",
        "longcang" => "LongCang-Regular.ttf",
        "liujian" => "LiuJianMaoCao-Regular.ttf",
        "kuaile" => "ZCOOLKuaiLe-Regular.ttf",
        "huangyou" => "ZCOOLQingKeHuangYou-Regular.ttf",
        "xiaowei" => "ZCOOLXiaoWei-Regular.ttf",
        "caveat" => "Caveat-Variable.ttf",
        "kalam" => "Kalam-Regular.ttf",
        "patrick" => "PatrickHand-Regular.ttf",
        "architects" => "ArchitectsDaughter-Regular.ttf",
        "indie" => "IndieFlower-Regular.ttf",
        "gochi" => "GochiHand-Regular.ttf",
        "maoken" => "MaokenYingBiKaiShuJ.ttf",
        "mashan" => "MaShanZheng-Regular.ttf",
        "lxgw" => "LXGWWenKaiLite-Light.ttf",
        "kai" => "",
        _ => "MaokenYingBiKaiShuJ.ttf",
    };
    if file.is_empty() {
        for p in ["C:\\Windows\\Fonts\\simkai.ttf",
                  "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"] {
            if let Ok(d) = std::fs::read(p) { return Some(d); }
        }
        return None;
    }
    let mut dirs: Vec<std::path::PathBuf> = vec![
        "vendor/fonts".into(), "fonts".into(), "../vendor/fonts".into()];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            dirs.push(d.join("fonts"));
            dirs.push(d.join("models").join("fonts"));
        }
    }
    for d in dirs {
        if let Ok(data) = std::fs::read(d.join(file)) { return Some(data); }
    }
    None
}

fn seed_rand(seed: u64) -> f32 {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    x ^= x >> 33;
    (x % 10000) as f32 / 10000.0
}


/// 笔型质感: 对字形alpha做笔型变换(粗细/渗墨/颗粒/浓淡)
fn pen_transform(alpha: &mut Vec<f32>, w: usize, h: usize, pen: &str, size: f32, seed: u64) {
    let dilate = |a: &Vec<f32>, r: i32| -> Vec<f32> {
        let mut out = vec![0f32; w * h];
        for y in 0..h as i32 { for x in 0..w as i32 {
            let mut m = 0f32;
            for dy in -r..=r { for dx in -r..=r {
                let (nx, ny) = (x + dx, y + dy);
                if nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 {
                    m = m.max(a[ny as usize * w + nx as usize]);
                }
            }}
            out[y as usize * w + x as usize] = m;
        }}
        out
    };
    let erode = |a: &Vec<f32>, r: i32| -> Vec<f32> {
        let mut out = vec![0f32; w * h];
        for y in 0..h as i32 { for x in 0..w as i32 {
            let mut m = 1f32;
            for dy in -r..=r { for dx in -r..=r {
                let (nx, ny) = (x + dx, y + dy);
                if nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 {
                    m = m.min(a[ny as usize * w + nx as usize]);
                }
            }}
            out[y as usize * w + x as usize] = m;
        }}
        out
    };
    let blur = |a: &Vec<f32>| -> Vec<f32> {
        let mut out = vec![0f32; w * h];
        for y in 0..h as i32 { for x in 0..w as i32 {
            let mut sum = 0f32; let mut n = 0f32;
            for dy in -1..=1 { for dx in -1..=1 {
                let (nx, ny) = (x + dx, y + dy);
                if nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 {
                    sum += a[ny as usize * w + nx as usize]; n += 1.0;
                }
            }}
            out[y as usize * w + x as usize] = sum / n;
        }}
        out
    };
    let r = ((size / 48.0).round() as i32).clamp(1, 3);
    match pen {
        "brush" => { // 毛笔: 加粗+渗墨边缘+浓淡
            *alpha = dilate(alpha, r);
            let b = blur(alpha);
            for i in 0..alpha.len() { alpha[i] = (alpha[i] * 0.75 + b[i] * 0.45).min(1.0).powf(0.8); }
        }
        "water" => { // 水笔: 更粗半透明渗开
            *alpha = dilate(alpha, r + 1);
            *alpha = blur(alpha);
            for a in alpha.iter_mut() { *a *= 0.72; }
        }
        "fountain" => { // 钢笔: 边缘羽化+墨色沉积(低alpha区加深)
            let b = blur(alpha);
            for i in 0..alpha.len() {
                alpha[i] = (alpha[i] * 0.85 + b[i] * 0.30).min(1.0);
                if alpha[i] > 0.15 && alpha[i] < 0.7 { alpha[i] = (alpha[i] * 1.25).min(1.0); }
            }
        }
        "ballpoint" => { // 圆珠笔: 变细+颗粒(芯部保实,不许断墨发虚)
            let e = erode(alpha, 1);
            for i in 0..alpha.len() {
                // 软腐蚀: 只收边缘,笔画芯(alpha>=0.8)保持实心
                alpha[i] = ((e[i] - 0.15) / 0.55).clamp(0.0, 1.0).powf(0.7).max(alpha[i] * 0.55);
                let n = seed_rand(seed + (i * 31) as u64);
                if alpha[i] < 0.8 { alpha[i] *= 0.85 + n * 0.15; }
            }
        }
        _ => { // 中性笔: 细笔画(软腐蚀收边缘,芯部保实防没墨感)
            if size > 56.0 {
                let e = erode(alpha, 1);
                for i in 0..alpha.len() {
                    alpha[i] = ((e[i] - 0.15) / 0.55).clamp(0.0, 1.0).powf(0.7).max(alpha[i] * 0.55);
                }
            }
            let b = blur(alpha);
            for i in 0..alpha.len() { alpha[i] = (alpha[i] * 0.92 + b[i] * 0.12).min(1.0); }
        }
    }
    // 下笔压力曲线(起笔轻-行笔重-收笔提锋)+横细竖粗:
    // 沿字形对角线方向压力呈钟形,边缘像素按梯度方向调浓淡,
    // 笔画粗细随压力变化(高压区膨胀感用alpha加深模拟)
    // 深浅只留真人式轻微笔压差: 强度收小,芯部不参与调淡
    let strength = match pen { "brush" => 0.30, "fountain" => 0.22,
        "water" => 0.20, "ballpoint" => 0.15, _ => 0.12 };
    let src = alpha.clone();
    for y in 0..h { for x in 0..w {
        let i = y * w + x;
        if src[i] < 0.02 { continue; }
        let t = (x as f32 / w.max(1) as f32 * 0.6 + y as f32 / h.max(1) as f32 * 0.4);
        let pressure = 0.72 + 0.50 * (std::f32::consts::PI * t.clamp(0.0, 1.0)).sin();
        // 梯度方向: 横画(上下梯度大)略细,竖画略粗
        let gx = if x + 1 < w && x > 0 { (src[i + 1] - src[i - 1]).abs() } else { 0.0 };
        let gy = if y + 1 < h && y > 0 { (src[i + w] - src[i - w]).abs() } else { 0.0 };
        let dir = if gx + gy > 0.01 { (gx - gy) / (gx + gy) } else { 0.0 };
        let mut m = (1.0 + strength * (pressure - 1.0)
            + strength * 0.35 * dir).clamp(0.95, 1.05);
        if src[i] >= 0.8 { m = m.max(0.98); } // 主体实黑,起收笔边缘才略淡
        alpha[i] = (src[i] * m).clamp(0.0, 1.0);
    }}
}

/// 多点控制变形(Noah思路): 字形上布控制点网格,TPS薄板样条逐点
/// 位移调笔画走向/宽高/起收笔;每点带墨压值,TPS插值成压力场
/// 控制深浅(主体实墨,起收/边缘轻微笔压差)。
/// 新老共同生成: 16x16 密集网格(GPU训练验证16最优,32/64更差)
/// 与旧 6x6 网格逐字质量门选最佳(见 write_handwriting)。
/// 位移幅度约字号2%,四角与基线行收小不飘基线;确定性种子。
/// 密集网格位移先邻域平滑,防逐点随机把笔画抖成波浪。
fn tps_warp(alpha: &mut Vec<f32>, w: usize, h: usize, cell: f32, seed: u64, grid: usize, anchor_y: f32) {
    let g = grid.clamp(3, 16);
    let n = g * g;
    let amp = cell * if g >= 16 { 0.020 } else { 0.026 };
    let mut src_pts = Vec::with_capacity(n);
    let mut dst_pts = Vec::with_capacity(n);
    let mut press = Vec::with_capacity(n);
    for gy in 0..g { for gx in 0..g {
        let fx = gx as f32 / (g - 1) as f32;
        let fy = gy as f32 / (g - 1) as f32;
        let (px, py) = (fx * (w - 1) as f32, fy * (h - 1) as f32);
        // 边缘/基线行位移收小: 内部点主导变形
        let damp = (1.0 - (fx - 0.5).abs() * 1.2).max(0.25)
            * (1.0 - (fy - 0.85).abs() * 0.9).max(0.3);
        let k = (gy * g + gx) as u64;
        // 偏旁部首变形: 左右部件反向微移(间距真人式不齐),上下部件同理
        let comp = if fx < 0.5 { -1.0 } else { 1.0 }
            * (seed_rand(seed + 401) - 0.5) * amp * 0.8;
        let dx = (seed_rand(seed + 101 + k * 7) - 0.5) * 2.0 * amp * damp + comp * damp;
        let base_damp = ((py - anchor_y).abs() / (0.35 * h as f32)).min(1.0); // 基线行dy=0,0偏移
        let dy = (seed_rand(seed + 211 + k * 7) - 0.5) * 2.0 * amp * 0.75 * damp * base_damp;
        src_pts.push((px, py));
        dst_pts.push((px + dx, py + dy));
        // 墨压: 中部实(1.0),上下起收行略轻(0.93~0.97)+逐点微差
        let edge = if gy == 0 || gy == g - 1 { 0.045 } else { 0.0 };
        press.push(1.0 - edge - seed_rand(seed + 307 + k * 7) * 0.03);
    }}
    // 密集网格位移平滑两遍(邻域平均),笔画走向连贯不波浪
    if g >= 12 {
        for _ in 0..2 {
            let old = dst_pts.clone();
            for gy in 0..g { for gx in 0..g {
                let idx = gy * g + gx;
                let (mut sx, mut sy, mut cnt) = (0f32, 0f32, 0f32);
                for dy in -1i32..=1 { for dx in -1i32..=1 {
                    let (nx, ny) = (gx as i32 + dx, gy as i32 + dy);
                    if nx >= 0 && ny >= 0 && nx < g as i32 && ny < g as i32 {
                        let q = old[ny as usize * g + nx as usize];
                        sx += q.0; sy += q.1; cnt += 1.0;
                    }
                }}
                dst_pts[idx] = (old[idx].0 * 0.5 + sx / cnt * 0.5,
                                old[idx].1 * 0.5 + sy / cnt * 0.5);
            }}
        }
    }
    // TPS: 以 dst 点为输入、src 坐标为值,解逆映射;压力同解
    let m = n + 3;
    let u = |r2: f32| if r2 < 1e-6 { 0.0 } else { r2 * r2.ln() };
    let mut a = vec![vec![0f32; m]; m];
    for i in 0..n {
        for j in 0..n {
            let dx = dst_pts[i].0 - dst_pts[j].0;
            let dy = dst_pts[i].1 - dst_pts[j].1;
            a[i][j] = u(dx * dx + dy * dy);
        }
        a[i][n] = 1.0; a[i][n + 1] = dst_pts[i].0; a[i][n + 2] = dst_pts[i].1;
        a[n][i] = 1.0; a[n + 1][i] = dst_pts[i].0; a[n + 2][i] = dst_pts[i].1;
    }
    // 高斯消元解 3 组右端(src_x, src_y, press)
    let mut b: Vec<[f32; 3]> = (0..m).map(|i| if i < n {
        [src_pts[i].0, src_pts[i].1, press[i]]
    } else { [0.0; 3] }).collect();
    for col in 0..m {
        let piv = (col..m).max_by(|&r1, &r2|
            a[r1][col].abs().partial_cmp(&a[r2][col].abs()).unwrap())
            .unwrap_or(col);
        if a[piv][col].abs() < 1e-9 { continue; }
        a.swap(col, piv); b.swap(col, piv);
        let d = a[col][col];
        for j in col..m { a[col][j] /= d; }
        for c in 0..3 { b[col][c] /= d; }
        for r in 0..m {
            if r != col && a[r][col].abs() > 1e-9 {
                let f = a[r][col];
                for j in col..m { a[r][j] -= f * a[col][j]; }
                for c in 0..3 { b[r][c] -= f * b[col][c]; }
            }
        }
    }
    let eval = |x: f32, y: f32| -> [f32; 3] {
        let mut out = [b[n][0] + b[n + 1][0] * x + b[n + 2][0] * y,
                       b[n][1] + b[n + 1][1] * x + b[n + 2][1] * y,
                       b[n][2] + b[n + 1][2] * x + b[n + 2][2] * y];
        for i in 0..n {
            let dx = x - dst_pts[i].0;
            let dy = y - dst_pts[i].1;
            let k = u(dx * dx + dy * dy);
            for c in 0..3 { out[c] += b[i][c] * k; }
        }
        out
    };
    let src = alpha.clone();
    let g = |xx: i32, yy: i32| -> f32 {
        if xx < 0 || yy < 0 || xx >= w as i32 || yy >= h as i32 { 0.0 }
        else { src[yy as usize * w + xx as usize] }
    };
    for y in 0..h { for x in 0..w {
        let [sx, sy, p] = eval(x as f32, y as f32);
        let (x0, y0) = (sx.floor() as i32, sy.floor() as i32);
        let (tx, ty) = (sx - x0 as f32, sy - y0 as f32);
        let bilin = g(x0, y0) * (1.0 - tx) * (1.0 - ty)
            + g(x0 + 1, y0) * tx * (1.0 - ty)
            + g(x0, y0 + 1) * (1.0 - tx) * ty
            + g(x0 + 1, y0 + 1) * tx * ty;
        let near = g((sx + 0.5).floor() as i32, (sy + 0.5).floor() as i32);
        // 保芯取大;墨压只轻调,不掏空主体
        alpha[y * w + x] = bilin.max(near * 0.84) * p.clamp(0.92, 1.0);
    }}
}


/// 字体墨高比: 渲染常用字量墨迹高/字号。马善政等手写体墨高只有
/// 字号约0.65,旧口径按0.92算字号,续写字比样本小三成、悬在行带
/// 中间看起来上下偏移。字号必须按实测墨高比换算。
fn font_ink_ratio(font: &FontRef) -> f32 {
    let cell = 100f32;
    let sf = font.as_scaled(PxScale::from(cell));
    let (mut top, mut bot) = (f32::MAX, f32::MIN);
    for ch in "明天项目进度表带上下午三点核对数据".chars() {
        let g = font.glyph_id(ch).with_scale_and_position(
            PxScale::from(cell), ab_glyph::point(0.0, sf.ascent()));
        if let Some(out) = font.outline_glyph(g) {
            let bb = out.px_bounds();
            top = top.min(bb.min.y); bot = bot.max(bb.max.y);
        }
    }
    if bot > top { ((bot - top) / cell).clamp(0.5, 0.98) } else { 0.8 }
}

/// 把手写字写进框选区: 自动字号适配框,逐字抖动/倾斜/墨色,样本字形优先复用。
/// 返回 (复用字数, 总字数)

/// 神经整行生成路(构建42,高级可选默认关):模板行+样本风格行
/// ->combo77/combo74行生成->质量门(Tversky保真+判别器)选最佳,
/// 生成alpha贴基线合成整行。任一步失败返回false,回退逐字路线。
fn neural_line(img: &mut Img, b: BBox, line: &str, baseline: f32,
               size: f32, font: &FontRef, sample: Option<&HandSample>,
               ink: [u8; 3], pen: &str) -> bool {
    use crate::core::engine;
    // 模板行64x256:字体渲染目标文字,横向压进256
    let chars: Vec<char> = line.chars().filter(|c| *c != ' ').collect();
    if chars.is_empty() { return false; }
    // 训练行宽256约容4字,8字挤一行生成必糊;长行按4字分段生成拼接
    if chars.len() > 4 {
        let mut ok = true;
        for (ci, chunk) in chars.chunks(4).enumerate() {
            let sub: String = chunk.iter().collect();
            let mut bb = b;
            bb.x = b.x + (ci as f32 * 4.0 * size * 0.92) as i32;
            bb.w = (4.0 * size * 0.92) as i32 + 8;
            if !neural_line(img, bb, &sub, baseline, size, font,
                            sample, ink, pen) { ok = false; }
        }
        return ok;
    }
    let cell_w = 256.0 / chars.len() as f32;
    let mut template = vec![0f32; 64 * 256];
    for (i, ch) in chars.iter().enumerate() {
        let sf = font.as_scaled(PxScale::from(56.0));
        let gid = font.glyph_id(*ch);
        if gid.0 == 0 { return false; }
        let g = gid.with_scale_and_position(PxScale::from(56.0),
            ab_glyph::point(i as f32 * cell_w + 2.0, sf.ascent() + 4.0));
        if let Some(out) = font.outline_glyph(g) {
            let bb = out.px_bounds();
            out.draw(|gx, gy, cov| {
                let x = bb.min.x as i32 + gx as i32;
                let y = bb.min.y as i32 + gy as i32;
                if x >= 0 && y >= 0 && x < 256 && y < 64 {
                    let idx = y as usize * 256 + x as usize;
                    template[idx] = (template[idx] + cov).min(1.0);
                }
            });
        }
    }
    // 风格行x3:样本原字形拼3行(每行4字),没样本用模板行充当
    let mut style_lines = vec![0f32; 3 * 64 * 256];
    let glyphs: Vec<&(Vec<f32>, usize, usize, f32, f32)> = sample
        .map(|s| s.glyphs.values().take(12).collect())
        .unwrap_or_default();
    if glyphs.len() >= 4 {
        for (i, (src, sw, sh, _, _)) in glyphs.iter().enumerate() {
            let (row, col) = (i / 4, i % 4);
            for y in 0..56 { for x in 0..56 {
                let v = src[(y * sh / 56).min(sh - 1) * sw
                    + (x * sw / 56).min(sw - 1)];
                style_lines[row * 64 * 256 + (y + 4) * 256 + col * 64 + x + 4] = v;
            }}
        }
    } else {
        for r in 0..3 {
            style_lines[r * 64 * 256..(r + 1) * 64 * 256]
                .copy_from_slice(&template);
        }
    }
    // 笔型嵌入只有3类(0..2),gel等默认归2,越界会Gather报错回退
    let pen_id: i64 = match pen { "fountain" => 0, "brush" => 1, _ => 2 };
    let mut best: Option<(f32, Vec<f32>)> = None;
    for (enc, gen, dis) in [
        ("combo77_style_encoder48.onnx", "combo77_generator.onnx",
         "combo77_discriminator.onnx"),
        ("combo74_style_encoder.onnx", "combo74_generator.onnx",
         "combo74_discriminator.onnx")] {
        let sv = match engine::style_encode(enc, &style_lines) { Ok((v,_)) => v, Err(e) => { eprintln!("linegen enc {enc}: {e}"); continue } };
        let alpha = match engine::generate_line(gen, &template, &sv, pen_id) {
            Ok(a) => a, Err(e) => { eprintln!("linegen gen {gen}: {e}"); continue } };
        let fidelity = engine::tversky(&alpha, &template);
        eprintln!("linegen {gen} fidelity={fidelity:.3}");
        if fidelity < 0.30 { continue; } // 毁字弃用
        let real = engine::discriminate(dis, &alpha)
            .map(|l| 1.0 / (1.0 + (-l).exp())).unwrap_or(0.5);
        let score = fidelity + 0.35 * real;
        if best.as_ref().map_or(true, |(bs, _)| score > *bs) {
            best = Some((score, alpha));
        }
    }
    let Some((_, alpha)) = best else { return false };
    // 合成:64x256 -> 行宽x字高,墨迹底贴基线
    let line_w = (chars.len() as f32 * size * 0.92).min(b.w as f32 * 0.96);
    let line_h = size * 1.12;
    let x0 = b.x as f32 + size * 0.10;
    let y0 = baseline - line_h * 0.88;
    for iy in 0..line_h as i32 { for ix in 0..line_w as i32 {
        let sx = ix as f32 / line_w * 255.0;
        let sy = iy as f32 / line_h * 63.0;
        let a = ((alpha[sy as usize * 256 + sx as usize] - 0.22) / 0.78).clamp(0.0, 1.0);
        if a < 0.03 { continue; }
        let (px, py) = (x0 as i32 + ix, y0 as i32 + iy);
        if px < b.x || px >= b.x + b.w || py < b.y || py >= b.y + b.h
            || px < 0 || py < 0
            || px >= img.width() as i32 || py >= img.height() as i32 {
            continue;
        }
        let p = img.get_pixel_mut(px as u32, py as u32);
        for c in 0..3 {
            p[c] = (p[c] as f32 * (1.0 - a) + ink[c] as f32 * a) as u8;
        }
    }}
    true
}

pub fn write_handwriting(img: &mut Img, b: BBox, text: &str, style: &str,
                         sample: Option<&HandSample>, pen: &str, drift: f32,
                         ink_override: Option<[u8; 3]>, snap: bool,
                         line_gen: bool)
                         -> Result<(usize, usize, f32, f32), String> {
    // 自动样式: 学过样本就用与样本最像的字体写新字
    let style = if style == "auto" || style.is_empty() {
        sample.map(|s| s.style.as_str()).unwrap_or("maoken")
    } else { style };
    let font_data = hand_font(style).ok_or("手写字体文件缺失")?;
    let face_idx = if style == "kai" && font_data.len() > 4
        && &font_data[0..4] == b"ttcf" { 2 } else { 0 };
    let font = FontRef::try_from_slice_and_index(&font_data, face_idx)
        .map_err(|e| format!("手写字体解析失败: {e:?}"))?;
    let ink_ratio = font_ink_ratio(&font);
    let ink = ink_override.or_else(|| sample.map(|s| s.ink)).unwrap_or(match pen {
        "fountain" => [24, 28, 58], "ballpoint" => [42, 58, 128],
        "brush" => [18, 16, 14], "water" => [30, 60, 110],
        _ => [32, 32, 40],
    });
    let slant = sample.map(|s| s.slant_deg).unwrap_or(2.0);
    // 英文字体写中文/生僻字缺字时回退马善政,不出豆腐块
    let fallback_data = hand_font("maoken").unwrap_or_default();
    let fallback = FontRef::try_from_slice(&fallback_data).ok();
    // 默认开箱好用 = 同一字号、同一基线: 逐字大小/旋转/间距抖动
    // 全部关掉,只保留墨色浓淡和统一倾斜,免得看起来大小不一、
    // 不在一条线上。样本测得的 size_cv/wobble 只作参考不自动启用;
    // 用户在高级设置手动开漂移(drift>0)才按量放开随手写抖动。
    let size_cv = sample.map(|s| s.size_cv).unwrap_or(0.17);
    let spacing = sample.map(|s| s.spacing).unwrap_or(0.86);
    let spacing_factor = if sample.is_some() {
        (spacing / 1.02).clamp(0.72, 1.20)
    } else { (spacing / 0.85).clamp(0.68, 1.25) };
    let aspect = sample.map(|s| s.aspect).unwrap_or(0.80);
    let wobble = drift.clamp(0.0, 0.22);
    // 抖动总闸: drift=0 时恒 0(严格对齐),drift 越大抖动越明显
    let messy = (wobble * 4.0).clamp(0.0, 1.0);
    let lines_in: Vec<&str> = text.lines().collect();
    if lines_in.is_empty() || b.w < 20 || b.h < 20 {
        return Err("先框选区域并输入文字".into());
    }
    // 先检测框内横线(蓝灰长线): 有横线时字号必须贴合行距,
    // 以前字号只按框高放大(比行距还大),字顶被切、基线乱贴。
    // 基线模型(Noah令专门做): 识别模板横线/方框格线/斜线,
    // 框选区有横线新文字自动吸附横线0偏移。线像素=蓝灰线或
    // 灰线(排除黑墨字);斜线角度用投影峰值搜索(-6..6度),
    // 基线随x按角度走;只有一条线时行距按样本/字号推算。
    let (ruled, ruled_angle) = if snap {
        let (x0, x1) = (b.x.max(0), (b.x + b.w).min(img.width() as i32));
        let (y0, y1) = (b.y.max(0), (b.y + b.h).min(img.height() as i32));
        let is_line = |x: i32, y: i32| -> bool {
            let p = img.get_pixel(x as u32, y as u32);
            let (r, g, bl) = (p[0] as i32, p[1] as i32, p[2] as i32);
            let lum = (r + g + bl) / 3;
            let sat = r.max(g).max(bl) - r.min(g).min(bl);
            (bl - r > 8 && bl > 130) || (lum > 80 && lum < 215 && sat < 30)
        };
        // 角度搜索: 剪切后行投影越集中峰值越高
        let mut best = (0f32, 0f64);
        for ai in -6..=6 {
            let ang = ai as f32;
            let tan = ang.to_radians().tan();
            let mut rows = vec![0usize; (y1 - y0 + 64) as usize];
            for y in y0..y1 { for x in (x0..x1).step_by(3) {
                if is_line(x, y) {
                    let yy = (y - y0) as f32 - tan * (x - x0) as f32 + 32.0;
                    if yy >= 0.0 && (yy as usize) < rows.len() {
                        rows[yy as usize] += 1;
                    }
                }
            }}
            let score: f64 = rows.iter().map(|&c| (c as f64).powi(2)).sum();
            if score > best.1 { best = (ang, score); }
        }
        let ang = best.0;
        let tan = ang.to_radians().tan();
        let mut rows = vec![0usize; (y1 - y0 + 64) as usize];
        for y in y0..y1 { for x in (x0..x1).step_by(3) {
            if is_line(x, y) {
                let yy = (y - y0) as f32 - tan * (x - x0) as f32 + 32.0;
                if yy >= 0.0 && (yy as usize) < rows.len() {
                    rows[yy as usize] += 1;
                }
            }
        }}
        let need = ((x1 - x0) as usize / 3) * 30 / 100; // 斜线投影摊到2行,门槛30%
        let mut out: Vec<f32> = Vec::new();
        for (i, &c) in rows.iter().enumerate() {
            if c > need {
                let ly = y0 as f32 + i as f32 - 32.0;
                if out.last().map_or(true, |l: &f32| ly - l > 6.0) {
                    out.push(ly);
                }
            }
        }
        (out, ang)
    } else { (Vec::new(), 0.0) };
    // 基线模型76兜底(构建41):规则检测没找到横线时,神经模型
    // 识别模板类型/角度/行剖面,剖面峰值合成吸附基线。
    let (ruled, ruled_angle) = if snap && ruled.is_empty() {
        let (x0, x1) = (b.x.max(0), (b.x + b.w).min(img.width() as i32));
        let (y0, y1) = (b.y.max(0), (b.y + b.h).min(img.height() as i32));
        let (bw, bh) = ((x1 - x0).max(1) as usize, (y1 - y0).max(1) as usize);
        let mut alpha = vec![0f32; bw * bh];
        for y in 0..bh { for x in 0..bw {
            let p = img.get_pixel((x0 + x as i32) as u32, (y0 + y as i32) as u32);
            let lum = (p[0] as f32 + p[1] as f32 + p[2] as f32) / 765.0;
            alpha[y * bw + x] = (1.0 - lum).clamp(0.0, 1.0);
        }}
        match crate::core::engine::baseline_detect(&alpha, bw, bh) {
            Ok((kind, ang, _sp, _off, prof)) if kind != 3 => {
                let peak = prof.iter().cloned().fold(0f32, f32::max);
                let mut lines: Vec<f32> = Vec::new();
                for (i, &v) in prof.iter().enumerate() {
                    if v > peak * 0.55 && (i == 0 || prof[i - 1] <= v)
                        && (i + 1 >= prof.len() || prof[i + 1] <= v) {
                        let ly = y0 as f32 + (i as f32 + 0.5) / 96.0 * bh as f32;
                        if lines.last().map_or(true, |l: &f32| ly - l > 18.0) {
                            lines.push(ly);
                        }
                    }
                }
                if lines.len() >= 2 { (lines, ang) } else { (ruled, ruled_angle) }
            }
            _ => (ruled, ruled_angle),
        }
    } else { (ruled, ruled_angle) };
    // 横线行距(中位差);只有一条线时无行距概念
    let ruled_gap: Option<f32> = if ruled.len() == 1 {
        // 一条横线: 行距按样本学到的推算,后续行等距吸附
        sample.filter(|s| s.line_pitch_px > 24.0)
            .map(|s| s.line_pitch_px * if s.src_w > 0.0 {
                (img.width() as f32 / s.src_w).clamp(0.45, 1.6)
            } else { 1.0 })
    } else if ruled.len() >= 2 {
        let mut diffs: Vec<f32> = ruled.windows(2).map(|w| w[1] - w[0]).collect();
        diffs.sort_by(|a, c| a.partial_cmp(c).unwrap());
        let g = diffs[diffs.len() / 2];
        if g >= 24.0 { Some(g) } else { None }
    } else { None };
    let wrap_at = |size: f32| -> Vec<String> {
        let sf = font.as_scaled(PxScale::from(size));
        let mut wrapped: Vec<String> = Vec::new();
        for line in &lines_in {
            let mut cur = String::new(); let mut cur_w = 0f32;
            for ch in line.chars() {
                let adv = if ch == ' ' { size * 0.5 }
                    else { sf.h_advance(font.glyph_id(ch)) };
                if cur_w + adv * spacing_factor > b.w as f32 * 0.96 && !cur.is_empty() {
                    wrapped.push(cur.clone()); cur.clear(); cur_w = 0.0;
                }
                cur.push(ch); cur_w += adv * spacing_factor;
            }
            wrapped.push(cur);
        }
        wrapped
    };
    // 字号适配: 有横线先按行距定字号(字高约行距八成,基线逐行
    // 落在横线上);横线行数装不下才退回按框高自由排版。
    let mut chosen: Option<(f32, Vec<String>, Vec<f32>)> = None;
    if let Some(gap) = ruled_gap {
        let cap = (gap * 0.82 / ink_ratio).min(190.0); // 墨高=行距八成,字填满行带不悬空
        for size10 in (140..=(cap * 10.0) as i32).rev().step_by(10) {
            let size = size10 as f32 / 10.0;
            let wrapped = wrap_at(size);
            // 首行基线: 第一条能容下字高(字顶不越框)的横线
            let first = ruled.iter().position(|&ly| ly - size * ink_ratio >= b.y as f32);
            if let Some(fi) = first {
                if fi + wrapped.len() <= ruled.len() || ruled.len() == 1 {
                    let bases: Vec<f32> = (0..wrapped.len())
                        .map(|li| if fi + li < ruled.len() {
                            ruled[fi + li]
                        } else { ruled[fi] + (li as f32) * gap })
                        .collect();
                    chosen = Some((size, wrapped, bases));
                    break;
                }
            }
        }
    }
    // 构建36按学到的大小落字: 学过样本先试样本字号(复用字形墨高
    // =字号x0.92,故字号=学到字高/0.92)与样本行距,框装得下就用,
    // 装不下才缩小适配框。没学样本保持旧的按框适配。
    let pitch_ratio = sample.map(|s| s.line_pitch_ratio)
        .filter(|r| *r > 0.0).unwrap_or(1.45).clamp(1.2, 2.1);
    if chosen.is_none() {
        if let Some(sm) = sample.filter(|s| s.char_h_px >= 12.0) {
            // 尺度换算: 样本图与目标画布宽不同时按宽比换算字号,
            // 否则大图样本学到的字号搬到小画布视觉放大一截
            // (构建38自评: 1921宽样本->1240画布续写大1.55倍)。
            // 同图续写宽比=1不影响。
            let scale_k = if sm.src_w > 0.0 {
                (img.width() as f32 / sm.src_w).clamp(0.45, 1.6)
            } else { 1.0 };
            let size = (sm.char_h_px * scale_k / ink_ratio).clamp(12.0, 190.0); // 按实测墨高比,续写墨高=样本字高
            let wrapped = wrap_at(size);
            let need = (wrapped.len() as f32 - 1.0) * size * pitch_ratio
                + size * 1.15;
            if need <= b.h as f32 {
                // 行距直接用学到的行距按尺度换算,不用字号x比例
                // (字号口径与字高口径差会把行距撑大)
                let pitch = if sm.line_pitch_px > 0.0 {
                    sm.line_pitch_px * scale_k
                } else { size * pitch_ratio };
                let bases: Vec<f32> = (0..wrapped.len())
                    .map(|li| b.y as f32 + li as f32 * pitch
                        + size * 1.02)
                    .collect();
                chosen = Some((size, wrapped, bases));
            }
        }
    }
    if chosen.is_none() {
        for size10 in (140..=1600).rev().step_by(20) {
            let size = size10 as f32 / 10.0;
            let wrapped = wrap_at(size);
            if wrapped.len() as f32 * size * pitch_ratio <= b.h as f32 {
                let bases: Vec<f32> = (0..wrapped.len())
                    .map(|li| b.y as f32 + li as f32 * size * pitch_ratio
                        + size * 1.02)
                    .collect();
                chosen = Some((size, wrapped, bases));
                break;
            }
        }
    }
    let (size, wrapped, baselines) =
        chosen.ok_or("框太小，放大框选区或减少文字")?;
    let snapped = ruled_gap.is_some() && !ruled.is_empty();
    let (mut reused, mut total) = (0usize, 0usize);
    for (li, line) in wrapped.iter().enumerate() {
        // 神经整行生成可选路:成功整行落墨跳过逐字,失败回退逐字
        if line_gen && neural_line(img, b, line, baselines[li], size,
                                   &font, sample, ink, pen) {
            total += line.chars().filter(|c| *c != ' ').count();
            continue;
        }
        let line_seed = 9000 + li as u64 * 77;
        // 行首位置默认固定,开漂移才随机缩进
        let mut caret = b.x as f32 + size * (0.10 + seed_rand(line_seed) * 0.30 * messy);
        let baseline0 = baselines[li];
        let slope_tan = ruled_angle.to_radians().tan();
        // 整行越写越斜也算基线漂移: 默认零,手动开漂移才按量给
        let line_slope = (seed_rand(line_seed + 3) - 0.5) * size * wobble * 0.20;
        for (ci, ch) in line.chars().enumerate() {
            if ch == ' ' { caret += size * 0.5; continue; }
            total += 1;
            let seed = (ch as u64) * 131 + (li * 1000 + ci) as u64;
            // 字号一致: 默认 jscale 恒 1、宽窄恒定;开漂移才大小不一
            // 构建37: 学过样本时逐字大小带±1.5%本人式不齐(构建38调小漂移)(基线锚点
            // 不动,不破坏贴线);没样本保持严格同字号
            let jscale = 1.0 + (seed_rand(seed) + seed_rand(seed + 5) - 1.0)
                * size_cv * 1.05 * messy
                + if sample.is_some() {
                    (seed_rand(seed + 51) - 0.5) * 0.03
                  } else { 0.0 };
            // 复用原字形已带本人宽窄,不再二次压窄;字体字才按样本宽高比调
            let xscale = (aspect / 0.86).clamp(0.68, 1.05)
                * (1.0 + (seed_rand(seed + 9) - 0.5) * 0.20 * messy);
            // 默认 wobble=0 时 jbase 恒 0(贴线/无横线都齐平);
            // 手动开漂移后贴横线只小漂(字底不离线),无横线才大漂
            let jbase = if snapped {
                (seed_rand(seed + 7) - 0.5) * size * wobble * 0.7
            } else {
                (seed_rand(seed + 7) - 0.5) * size * wobble * 2.0
                    + (ci as f32 * 0.55 + li as f32 * 1.7).sin() * size * wobble * 0.5
                    + line_slope * ci as f32
            };
            // 构建37: 学过样本逐字微旋转±0.63度(构建38调小漂移)(行草字字姿态不一,
            // 基线锚点不动);没样本默认不旋转
            let jrot = (seed_rand(seed + 13) - 0.5) * 0.14 * messy
                + if sample.is_some() && messy > 0.0 {
                    (seed_rand(seed + 53) - 0.5) * 0.022
                  } else { 0.0 }; // 默认0偏移: 微旋转也关,高级开漂移才有
            // 墨色浓淡: 学过样本用样本芯色,浓淡收窄不发灰
            let jink = if sample.is_some() {
                0.94 + seed_rand(seed + 21) * 0.05
            } else { 0.90 + seed_rand(seed + 21) * 0.10 };
            let cell = size * jscale;
            // 字形 alpha: 样本复用优先,否则手写字体渲染
            let mut is_reused = false;
            // 基线锚点(alpha 坐标系): 字体字用字体自身基线(ascent 处),
            // 全行同一基线;以前按每字墨迹最下行对齐,字形设计高低
            // 不同反而把整行弄得上下不齐。样本复用字无字体基线,
            // 用字形底边作锚。
            let mut anchor_y = cell; // 复用字默认底边,下面按 gh 修正
            let mut reuse_boff = 0f32;
            let (mut alpha, gw, gh) = if let Some(g) = sample.and_then(|s| s.glyphs.get(&ch)) {
                is_reused = true;
                reused += 1;
                let (src, sw, sh, hfrac, boff) = g;
                reuse_boff = *boff;
                // 原字形按墨高占比缩放: 小字不拉满、大字不压扁
                // 构建35逐次微变: 同一字每次出现宽度带±1.2%确定性
                // 变化(真人重写同一字不会逐像素复制),字高/基线不动
                let th = ((cell * 0.92 * hfrac) as usize).max(4);
                let wvar = 1.0 + (seed_rand(seed + 43) - 0.5) * 0.012;
                let tw = ((th as f32 * *sw as f32 / *sh as f32 * wvar) as usize).max(1);
                let mut a = vec![0f32; tw * th];
                for yy in 0..th { for xx in 0..tw {
                    a[yy * tw + xx] = src[(yy * sh / th) * sw + (xx * sw / tw)];
                }}
                (a, tw, th)
            } else {
                let use_fb = font.glyph_id(ch).0 == 0 && fallback.is_some();
                let fnt = if use_fb { fallback.as_ref().unwrap() } else { &font };
                let sf = fnt.as_scaled(PxScale::from(cell));
                anchor_y = sf.ascent() + 14.0;
                let gid = fnt.glyph_id(ch);
                let adv = sf.h_advance(gid);
                let gw = adv.ceil() as usize + 4;
                let gh = (sf.ascent() - sf.descent()).ceil() as usize + 28;
                let mut a = vec![0f32; gw * gh];
                let g = gid.with_scale_and_position(PxScale::from(cell),
                    ab_glyph::point(2.0, sf.ascent() + 14.0));
                if let Some(out) = fnt.outline_glyph(g) {
                    let bb = out.px_bounds();
                    out.draw(|gx, gy, cov| {
                        let x = bb.min.x as i32 + gx as i32;
                        let y = bb.min.y as i32 + gy as i32;
                        if x >= 0 && y >= 0 && (x as usize) < gw && (y as usize) < gh {
                            let i = y as usize * gw + x as usize;
                            a[i] = (a[i] + cov).min(1.0);
                        }
                    });
                }
                (a, gw, gh)
            };
            if is_reused {
                // 原字形提浓保细笔画: 照片 alpha 偏淡,不提浓会碎成断笔
                // 构建35下笔轻重逐次变化: gamma 0.88-1.12 按出现
                // 位置确定性取值,同一字重现笔画浓淡不同像真人重写,
                // 不动字号/基线/对位
                let gamma = 0.88 + seed_rand(seed + 41) * 0.24;
                for a in alpha.iter_mut() {
                    *a = (*a * 1.6).powf(0.75 * gamma).clamp(0.0, 1.0);
                }
            } else {
                pen_transform(&mut alpha, gw, gh, pen, cell, seed);
                // 个人部件库偏旁拼接: 新字没学过但偏旁在库里有原字形,
                // 左部件换成本人写法,接缝羽化融合不留硬边
                if let Some(sm) = sample {
                    let radical = match ch {
                        '明'|'时'|'昨'|'晚'|'晴'|'睛' => Some('日'),
                        '把'|'打'|'找'|'据'|'提'|'推' => Some('手'),
                        '核'|'树'|'林'|'根'|'检'|'校' => Some('木'),
                        '请'|'说'|'话'|'认'|'识'|'记' => Some('言'),
                        '们'|'你'|'他'|'住'|'作'|'位' => Some('人'),
                        '河'|'海'|'清'|'活'|'流'|'深' => Some('水'),
                        '地'|'场'|'城'|'坏'|'坐'|'块' => Some('土'),
                        '她'|'好'|'妈'|'妹'|'姐'|'始' => Some('女'),
                        '吃'|'喝'|'叫'|'听'|'吗'|'呢' => Some('口'),
                        '想'|'思'|'念'|'忘'|'忙'|'快' => Some('心'),
                        _ => None,
                    };
                    if let Some(rad) = radical {
                        if let Some((src, sw, sh, _, _)) = sm.glyphs.get(&rad) {
                            let split = (gw as f32 * 0.38) as usize;
                            for y in 0..gh { for x in 0..split.min(gw) {
                                let sx = x * sw / gw.max(1);
                                let sy = y * sh / gh.max(1);
                                let v = src[sy.min(sh - 1) * sw + sx.min(sw - 1)];
                                // 羽化: 越靠接缝越淡出,边缘融合
                                let t = x as f32 / split.max(1) as f32;
                                let wgt = if t < 0.7 { 0.85 }
                                          else { 0.85 * (1.0 - (t - 0.7) / 0.3) };
                                let i = y * gw + x;
                                alpha[i] = (alpha[i] * (1.0 - wgt)
                                    + v.powf(0.75) * wgt).clamp(0.0, 1.0);
                            }}
                        }
                    }
                }
            }
            if let Some(sm) = sample.filter(|_| !is_reused) {
                // 构建37笔画粗细对齐样本: 量字体字笔画宽,与样本
                // 目标笔画宽比,粗了腐蚀收细、细了提浓。旧gamma
                // 只调浓淡不改粗细,工整字体粗笔画原样留下。
                let mut runs: Vec<usize> = Vec::new();
                for y in 0..gh {
                    let mut run = 0usize;
                    for x in 0..gw {
                        if alpha[y * gw + x] > 0.5 { run += 1; }
                        else { if run > 0 && run < 24 { runs.push(run); } run = 0; }
                    }
                }
                runs.sort_unstable();
                let font_stroke = if runs.is_empty() { cell * 0.08 }
                    else { runs[runs.len() / 2] as f32 };
                let target_stroke = (sm.stroke_ratio * cell).max(1.2);
                if font_stroke > target_stroke * 1.8 && cell >= 40.0 && gw > 8 && gh > 8 {
                    // 腐蚀一圈收细(取邻域最小)
                    let src = alpha.clone();
                    for y in 0..gh { for x in 0..gw {
                        let mut m = 1f32;
                        for dy in -1i32..=1 { for dx in -1i32..=1 {
                            let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                            if nx >= 0 && ny >= 0 && nx < gw as i32 && ny < gh as i32 {
                                m = m.min(src[ny as usize * gw + nx as usize]);
                            }
                        }}
                        // 软腐蚀: 收边缘不掏芯,细笔也不能细到断墨
                        let a0 = src[y * gw + x];
                        // 保芯下限:横画等细笔画不被腐蚀吃掉毁字
                        alpha[y * gw + x] = ((m - 0.08) / 0.62)
                            .clamp(0.0, 1.0).powf(0.7).max(a0 * 0.5);
                    }}
                }
                // 提浓保黑墨: 字体alpha边缘灰多,不提浓续写发灰
                for a in alpha.iter_mut() { *a = a.powf(0.72).clamp(0.0, 1.0); }
                // 新老共同生成逐字质量门: 16x16密集网格与旧6x6
                // 各变形一份,按墨量/覆盖率离变形前多近选最佳;
                // 变形把笔画摊薄或堆墨的那份落选。原字形复用
                // 路径在上面已分流,不进此门。
                // Tversky 指数(Gemini意见): 变形后与变形前墨迹重叠,
                // 丢笔画(FN)罚重于多墨(FP),防变形把笔画摊没
                // 多模型交叉引擎(构建40):统一调度选路融合回退
                use crate::core::engine::{Candidate, Route};
                let orig = alpha.clone();
                let mut a_new = alpha.clone();
                tps_warp(&mut a_new, gw, gh, cell, seed, 16, anchor_y);
                let mut a_old = alpha.clone();
                tps_warp(&mut a_old, gw, gh, cell, seed, 6, anchor_y);
                // MOTYPE_WARP=old/new 仅供样片对比,正常运行逐字选最佳
                alpha = match std::env::var("MOTYPE_WARP").as_deref() {
                    Ok("old") => a_old,
                    Ok("new") => a_new,
                    _ => {
                        let mut cands = vec![
                            Candidate { route: Route::Grid16, alpha: a_new },
                            Candidate { route: Route::Grid6, alpha: a_old },
                        ];
                        // 神经路线:权重到位才跑,失败回退不冒充
                        if crate::core::engine::neural_available() {
                            let sv = sample.map(style_vector)
                                .unwrap_or([slant, 0.05, spacing, aspect, size_cv]);
                            if let Ok(na) = crate::core::engine::neural_warp(
                                &orig, gw, gh, sv, "auto") {
                                // 神经候选先过保真门:与原字形重叠太低
                                // 说明变形毁字,直接弃用回退网格路线
                                if crate::core::engine::tversky(&na, &orig) > 0.78 {
                                    cands.push(Candidate { route: Route::Neural, alpha: na });
                                }
                            }
                        }
                        crate::core::engine::pick_best(cands, &orig,
                            |a| {
                                let r = realness(a, gw, gh);
                                // combo77判别器真人分融合(构建41)
                                match crate::core::engine::neural_realness(a, gw, gh) {
                                    Some(n) => 0.6 * r + 0.4 * n,
                                    None => r,
                                }
                            })
                            .map(|(_, a, _)| a).unwrap_or(orig)
                    }
                };
            }
            // 落墨实心化(构建38墨色修复): 前面腐蚀/形变/插值层层
            // 摊薄 alpha,笔画芯只剩 0.5 上下,合成后灰度中位 72
            // (样本 36)像笔没墨。主体 alpha>=0.35 推向实黑,
            // 边缘低 alpha 只轻提保留抗锯齿,深浅差留给边缘。
            for a in alpha.iter_mut() {
                *a = if *a <= 0.02 { *a }
                     else if *a < 0.25 { (*a * 1.25).min(0.35) }
                     else { 0.45 + 0.55 * ((*a - 0.25) / 0.75).powf(0.8) }
                     .clamp(0.0, 1.0);
            }
            // 笔墨物理: 钢笔/毛笔墨会洇开一点,中性笔/圆珠笔不洇
            if matches!(pen, "fountain" | "brush" | "water") && gw > 4 && gh > 4 {
                let src = alpha.clone();
                let bleed = if pen == "brush" { 0.22 } else { 0.13 };
                for y in 0..gh { for x in 0..gw {
                    let mut sum = 0f32; let mut cnt = 0f32;
                    for dy in -1i32..=1 { for dx in -1i32..=1 {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx >= 0 && ny >= 0 && nx < gw as i32 && ny < gh as i32 {
                            sum += src[ny as usize * gw + nx as usize]; cnt += 1.0;
                        }
                    }}
                    let i = y * gw + x;
                    alpha[i] = (src[i] * (1.0 - bleed) + sum / cnt * bleed)
                        .clamp(0.0, 1.0);
                }}
            }
            if is_reused { anchor_y = gh as f32 - 1.0 + reuse_boff * size * messy; } // 默认字底精确贴基线0偏移 // 字底悬回原行高度,不沉底
            // 基线对齐: 字体基线落到行基线(横线)上,全行同一水平线;
            // 上下漂移只由 jbase 给(默认 0)。
            // 合成: 旋转+倾斜剪切+墨色,alpha混合(纸纹透出)
            let (cx, cy) = (gw as f32 / 2.0, gh as f32 / 2.0);
            let (sin_r, cos_r) = (jrot.sin(), jrot.cos());
            // 复用原字形本身已带本人倾斜,再剪切就斜过头;只给
            // 字体新字加样本倾斜
            // 字体字形本身横平竖直,样本倾斜测量偏保守(横画主导
            // 投影),迁移时放大1.8倍封顶10度才看得出右斜
            let shear = if is_reused { 0.0 }
                        else { (slant * 1.8).clamp(-10.0, 10.0).to_radians().tan() };
            let adv = {
                let sf = font.as_scaled(PxScale::from(size));
                sf.h_advance(font.glyph_id(ch))
            };
            // 构建35逆映射双线性合成: 旧正向逐像素投射在倾斜剪切/
            // 横向缩放下留斜纹空洞,笔画里一格一格像机器印的。
            // 改逐输出像素反算源坐标双线性采样,笔画实心连续。
            {
                let xs = if is_reused { 1.0 } else { xscale };
                // 绕基线锚点旋转/剪切: 锚点恒落 baseline+jbase,
                // 默认 jbase=0 即0偏移,旋转不把字底甩离横线
                let ox = caret + cx;
                let oy = baseline0 + slope_tan * (caret - b.x as f32) + jbase; // 吸附斜横线0偏移
                let ext_x = gw as f32 * xs.max(1.0) + gh as f32 * shear.abs() + 4.0;
                let ext_y = gh as f32 + gw as f32 * sin_r.abs() + 4.0;
                let x_lo = (ox - ext_x / 2.0).floor() as i32;
                let x_hi = (ox + ext_x / 2.0).ceil() as i32;
                let y_lo = (oy - ext_y / 2.0).floor() as i32;
                let y_hi = (oy + ext_y / 2.0).ceil() as i32;
                for iy in y_lo..=y_hi { for ix in x_lo..=x_hi {
                    if ix < b.x || ix >= b.x + b.w || iy < b.y || iy >= b.y + b.h
                        || ix < 0 || iy < 0
                        || ix >= img.width() as i32 || iy >= img.height() as i32 {
                        continue;
                    }
                    let rx = ix as f32 - ox;
                    let ry = iy as f32 - oy;
                    // 正向: rx=xs*(dx*cos-dy*sin)-shear*dy, ry=dx*sin+dy*cos
                    let u = (rx + shear * ry * cos_r) / (xs + shear * sin_r);
                    let dx = u * cos_r + ry * sin_r;
                    let dy = -u * sin_r + ry * cos_r;
                    let sx = dx + cx;
                    let sy = dy + anchor_y;
                    if sx < -1.0 || sy < -1.0
                        || sx > gw as f32 || sy > gh as f32 { continue; }
                    let (x0, y0) = (sx.floor() as i32, sy.floor() as i32);
                    let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
                    let sample_a = |xx: i32, yy: i32| -> f32 {
                        if xx < 0 || yy < 0 || xx >= gw as i32 || yy >= gh as i32 {
                            0.0
                        } else { alpha[yy as usize * gw + xx as usize] }
                    };
                    let bilin = sample_a(x0, y0) * (1.0 - fx) * (1.0 - fy)
                        + sample_a(x0 + 1, y0) * fx * (1.0 - fy)
                        + sample_a(x0, y0 + 1) * (1.0 - fx) * fy
                        + sample_a(x0 + 1, y0 + 1) * fx * fy;
                    // 合成插值再摊薄一层: 与最近邻取大,芯部实心落墨
                    let near = sample_a((sx + 0.5).floor() as i32,
                                        (sy + 0.5).floor() as i32);
                    let a = bilin.max(near * 0.85) * jink;
                    if a < 0.02 { continue; }
                    let p = img.get_pixel_mut(ix as u32, iy as u32);
                    for c in 0..3 {
                        p[c] = (p[c] as f32 * (1.0 - a) + ink[c] as f32 * a) as u8;
                    }
                }}
            }
            let punct = "，。、；：！？,.!?;:·…—「」『』《》()（）".contains(ch);
            let gap_jitter = if sample.is_some() && messy == 0.0 {
                (seed_rand(seed + 31) - 0.5) * 0.04
            } else { (seed_rand(seed + 31) - 0.5) * 0.26 * messy };
            let adv_eff = if is_reused {
                (adv * spacing_factor).max(gw as f32 + size * 0.06)
            } else { adv * spacing_factor };
            // 连笔默认关(Noah 2026-12-29定: 学不会不强求)。
            // 旧逻辑学过样本就自动连,字距紧时连接线两端几乎
            // 重合(x0按字宽0.88、x1按压缩后字距),28次盖章
            // 叠成字间小墨点(把·项目/三·点)。只有用户在高级
            // 设置手动开大漂移(messy>0.3)才连,且线太短不画。
            let next_ch = line.chars().nth(ci + 1);
            let want_conn = ci + 1 < line.chars().count() && !punct
                && next_ch.map_or(false, |c| c != ' '
                    && !"，。、；：！？".contains(c))
                && matches!(pen, "gel" | "fountain" | "brush" | "")
                && messy > 0.3;
            if want_conn {
                let x0 = caret + gw as f32 * 0.88;
                let y0 = baseline0 + jbase - size * 0.30;
                let x1 = caret + adv_eff * (1.0 + gap_jitter) + size * 0.10;
                let y1 = baseline0 - size * 0.42;
                // 线长不足字号15%不画: 短线盖章叠加=墨点
                if x1 - x0 >= size * 0.15 && x1 - x0 < size * 0.55 {
                    let steps = ((x1 - x0) as usize).clamp(4, 28);
                    for t in 0..steps {
                        let f = t as f32 / (steps - 1).max(1) as f32;
                        let lx = x0 + (x1 - x0) * f;
                        let ly = y0 + (y1 - y0) * f
                            - (f * std::f32::consts::PI).sin() * size * 0.045;
                        for dy in -1..=1 { for dx in -1..=1 {
                            let (ix, iy) = (lx as i32 + dx, ly as i32 + dy);
                            if ix >= b.x && ix < b.x + b.w
                                && iy >= b.y && iy < b.y + b.h
                                && ix >= 0 && iy >= 0
                                && ix < img.width() as i32
                                && iy < img.height() as i32 {
                                let a = 0.18 * (1.0 - f * 0.35)
                                    * (1.0 - (dx * dx + dy * dy) as f32 * 0.35);
                                let p = img.get_pixel_mut(ix as u32, iy as u32);
                                for c in 0..3 {
                                    p[c] = (p[c] as f32 * (1.0 - a)
                                        + ink[c] as f32 * a) as u8;
                                }
                            }
                        }}
                    }
                }
            }
            caret += adv_eff
                * (1.0 + gap_jitter)
                * if punct { 0.62 } else { 1.0 }; // 默认字距均匀,标点挤一点
        }
    }
    let pitch_used = if baselines.len() >= 2 {
        baselines[1] - baselines[0]
    } else { size * pitch_ratio };
    Ok((reused, total, size, pitch_used))
}
