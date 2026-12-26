//! 自动 OCR 识别原文字: PP-OCRv4 mobile rec (PaddleOCR, Apache-2.0,
//! 见 vendor/models/LICENSE-PPOCR.txt) 10,857,958 字节 ONNX。
//! 框选后沿文字边缘逐像素识别: 色号差投影 alpha 分割笔画 ->
//! 主行带 -> 列投影谷底吸附切字格 -> 逐字 + 整行多变体
//! (原图/alpha归一黑字白底/暗底反色) 批量推理投票 ->
//! 置信度与字格数对齐校验,低置信提示确认不硬改。
//! ONNX Runtime DirectML 优先 -> CUDA -> CPU,error_on_failure 真检测;
//! 模型 11MB,2GB 显存/4GB 内存门槛内。无模型时回退系统 tesseract。
use crate::core::{analyze, px, snap_ink, BBox, Img};
use ort::execution_providers::{CUDAExecutionProvider, DirectMLExecutionProvider};
use ort::session::Session;
use ort::value::Tensor;
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Debug, Clone)]
pub struct OcrChar { pub text: String, pub conf: f32, pub cell: BBox }
#[derive(Debug, Clone)]
pub struct OcrLine {
    pub text: String, pub conf: f32, pub chars: Vec<OcrChar>,
    pub backend: String, pub note: String,
}

static SESSION: Mutex<Option<(String, Session, Vec<char>)>> = Mutex::new(None);
static LAST: Mutex<String> = Mutex::new(String::new());

fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(d) = std::env::var("SCANTEXT_MODEL_DIR") { dirs.push(PathBuf::from(d)); }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            dirs.push(p.to_path_buf()); dirs.push(p.join("models"));
            if let Some(pp) = p.parent() { dirs.push(pp.join("models")); dirs.push(pp.to_path_buf()); }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.clone()); dirs.push(cwd.join("models"));
        dirs.push(cwd.join("vendor/models")); dirs.push(cwd.join("vendor/win-x64"));
        dirs.push(cwd.join("vendor/linux-x64"));
    }
    dirs
}
fn find_file(name: &str) -> Option<PathBuf> {
    search_dirs().into_iter().map(|d| d.join(name)).find(|p| p.is_file())
}
fn model_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SCANTEXT_OCR_MODEL") {
        let p = PathBuf::from(p); if p.is_file() { return Some(p); }
    }
    find_file("ppocr_rec.onnx")
}
fn runtime_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(p); if p.is_file() { return Some(p); }
    }
    #[cfg(target_os = "windows")] { find_file("onnxruntime.dll") }
    #[cfg(not(target_os = "windows"))] { find_file("libonnxruntime.so") }
}

fn build_session(accel: &str) -> Result<(Session, Vec<char>, &'static str), String> {
    let model = model_path().ok_or("未找到 OCR 模型 ppocr_rec.onnx")?;
    if std::env::var("ORT_DYLIB_PATH").is_err() {
        let rt = runtime_path().ok_or("未找到 ONNX Runtime 动态库")?;
        std::env::set_var("ORT_DYLIB_PATH", &rt);
    }
    let mut last_err = String::new();
    let mut try_build = |eps: Option<ort::execution_providers::ExecutionProviderDispatch>|
        -> Result<Session, String> {
        let mut b = Session::builder().map_err(|e| e.to_string())?;
        if let Some(ep) = eps {
            b = b.with_execution_providers([ep]).map_err(|e| e.to_string())?;
        }
        b.commit_from_file(&model).map_err(|e| e.to_string())
    };
    let (session, backend) = if accel != "cpu" {
        match try_build(Some(DirectMLExecutionProvider::default().build().error_on_failure())) {
            Ok(s) => (s, "directml"),
            Err(e) => { last_err = e;
                match try_build(Some(CUDAExecutionProvider::default().build().error_on_failure())) {
                    Ok(s) => (s, "cuda"),
                    Err(e) => { last_err = e; (try_build(None)?, "cpu-model") }
                } }
        }
    } else { (try_build(None)?, "cpu-model") };
    let _ = last_err;
    // 字典内嵌模型 metadata character(每行一字,首行空=CTC blank 占位)
    let dict_str = session.metadata().ok()
        .and_then(|m| m.custom("character").ok().flatten())
        .ok_or("OCR 模型字典缺失")?;
    let mut dict: Vec<char> = vec![' '];
    for line in dict_str.lines() {
        let mut it = line.chars();
        dict.push(it.next().unwrap_or(' '));
    }
    dict.push(' ');
    Ok((session, dict, backend))
}

fn with_session<R>(accel: &str, f: impl FnOnce(&mut Session, &[char]) -> Result<R, String>)
    -> Result<(R, String), String> {
    let mut guard = SESSION.lock().map_err(|_| "OCR session 锁失败".to_string())?;
    let need = match &*guard { Some((a, _, _)) => a != accel, None => true };
    if need {
        let (s, dict, backend) = build_session(accel)?;
        *guard = Some((accel.to_string(), s, dict));
        if let Ok(mut l) = LAST.lock() { *l = backend.to_string(); }
    }
    let backend = LAST.lock().map(|s| s.clone()).unwrap_or_default();
    let (_, session, dict) = guard.as_mut().unwrap();
    Ok((f(session, dict)?, backend))
}

/// 一张待识别裁剪图: RGB 像素 (w,h)
struct Crop { w: usize, h: usize, rgb: Vec<[u8; 3]> }

/// 批量识别: 高度归一 48,宽度按比例(上限 960),右填充零,
/// 像素 (x/255-0.5)/0.5。CTC 贪心解码,置信=发出字概率均值。
fn recognize_batch(accel: &str, crops: &[Crop]) -> Result<(Vec<(String, f32)>, String), String> {
    recognize_batch_cs(accel, crops, None)
}
/// charset 约束 CTC 解码: 车牌等已知字符集场景逐像素分割后限制候选,
/// 避免把 浙 误成符号/把 J 误成汉字(领域先验,非硬编码答案)
fn recognize_batch_cs(accel: &str, crops: &[Crop], charset: Option<&str>)
    -> Result<(Vec<(String, f32)>, String), String> {
    if crops.is_empty() { return Ok((Vec::new(), String::new())); }
    let (ih, max_w) = (48usize, 960usize);
    let widths: Vec<usize> = crops.iter().map(|c| {
        ((c.w as f32 * ih as f32 / c.h.max(1) as f32).ceil() as usize).clamp(8, max_w)
    }).collect();
    let iw = *widths.iter().max().unwrap();
    let mut arr = ndarray::Array4::<f32>::zeros((crops.len(), 3, ih, iw));
    for (ci, c) in crops.iter().enumerate() {
        let tw = widths[ci];
        for y in 0..ih { for x in 0..tw {
            // 双线性采样(放大去噪: 小字放大到 48 高,边缘平滑不锯齿)
            let sx = (x as f32 + 0.5) * c.w as f32 / tw as f32 - 0.5;
            let sy = (y as f32 + 0.5) * c.h as f32 / ih as f32 - 0.5;
            let (x0, y0) = (sx.floor() as i32, sy.floor() as i32);
            let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
            for ch in 0..3 {
                let g = |dx: i32, dy: i32| -> f32 {
                    let xx = (x0 + dx).clamp(0, c.w as i32 - 1) as usize;
                    let yy = (y0 + dy).clamp(0, c.h as i32 - 1) as usize;
                    c.rgb[yy * c.w + xx][ch] as f32
                };
                let v = g(0,0)*(1.0-fx)*(1.0-fy) + g(1,0)*fx*(1.0-fy)
                    + g(0,1)*(1.0-fx)*fy + g(1,1)*fx*fy;
                arr[[ci, ch, y, x]] = (v / 255.0 - 0.5) / 0.5;
            }
        }}
    }
    with_session(accel, |session, dict| {
        let out = session.run(ort::inputs![
            Tensor::from_array(arr).map_err(|e| e.to_string())?,
        ]).map_err(|e| e.to_string())?;
        let (shape, data) = out[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        // shape [N, T, C]
        let (n, t, cls) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
        let mut res = Vec::new();
        for i in 0..n {
            let (mut text, mut probs, mut prev) = (String::new(), Vec::new(), 0usize);
            for tt in 0..t {
                let row = &data[(i * t + tt) * cls..(i * t + tt + 1) * cls];
                let (mut bi, mut bv) = (0usize, f32::MIN);
                for (j, &v) in row.iter().enumerate() {
                    if j != 0 { if let Some(cs) = charset {
                        if dict.get(j).map_or(true, |c| !cs.contains(*c)) { continue; }
                    }}
                    if v > bv { bv = v; bi = j; }
                }
                if bi != 0 && bi != prev {
                    if let Some(&ch) = dict.get(bi) {
                        if ch != ' ' { text.push(ch); probs.push(bv); }
                    }
                }
                prev = bi;
            }
            let conf = if probs.is_empty() { 0.0 }
                else { probs.iter().sum::<f32>() / probs.len() as f32 };
            res.push((text, conf.clamp(0.0, 1.0)));
        }
        Ok(res)
    })
}

/// 沿文字边缘逐像素分割切字格: analyze 色号差 mask -> 主行带 ->
/// 估字数(谷底+方字先验) -> 列投影谷底吸附边界 -> snap_ink 吸附。
pub fn segment_cells(img: &Img, b: BBox) -> (Vec<BBox>, crate::core::Style) {
    segment_cells_n(img, b, None)
}
/// force_n: 指定字数切格(多候选 OCR 投票选优用)
pub fn segment_cells_n(img: &Img, b: BBox, force_n: Option<usize>) -> (Vec<BBox>, crate::core::Style) {
    let (mut st, mask) = analyze(img, b);
    let (bw, bh) = (b.w.max(1) as usize, b.h.max(1) as usize);
    // 主行带(同 replace: 峰值行墨带,间隙>=2 断带,下行不入格)
    let rows: Vec<usize> = (0..bh).map(|y| (0..bw).filter(|&x| mask[y * bw + x]).count()).collect();
    if let Some((peak_y, &peak)) = rows.iter().enumerate().max_by_key(|(_, v)| *v) {
        if peak > 0 {
            let thr = ((peak as f32 * 0.06).max(3.0)) as usize;
            let (mut y0, mut y1, mut gap) = (peak_y, peak_y, 0usize);
            while y0 > 0 { if rows[y0-1] >= thr { y0 -= 1; gap = 0; } else { gap += 1; if gap >= 2 { break; } y0 -= 1; } }
            gap = 0;
            while y1 + 1 < bh { if rows[y1+1] >= thr { y1 += 1; gap = 0; } else { gap += 1; if gap >= 2 { break; } y1 += 1; } }
            while y0 < peak_y && rows[y0] < thr { y0 += 1; }
            while y1 > peak_y && rows[y1] < thr { y1 -= 1; }
            let band_h = (y1 - y0 + 1) as i32;
            if band_h >= 8 && band_h < st.ink.h { st.ink.y = b.y + y0 as i32; st.ink.h = band_h; }
        }
    }
    // 主行带内列投影(逐像素笔画边缘)
    let (ry0, ry1) = ((st.ink.y - b.y).max(0) as usize,
                      ((st.ink.y + st.ink.h - b.y).min(b.h)).max(0) as usize);
    let col: Vec<usize> = (0..bw).map(|x|
        (ry0..ry1).filter(|&y| y < bh && mask[y * bw + x]).count()).collect();
    // 墨迹左右界(去孤立噪点: 累计墨量 0.5% 分位)
    let total: usize = col.iter().sum();
    if total == 0 { return (vec![b], st); }
    let (mut acc, mut x_lo, mut x_hi) = (0usize, 0usize, bw - 1);
    for (x, &c) in col.iter().enumerate() { acc += c; if acc * 200 >= total { x_lo = x; break; } }
    acc = 0;
    for (x, &c) in col.iter().enumerate().rev() { acc += c; if acc * 200 >= total { x_hi = x; break; } }
    let extent = (x_hi + 1 - x_lo) as f32;
    let ink_h = st.ink.h.max(8) as f32;
    // 估字数: pitch 先验≈字高(汉字方字),谷底墨量越低越像字间
    // 发光小字 ink_h 含辉光+下行虚高(发光小字22真高约13,extent58
    // 估3字真4字);小字 pitch 先验按 ink_h*0.68 估字数
    let pitch_prior = if ink_h < 30.0 { ink_h * 0.68 } else { ink_h };
    let n0 = (extent / pitch_prior).round().clamp(1.0, 40.0) as i32;
    let mut best_n = n0.max(1) as usize;
    let mut best_score = f32::MAX;
    for n in (n0 - 2).max(1)..=(n0 + 2).min(40) {
        let pitch = extent / n as f32;
        if pitch < ink_h * 0.42 || pitch > ink_h * 1.9 { continue; }
        let mut valley = 0f32;
        for i in 1..n {
            let expect = x_lo as f32 + pitch * i as f32;
            let lo = (expect - pitch * 0.32).max(0.0) as usize;
            let hi = ((expect + pitch * 0.32) as usize).min(bw - 1);
            let vmin = (lo..=hi).map(|x| col[x]).min().unwrap_or(0) as f32;
            valley += vmin / ink_h; // 谷底残墨比
        }
        // 方字先验: pitch/字高偏离 1.0 罚;字数偏离 n0 轻罚防过切
        let score = valley * 2.0 + (pitch / pitch_prior - 1.0).abs() * 1.6
            + (n - n0).abs() as f32 * 0.35;
        if score < best_score { best_score = score; best_n = n as usize; }
    }
    let n = force_n.unwrap_or(best_n).clamp(1, 40);
    let pitch = extent / n as f32;
    let boundary = |i: usize| -> i32 {
        if i == 0 { return b.x + x_lo as i32; }
        if i == n { return b.x + x_hi as i32 + 1; }
        let expect = x_lo as f32 + pitch * i as f32;
        let lo = (expect - pitch * 0.32).max(0.0) as i32;
        let hi = ((expect + pitch * 0.32) as i32).min(bw as i32 - 1);
        let (mut bx, mut bs) = (expect as i32, f32::MAX);
        for x in lo..=hi {
            let s = col[x as usize] as f32 * 4.0 + (x as f32 - expect).abs();
            if s < bs { bs = s; bx = x; }
        }
        b.x + bx
    };
    let mut cells: Vec<BBox> = (0..n).map(|i| {
        let (x0, x1) = (boundary(i), boundary(i + 1));
        BBox { x: x0, y: st.ink.y, w: (x1 - x0).max(4), h: st.ink.h }
    }).collect();
    // 单字边缘吸附: 连通域主字簇定字框,下行/logo 不入格
    let snapped: Vec<Option<BBox>> = cells.iter()
        .map(|c| snap_ink(img, *c, st.fg, &st.bg_model)).collect();
    let ok: Vec<BBox> = snapped.iter().flatten().cloned().collect();
    if ok.len() >= 2 {
        let mut tops: Vec<i32> = ok.iter().map(|s| s.y).collect(); tops.sort_unstable();
        let mut hs: Vec<i32> = ok.iter().map(|s| s.h).collect(); hs.sort_unstable();
        let (top, sh) = (tops[tops.len()/2], hs[hs.len()/2]);
        if sh >= 6 && sh < st.ink.h {
            for c in cells.iter_mut() { c.y = top - 1; c.h = sh + 2; }
        }
    }
    (cells, st)
}

fn crop_orig(img: &Img, cell: BBox, pad: i32) -> Crop {
    let (x0, y0) = (cell.x - pad, cell.y - pad);
    let (w, h) = ((cell.w + pad * 2).max(4) as usize, (cell.h + pad * 2).max(4) as usize);
    let mut rgb = Vec::with_capacity(w * h);
    for y in 0..h { for x in 0..w { rgb.push(px(img, x0 + x as i32, y0 + y as i32)); } }
    Crop { w, h, rgb }
}

/// alpha 归一变体: 逐像素按字色-背景轴投影反推 alpha,
/// 渲染黑字白底(去光照/辉光/底色干扰,边缘灰度保留抗锯齿)
fn crop_alpha(img: &Img, cell: BBox, pad: i32, st: &crate::core::Style) -> Crop { crop_alpha_mode(img, cell, pad, st, false) }
fn crop_alpha_mode(img: &Img, cell: BBox, pad: i32, st: &crate::core::Style, sharp: bool) -> Crop {
    let (x0, y0) = (cell.x - pad, cell.y - pad);
    let (w, h) = ((cell.w + pad * 2).max(4) as usize, (cell.h + pad * 2).max(4) as usize);
    let axis = [st.fg[0] as f32 - st.bg[0] as f32, st.fg[1] as f32 - st.bg[1] as f32,
                st.fg[2] as f32 - st.bg[2] as f32];
    let denom = (axis[0]*axis[0] + axis[1]*axis[1] + axis[2]*axis[2]).max(1.0);
    let mut rgb = Vec::with_capacity(w * h);
    for y in 0..h { for x in 0..w {
        let (gx, gy) = (x0 + x as i32, y0 + y as i32);
        let p = px(img, gx, gy);
        let bg = st.bg_model.at(gx, gy);
        let a = (((p[0] as f32 - bg[0] as f32) * axis[0]
            + (p[1] as f32 - bg[1] as f32) * axis[1]
            + (p[2] as f32 - bg[2] as f32) * axis[2]) / denom).clamp(0.0, 1.0);
        // 发光小字锐化变体: alpha 对比拉伸砍辉光灰边,笔画芯部保留
        let a = if sharp { ((a - 0.22) / 0.45).clamp(0.0, 1.0) } else { a };
        let v = ((1.0 - a) * 255.0) as u8;
        rgb.push([v, v, v]);
    }}
    Crop { w, h, rgb }
}


fn crop_alpha_thr(img: &Img, cell: BBox, pad: i32, st: &crate::core::Style, thr: f32) -> Crop {
    let base = crop_alpha(img, cell, pad, st);
    let rgb = base.rgb.iter().map(|p| {
        let a = 1.0 - p[0] as f32 / 255.0;
        let v = ((1.0 - ((a - thr) / (1.0 - thr).max(0.01)).clamp(0.0, 1.0)) * 255.0) as u8;
        [v, v, v]
    }).collect();
    Crop { w: base.w, h: base.h, rgb }
}

/// 形态学变体: 过曝发光字笔画粘连变粗,灰度腐蚀(min滤波)细化断连;
/// 弱笔画断裂时膨胀(max滤波)补连。逐像素边缘处理后送OCR投票。
fn crop_alpha_morph(img: &Img, cell: BBox, pad: i32, st: &crate::core::Style, erode: bool, rounds: usize) -> Crop {
    let base = crop_alpha_mode(img, cell, pad, st, true);
    let (w,h)=(base.w,base.h);
    let mut a: Vec<f32> = base.rgb.iter().map(|p|1.0-p[0] as f32/255.0).collect();
    for _ in 0..rounds {
        let src=a.clone();
        for y in 0..h { for x in 0..w {
            let mut v=src[y*w+x];
            for dy in -1i32..=1 { for dx in -1i32..=1 {
                let (xx,yy)=(x as i32+dx,y as i32+dy);
                if xx>=0&&yy>=0&&(xx as usize)<w&&(yy as usize)<h {
                    let u=src[yy as usize*w+xx as usize];
                    v=if erode {v.min(u)} else {v.max(u)};
                }
            }}
            a[y*w+x]=v;
        }}
    }
    Crop{w,h,rgb:a.iter().map(|&v|{let g=((1.0-v.clamp(0.0,1.0))*255.0) as u8;[g,g,g]}).collect()}
}

/// 旋转校正变体: 随手拍倾斜文字(车牌/招牌)按角度旋正 alpha 图再识别
fn crop_alpha_rot(img: &Img, cell: BBox, pad: i32, st: &crate::core::Style, deg: f32) -> Crop {
    let base = crop_alpha_mode(img, cell, pad, st, true);
    let (w, h) = (base.w, base.h);
    let rad = deg * std::f32::consts::PI / 180.0;
    let (cos_a, sin_a) = (rad.cos(), rad.sin());
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let mut rgb = vec![[255u8; 3]; w * h];
    for y in 0..h { for x in 0..w {
        let (dx, dy) = (x as f32 - cx, y as f32 - cy);
        let sx = cx + dx * cos_a - dy * sin_a;
        let sy = cy + dx * sin_a + dy * cos_a;
        let (x0, y0) = (sx.floor() as i32, sy.floor() as i32);
        if x0 >= 0 && y0 >= 0 && (x0 as usize) < w && (y0 as usize) < h {
            rgb[y * w + x] = base.rgb[y0 as usize * w + x0 as usize];
        }
    }}
    Crop { w, h, rgb }
}

/// 亮度/饱和变体: 蓝牌白字等彩色底时字色采样易反转,
/// 用亮度阈值与蓝色主导逐像素分离笔画再识别
fn crop_lum(img: &Img, cell: BBox, pad: i32, mode: u8) -> Crop {
    let (x0, y0) = (cell.x - pad, cell.y - pad);
    let (w, h) = ((cell.w + pad * 2).max(4) as usize, (cell.h + pad * 2).max(4) as usize);
    let mut rgb = Vec::with_capacity(w * h);
    for y in 0..h { for x in 0..w {
        let p = px(img, x0 + x as i32, y0 + y as i32);
        let lum = (p[0] as f32 * 0.299 + p[1] as f32 * 0.587 + p[2] as f32 * 0.114) / 255.0;
        let blue_dom = ((p[2] as f32 - p[0] as f32) / 128.0).clamp(0.0, 1.0);
        let a = match mode {
            0 => ((lum - 0.45) / 0.4).clamp(0.0, 1.0),          // 亮字暗底
            1 => ((0.55 - lum) / 0.4).clamp(0.0, 1.0),          // 暗字亮底
            _ => (lum * (1.0 - blue_dom * 0.85)).clamp(0.0, 1.0), // 白字蓝底: 压蓝
        };
        let v = ((1.0 - a) * 255.0) as u8;
        rgb.push([v, v, v]);
    }}
    Crop { w, h, rgb }
}

/// 框选整行自动识别原文字。accel: auto|gpu|cpu。
/// 小字超分变体(构建19): alpha图3x最近邻放大+白边,PP-OCR对
/// 极小发光字(发光小字14px)双线性缩到48高会糊掉笔画,像素级
/// 放大保留边缘台阶供模型识别。
fn crop_upscale(base: &Crop, f: usize, border: usize) -> Crop {
    let (w, h) = (base.w * f + border * 2, base.h * f + border * 2);
    let mut rgb = vec![[255u8; 3]; w * h];
    for y in 0..base.h { for x in 0..base.w {
        let v = base.rgb[y * base.w + x];
        for dy in 0..f { for dx in 0..f {
            rgb[(border + y * f + dy) * w + border + x * f + dx] = v;
        }}
    }}
    Crop { w, h, rgb }
}

/// 横向拉伸变体(构建20): 透视/紧框下字格窄于字高(发光小字pitch14
/// vs高22),PP-OCR按方字训练会把办+公粘成#;拉伸1.5/2x恢复方字
/// 比例再识别。gamma变体: alpha^2/^3细化过曝粘连笔画芯。
fn crop_stretch(base: &Crop, fx: f32) -> Crop {
    let w = ((base.w as f32 * fx).ceil() as usize).max(4);
    let mut rgb = Vec::with_capacity(w * base.h);
    for y in 0..base.h { for x in 0..w {
        let sx = ((x as f32 + 0.5) / fx - 0.5).clamp(0.0, (base.w - 1) as f32);
        let x0 = sx.floor() as usize; let x1 = (x0 + 1).min(base.w - 1);
        let f = sx - x0 as f32;
        let (a, b) = (base.rgb[y * base.w + x0], base.rgb[y * base.w + x1]);
        rgb.push([0,1,2].map(|c| (a[c] as f32 * (1.0 - f) + b[c] as f32 * f) as u8));
    }}
    Crop { w, h: base.h, rgb }
}
fn crop_gamma(base: &Crop, gamma: f32) -> Crop {
    let rgb = base.rgb.iter().map(|p| {
        let a = (1.0 - p[0] as f32 / 255.0).powf(gamma);
        let v = ((1.0 - a) * 255.0) as u8; [v, v, v]
    }).collect();
    Crop { w: base.w, h: base.h, rgb }
}

fn ocr_line_n(img: &Img, b: BBox, accel: &str, force_n: Option<usize>) -> Result<OcrLine, String> {
    let (cells, st) = segment_cells_n(img, b, force_n);
    let n = cells.len();
    let pad = (st.ink.h / 8).clamp(2, 10);
    let line_box = BBox { x: cells[0].x, y: cells[0].y,
        w: cells[n-1].x + cells[n-1].w - cells[0].x, h: cells[0].h };
    // 变体批量: 整行[原图,alpha] + 逐字[原图,alpha]
    let mut crops = vec![crop_orig(img, line_box, pad), crop_alpha(img, line_box, pad, &st),
        crop_alpha_mode(img, line_box, pad, &st, true)];
    // 倾斜校正投票: 随手拍不用摆正,±4/8/12度旋正整行一起识别选优
    for deg in [-12.0f32, -8.0, -4.0, 4.0, 8.0, 12.0] {
        crops.push(crop_alpha_rot(img, line_box, pad, &st, deg));
    }
    // 发光小字多尺度投票(GPU合成36例全对经验): 大留白/紧框alpha锐化
    crops.push(crop_alpha_mode(img, line_box, pad * 2, &st, true));
    crops.push(crop_alpha_mode(img, line_box, 1, &st, true));
    crops.push(crop_orig(img, line_box, pad * 2));
    for m in 0..3 { crops.push(crop_lum(img, line_box, pad, m)); }
    // 发光小字多阈值: 过曝连片时高阈值断笔画粘连,低阈值保弱笔画
    for thr in [0.35f32, 0.55, 0.72, 0.82, 0.88] {
        crops.push(crop_alpha_thr(img, line_box, pad, &st, thr));
        crops.push(crop_alpha_thr(img, line_box, 1, &st, thr));
    }
    // 形态学细化/补连变体(构建18): 过曝粘连腐蚀断连,弱笔画膨胀补连
    crops.push(crop_alpha_morph(img, line_box, pad, &st, true, 1));
    crops.push(crop_alpha_morph(img, line_box, pad, &st, true, 2));
    crops.push(crop_alpha_morph(img, line_box, 1, &st, true, 1));
    crops.push(crop_alpha_morph(img, line_box, pad, &st, false, 1));
    // 构建19超分/大白边变体: 极小发光字整行识别突破口
    if st.ink.h < 36 {
        crops.push(crop_upscale(&crop_alpha_thr(img, line_box, pad, &st, 0.55), 3, 12));
        crops.push(crop_upscale(&crop_alpha_morph(img, line_box, pad, &st, true, 1), 3, 12));
        crops.push(crop_upscale(&crop_alpha_mode(img, line_box, pad, &st, true), 3, 12));
        crops.push(crop_alpha_mode(img, line_box, pad * 3, &st, true));
        crops.push(crop_alpha_thr(img, line_box, pad * 3, &st, 0.72));
        // 构建20拉伸/gamma: 方字比例恢复+粘连细化
        crops.push(crop_stretch(&crop_orig(img, line_box, pad), 1.5));
        crops.push(crop_stretch(&crop_orig(img, line_box, pad), 2.0));
        crops.push(crop_stretch(&crop_alpha_mode(img, line_box, pad, &st, true), 1.5));
        crops.push(crop_stretch(&crop_alpha_mode(img, line_box, pad, &st, true), 2.0));
        crops.push(crop_gamma(&crop_alpha(img, line_box, pad, &st), 2.0));
        crops.push(crop_gamma(&crop_alpha(img, line_box, pad, &st), 3.0));
        crops.push(crop_stretch(&crop_gamma(&crop_alpha(img, line_box, pad, &st), 2.0), 1.5));
    }
    let line_variants = crops.len();
    for c in &cells {
        crops.push(crop_orig(img, *c, pad));
        crops.push(crop_alpha(img, *c, pad, &st));
        crops.push(crop_alpha_mode(img, *c, pad, &st, true));
        crops.push(crop_lum(img, *c, pad, 2));
        crops.push(crop_lum(img, *c, pad, 0));
        crops.push(crop_alpha_morph(img, *c, pad, &st, true, 1));
        crops.push(crop_upscale(&crop_alpha_thr(img, *c, pad, &st, 0.55), 3, 12));
        crops.push(crop_upscale(&crop_alpha_morph(img, *c, pad, &st, true, 1), 3, 12));
    }
    let (res, backend) = match recognize_batch(accel, &crops) {
        Ok(r) => r,
        Err(e) => {
            // 模型缺失回退系统 tesseract 整图识别,取与框重叠的词
            let words = crate::core::ocr(img)
                .map_err(|_| format!("OCR 模型不可用({e}),且未安装 tesseract"))?;
            let mut hits: Vec<&(BBox, String, f32)> = words.iter().filter(|(wb, _, _)| {
                wb.x < b.x + b.w && wb.x + wb.w > b.x && wb.y < b.y + b.h && wb.y + wb.h > b.y
            }).collect();
            hits.sort_by_key(|(wb, _, _)| wb.x);
            let text: String = hits.iter().map(|(_, t, _)| t.as_str()).collect();
            let conf = if hits.is_empty() { 0.0 }
                else { hits.iter().map(|(_, _, c)| c / 100.0).sum::<f32>() / hits.len() as f32 };
            return Ok(OcrLine { text, conf, chars: Vec::new(),
                backend: "tesseract".into(),
                note: "OCR 模型缺失,回退 tesseract,请核对".into() });
        }
    };
    if std::env::var("SCANTEXT_DEBUG").is_ok() {
        eprintln!("[ocr-line n={}] {:?}", n, res.iter().take(line_variants)
            .map(|(t,c)| (t.clone(), (c*100.0) as i32)).collect::<Vec<_>>());
    }
    // 逐字投票: 两变体取高置信;多字结果罚分(单字格应出一字)
    let mut chars: Vec<OcrChar> = Vec::new();
    for i in 0..n {
        let cands: Vec<&(String, f32)> = (0..8).map(|k| &res[line_variants + i * 8 + k]).collect();
        let mut best: (String, f32) = (String::new(), 0.0);
        for (t, c) in cands.iter().map(|x| (&x.0, &x.1)) {
            let cnt = t.chars().count();
            let score = if cnt == 1 { *c } else if cnt == 0 { 0.0 } else { c * 0.55 };
            if score > best.1 {
                best = (t.chars().take(1).collect(), score);
            }
        }
        chars.push(OcrChar { text: best.0, conf: best.1, cell: cells[i] });
    }
    let char_text: String = chars.iter().map(|c| c.text.as_str()).collect();
    let char_conf = if n > 0 { chars.iter().map(|c| c.conf).sum::<f32>() / n as f32 } else { 0.0 };
    // 整行投票: 字数与切格对齐才可信
    let mut line_best: (String, f32) = (String::new(), 0.0);
    for (t, c) in res.iter().take(line_variants) {
        let cnt = t.chars().count();
        let agree = res.iter().take(line_variants).filter(|(t2, _)| t2 == t).count() as f32;
        let base = if cnt == n { *c } else if cnt == 0 { 0.0 }
            else { c * (1.0 - (cnt as f32 - n as f32).abs() / (n as f32 + 2.0)) };
        // 构建20: 汉字行里符号/拉丁碎片多为误读(#=办公粘连),汉字占比
        // 加分、符号重罚,让四字中两字正确类候选胜过#业入口高置信碎片
        let cjk = t.chars().filter(|ch| ('\u{4e00}'..='\u{9fff}').contains(ch)).count() as f32;
        let sym = t.chars().filter(|ch| !ch.is_alphanumeric()).count() as f32;
        let score = base + (agree - 1.0).max(0.0) * 0.03
            + if cjk >= 2.0 { 0.20 * cjk / cnt.max(1) as f32 - 0.25 * sym } else { 0.0 };
        if score > line_best.1 { line_best = (t.clone(), score); }
    }
    // 合并: 整行与逐字一致最可信;不一致取高分者并提示核对
    let (text, conf, note) = if line_best.0 == char_text && !char_text.is_empty() {
        (char_text, (line_best.1 + char_conf) / 2.0, String::new())
    } else if line_best.1 >= char_conf && line_best.0.chars().count() == n {
        (line_best.0, line_best.1, "整行与逐字识别不一致,请核对原文字".into())
    } else if !char_text.is_empty() {
        (char_text, char_conf,
         if line_best.0.is_empty() { "整行识别为空,采用逐字结果,请核对".into() }
         else { "整行与逐字识别不一致,请核对原文字".into() })
    } else {
        (line_best.0, line_best.1, "识别置信低,请核对或手动修正原文字".into())
    };
    let note = if conf < 0.75 && note.is_empty() {
        "识别置信低,请核对原文字后再替换".into()
    } else { note };
    Ok(OcrLine { text, conf: conf.clamp(0.0, 1.0), chars, backend, note })
}


/// 蓝牌双行识别: 框内蓝底占比高时按车牌结构处理——
/// 蓝白逐像素分离,上下两行分别整行识别,字符集约束
/// (上行省份汉字+字母,下行字母数字),倾斜旋正投票。
fn ocr_plate(img: &Img, b: BBox, accel: &str) -> Option<OcrLine> {
    let (mut blue, mut tot) = (0usize, 0usize);
    for y in b.y..b.y + b.h { for x in b.x..b.x + b.w {
        let p = px(img, x, y); tot += 1;
        if p[2] > 90 && p[2] as i32 - p[0] as i32 > 35 { blue += 1; }
    }}
    if tot == 0 || (blue as f32 / tot as f32) < 0.35 { return None; }
    let prov = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼";
    let alnum = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let top_cs = format!("{prov}{alnum}");
    // 上行约占 42%,下行 58%(摩托/电动车双行牌);单行牌下行即全牌
    let rows = [
        (BBox { x: b.x + (b.w as f32*0.04) as i32, y: b.y, w: (b.w as f32*0.92) as i32, h: (b.h as f32 * 0.42) as i32 }, top_cs.as_str()),
        (BBox { x: b.x, y: b.y + (b.h as f32 * 0.40) as i32, w: b.w,
                h: b.h - (b.h as f32 * 0.40) as i32 }, alnum),
    ];
    let mut parts: Vec<(String, f32)> = Vec::new();
    for (rb, cs) in rows {
        let mut crops = vec![crop_orig(img, rb, 2), crop_lum(img, rb, 2, 2),
            crop_lum(img, rb, 2, 0), crop_orig(img, rb, 6),
            crop_plate_bin(img, rb, 2, 0.50), crop_plate_bin(img, rb, 2, 0.65),
            crop_plate_bin(img, rb, 6, 0.58)];
        // 倾斜旋正: 对 lum 图旋转
        for deg in [-8.0f32, -4.0, 4.0, 8.0] {
            let base = crop_lum(img, rb, 4, 2);
            crops.push(rotate_crop(&base, deg));
        }
        let (res, _) = recognize_batch_cs(accel, &crops, Some(cs)).ok()?;
        let mut best: (String, f32) = (String::new(), 0.0);
        for (t, c) in &res {
            let agree = res.iter().filter(|(t2, _)| t2 == t).count() as f32;
            let mut score = c + (agree - 1.0).max(0.0) * 0.04;
            // 车牌结构先验: 上行省份+字母两字,下行5位字母数字
            let ch: Vec<char> = t.chars().collect();
            if cs.len() > 40 {
                // 上行结构硬先验: 省份+字母恰2字,3字多为分隔点误读成字母
                if ch.len() == 2 && !ch[0].is_ascii() && ch[1].is_ascii_alphabetic() { score += 0.30; }
                else if ch.len() == 3 { score -= 0.28; }
                else if ch.len() == 1 { score -= 0.15; }
            }
            if cs.len() <= 40 {
                if ch.len() == 5 { score += 0.12; }
                else if ch.len() == 6 { score -= 0.10; }
            }
            if score > best.1 && !t.is_empty() { best = (t.clone(), score); }
        }
        if std::env::var("SCANTEXT_DEBUG").is_ok() {
            eprintln!("[plate] row {:?} -> {} {:.3} cands={:?}", rb, best.0, best.1,
                res.iter().map(|(t,c)| (t.clone(), (c*100.0) as i32)).collect::<Vec<_>>());
        }
        // 上行逐字: 左半省份字/右半字母分别字符集约束识别
        if cs.len() > 40 {
            let half = rb.w / 2;
            let cells = [
                (BBox { x: rb.x, y: rb.y, w: half + 4, h: rb.h }, prov),
                (BBox { x: rb.x + half + 2, y: rb.y, w: rb.w - half - 2, h: rb.h },
                 "ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
            ];
            let mut txt = String::new(); let mut conf_sum = 0f32;
            for (cb, ccs) in cells {
                let mut cc = vec![crop_orig(img, cb, 3), crop_lum(img, cb, 3, 2),
                    crop_plate_bin(img, cb, 3, 0.55), crop_plate_bin(img, cb, 6, 0.5),
                    crop_plate_bin(img, cb, 2, 0.42), crop_orig(img, cb, 7)];
                for deg in [-8.0f32, -4.0, 4.0, 8.0] {
                    cc.push(rotate_crop(&crop_lum(img, cb, 4, 2), deg));
                }
                if let Ok((r2, _)) = recognize_batch_cs(accel, &cc, Some(ccs)) {
                    let mut bb: (String, f32) = (String::new(), 0.0);
                    for (t, c) in &r2 {
                        let t1: String = t.chars().take(1).collect();
                        if t1.is_empty() { continue; }
                        let agree = r2.iter().filter(|(t2,_)| t2.chars().take(1).collect::<String>()==t1).count() as f32;
                        let sc = c + (agree - 1.0).max(0.0) * 0.05
                            - (t.chars().count() as f32 - 1.0).max(0.0) * 0.08;
                        if sc > bb.1 { bb = (t1, sc); }
                    }
                    if std::env::var("SCANTEXT_DEBUG").is_ok() {
                        eprintln!("[plate-char] {:?} -> {} {:.3} {:?}", cb, bb.0, bb.1,
                            r2.iter().map(|(t,c)| (t.clone(), (c*100.0) as i32)).collect::<Vec<_>>());
                    }
                    txt.push_str(&bb.0); conf_sum += bb.1;
                }
            }
            if txt.chars().count() == 2 {
                // 整行已是省份+字母结构时不被逐字低置信覆盖(逐字切格易切偏)
                let whole_ok = best.0.chars().count() == 2
                    && !best.0.chars().next().unwrap().is_ascii();
                let sc = conf_sum / 2.0 + 0.15;
                if !whole_ok && conf_sum / 2.0 > 0.55 && sc > best.1 { best = (txt, sc); }
            }
        }
        parts.push(best);
    }
    let (top, bot) = (&parts[0], &parts[1]);
    // 结构校验: 上行含省份字+字母,下行 4-6 位字母数字
    let top_ok = top.0.chars().next().map_or(false, |c| prov.contains(c))
        && top.0.chars().count() >= 2;
    let bot_ok = (4..=6).contains(&bot.0.chars().count());
    if !bot_ok { return None; }
    let text = if top_ok { format!("{}{}", top.0, bot.0) } else { bot.0.clone() };
    let conf = if top_ok { (top.1 + bot.1) / 2.0 } else { bot.1 * 0.8 };
    Some(OcrLine { text, conf: conf.min(0.99), chars: Vec::new(),
        backend: "plate".into(),
        note: if top_ok { String::new() } else { "车牌上行未确认,请核对".into() } })
}

fn crop_plate_bin(img: &Img, cell: BBox, pad: i32, thr: f32) -> Crop {
    let (x0, y0) = (cell.x - pad, cell.y - pad);
    let (w, h) = ((cell.w + pad * 2).max(4) as usize, (cell.h + pad * 2).max(4) as usize);
    let mut rgb = Vec::with_capacity(w * h);
    for y in 0..h { for x in 0..w {
        let p = px(img, x0 + x as i32, y0 + y as i32);
        let lum = (p[0] as f32 * 0.299 + p[1] as f32 * 0.587 + p[2] as f32 * 0.114) / 255.0;
        let blue_dom = ((p[2] as f32 - p[0] as f32) / 128.0).clamp(0.0, 1.0);
        let a = ((lum * (1.0 - blue_dom * 0.9) - thr) / 0.25).clamp(0.0, 1.0);
        let v = ((1.0 - a) * 255.0) as u8;
        rgb.push([v, v, v]);
    }}
    Crop { w, h, rgb }
}

fn rotate_crop(base: &Crop, deg: f32) -> Crop {
    let (w, h) = (base.w, base.h);
    let rad = deg * std::f32::consts::PI / 180.0;
    let (cos_a, sin_a) = (rad.cos(), rad.sin());
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let mut rgb = vec![[255u8; 3]; w * h];
    for y in 0..h { for x in 0..w {
        let (dx, dy) = (x as f32 - cx, y as f32 - cy);
        let sx = cx + dx * cos_a - dy * sin_a;
        let sy = cy + dx * sin_a + dy * cos_a;
        let (x0, y0) = (sx.floor() as i32, sy.floor() as i32);
        if x0 >= 0 && y0 >= 0 && (x0 as usize) < w && (y0 as usize) < h {
            rgb[y * w + x] = base.rgb[y0 as usize * w + x0 as usize];
        }
    }}
    Crop { w, h, rgb }
}

/// 多候选字数投票: 切格估字数在发光小字/主行带裁剪时会偏,
/// 候选 n-2..n+2 逐个逐字+整行识别,以置信与对齐选优,不硬猜。
pub fn ocr_line(img: &Img, b: BBox, accel: &str) -> Result<OcrLine, String> {
    if let Some(r) = ocr_plate(img, b, accel) {
        if r.conf >= 0.55 { return Ok(r); }
    }
    let (cells0, _) = segment_cells(img, b);
    let est = cells0.len() as i32;
    let mut best: Option<(f32, OcrLine)> = None;
    for n in (est - 2).max(1)..=(est + 4).min(40) {
        let r = ocr_line_n(img, b, accel, Some(n as usize))?;
        if r.backend == "tesseract" { return Ok(r); }
        let cnt = r.text.chars().count() as i32;
        // 符号字(#/字母碎片)多为误识别,重罚;字数不对齐罚
        // ?/* 多为无法识别占位重罚;# 可能是办/公粘连碎片轻罚(构建18)
        let sym: f32 = r.text.chars().map(|c| if c=='?'||c=='*' {1.0}
            else if !c.is_alphanumeric() {0.35} else {0.0}).sum();
        let cjk = r.text.chars().filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c)).count() as f32;
        let score = r.conf - (n - est).abs() as f32 * 0.02
            - (cnt - n).abs() as f32 * 0.08 - sym * 0.60
            - (cnt - est).abs() as f32 * 0.18
            + if cjk >= 3.0 { 0.25 } else if cjk >= 2.0 { 0.10 } else { 0.0 };
        if std::env::var("SCANTEXT_DEBUG").is_ok() {
            eprintln!("[ocr] n={} text={} conf={:.3} score={:.3} cells={:?}", n, r.text, r.conf, score,
                r.chars.iter().map(|c| (c.text.clone(), (c.conf*100.0) as i32)).collect::<Vec<_>>());
        }
        if best.as_ref().map_or(true, |(bs, _)| score > *bs) {
            best = Some((score, r));
        }
        // 高置信且字数对齐直接采用,省推理
        if let Some((bs, br)) = &best {
            if *bs > 0.92 && br.text.chars().count() as i32 == est { break; }
        }
    }
    Ok(best.unwrap().1)
}
