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
                for (j, &v) in row.iter().enumerate() { if v > bv { bv = v; bi = j; } }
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
    let n0 = (extent / ink_h).round().clamp(1.0, 40.0) as i32;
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
        let score = valley * 2.0 + (pitch / ink_h - 1.0).abs() * 1.6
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
fn crop_alpha(img: &Img, cell: BBox, pad: i32, st: &crate::core::Style) -> Crop {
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
        let v = ((1.0 - a) * 255.0) as u8;
        rgb.push([v, v, v]);
    }}
    Crop { w, h, rgb }
}

/// 框选整行自动识别原文字。accel: auto|gpu|cpu。
fn ocr_line_n(img: &Img, b: BBox, accel: &str, force_n: Option<usize>) -> Result<OcrLine, String> {
    let (cells, st) = segment_cells_n(img, b, force_n);
    let n = cells.len();
    let pad = (st.ink.h / 8).clamp(2, 10);
    let line_box = BBox { x: cells[0].x, y: cells[0].y,
        w: cells[n-1].x + cells[n-1].w - cells[0].x, h: cells[0].h };
    // 变体批量: 整行[原图,alpha] + 逐字[原图,alpha]
    let mut crops = vec![crop_orig(img, line_box, pad), crop_alpha(img, line_box, pad, &st)];
    for c in &cells {
        crops.push(crop_orig(img, *c, pad));
        crops.push(crop_alpha(img, *c, pad, &st));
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
    // 逐字投票: 两变体取高置信;多字结果罚分(单字格应出一字)
    let mut chars: Vec<OcrChar> = Vec::new();
    for i in 0..n {
        let cands = [&res[2 + i * 2], &res[3 + i * 2]];
        let mut best: (String, f32) = (String::new(), 0.0);
        for (t, c) in cands {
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
    for (t, c) in [&res[0], &res[1]] {
        let cnt = t.chars().count();
        let score = if cnt == n { *c } else if cnt == 0 { 0.0 }
            else { c * (1.0 - (cnt as f32 - n as f32).abs() / (n as f32 + 2.0)) };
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
    Ok(OcrLine { text, conf, chars, backend, note })
}

/// 多候选字数投票: 切格估字数在发光小字/主行带裁剪时会偏,
/// 候选 n-2..n+2 逐个逐字+整行识别,以置信与对齐选优,不硬猜。
pub fn ocr_line(img: &Img, b: BBox, accel: &str) -> Result<OcrLine, String> {
    let (cells0, _) = segment_cells(img, b);
    let est = cells0.len() as i32;
    let mut best: Option<(f32, OcrLine)> = None;
    for n in (est - 2).max(1)..=(est + 2).min(40) {
        let r = ocr_line_n(img, b, accel, Some(n as usize))?;
        if r.backend == "tesseract" { return Ok(r); }
        let cnt = r.text.chars().count() as i32;
        // 符号字(#/字母碎片)多为误识别,重罚;字数不对齐罚
        let sym = r.text.chars().filter(|c| !c.is_alphanumeric()).count() as f32;
        let score = r.conf - (n - est).abs() as f32 * 0.02
            - (cnt - n).abs() as f32 * 0.08 - sym * 0.25;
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
