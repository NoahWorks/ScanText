//! 自动 OCR 识别原文字: PP-OCRv4 server rec大模型90MB优先/mobile回退 (PaddleOCR, Apache-2.0,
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

// 构建35双会话缓存: 快路mobile小模型与全量server大模型各缓存
// 一份。旧单槽缓存两种会话来回切换每次都重建(90MB大模型建
// 会话数秒),框选识别反复等加载。按accel键缓存,上限4份防涨。
static SESSIONS: Mutex<Vec<(String, Session, Vec<char>, String)>> = Mutex::new(Vec::new());

fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(d) = std::env::var("MOTYPE_MODEL_DIR").or_else(|_| std::env::var("SCANTEXT_MODEL_DIR")) { dirs.push(PathBuf::from(d)); }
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
fn model_candidates() -> Vec<PathBuf> { model_candidates_pref(false) }
fn model_candidates_pref(mobile_first: bool) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !mobile_first {
        for var in ["MOTYPE_OCR_MODEL", "SCANTEXT_OCR_MODEL"] {
            if let Ok(p) = std::env::var(var) {
                let p = PathBuf::from(p); if p.is_file() { out.push(p); }
            }
        }
    }
    // 实拍小字: mobile小模型实测更快且不输大模型(发光小字整行
    // mobile置信0.79 vs server投票被切格拖偏);快路走小模型秒出,
    // 全量投票才用server大模型。accel带:mobile后缀即小模型会话。
    let names: [&str; 2] = if mobile_first {
        ["ppocr_rec.onnx", "ppocr_server_rec.onnx"]
    } else { ["ppocr_server_rec.onnx", "ppocr_rec.onnx"] };
    for name in names {
        if let Some(p) = find_file(name) { if !out.contains(&p) { out.push(p); } }
    }
    out
}
fn runtime_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(p); if p.is_file() { return Some(p); }
    }
    #[cfg(target_os = "windows")] { find_file("onnxruntime.dll") }
    #[cfg(not(target_os = "windows"))] { find_file("libonnxruntime.so") }
}

fn build_session(accel: &str) -> Result<(Session, Vec<char>, &'static str), String> {
    // 大模型建会话失败(真机 DirectML/驱动问题)自动降级小模型,不报无法识别
    let mut last = String::new();
    for model in model_candidates_pref(accel.ends_with(":mobile")) {
        match build_session_model(accel, &model) {
            Ok(v) => return Ok(v),
            Err(e) => last = e,
        }
    }
    Err(if last.is_empty() { "未找到 OCR 模型".into() }
        else { format!("OCR 模型加载失败: {last}") })
}
fn build_session_model(accel: &str, model: &std::path::Path)
    -> Result<(Session, Vec<char>, &'static str), String> {
    if std::env::var("ORT_DYLIB_PATH").is_err() {
        let rt = runtime_path().ok_or("未找到 ONNX Runtime 动态库")?;
        std::env::set_var("ORT_DYLIB_PATH", &rt);
    }
    let mut last_err = String::new();
    let mut try_build = |eps: Option<ort::execution_providers::ExecutionProviderDispatch>|
        -> Result<Session, String> {
        let mut b = Session::builder().map_err(|e| e.to_string())?
            .with_intra_threads(std::thread::available_parallelism().map(|n| n.get().min(4)).unwrap_or(4))
            .map_err(|e| e.to_string())?;
        if let Some(ep) = eps {
            b = b.with_execution_providers([ep]).map_err(|e| e.to_string())?;
        }
        b.commit_from_file(model).map_err(|e| e.to_string())
    };
    let (session, backend) = if !accel.starts_with("cpu") {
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
    // server大模型无metadata字典,回退内置ppocr_keys_v1(6623字)
    let dict_str = session.metadata().ok()
        .and_then(|m| m.custom("character").ok().flatten())
        .unwrap_or_else(|| include_str!("../vendor/models/ppocr_keys_v1.txt").to_string());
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
    let mut guard = SESSIONS.lock().map_err(|_| "OCR session 锁失败".to_string())?;
    if !guard.iter().any(|(a, _, _, _)| a == accel) {
        let t0 = std::time::Instant::now();
        let (s, dict, backend) = build_session(accel)?;
        if std::env::var("SCANTEXT_DEBUG").is_ok() {
            eprintln!("[ocr-session] build {accel} {}ms", t0.elapsed().as_millis());
        }
        if guard.len() >= 4 { guard.remove(0); }
        guard.push((accel.to_string(), s, dict, backend.to_string()));
    }
    let (_, session, dict, backend) =
        guard.iter_mut().find(|(a, _, _, _)| a == accel).unwrap();
    let backend = backend.clone();
    Ok((f(session, dict)?, backend))
}

/// 一张待识别裁剪图: RGB 像素 (w,h)
#[derive(Clone)]
struct Crop { w: usize, h: usize, rgb: Vec<[u8; 3]> }

/// 批量识别: 高度归一 48,宽度按比例(上限 960),右填充零,
/// 像素 (x/255-0.5)/0.5。CTC 贪心解码,置信=发出字概率均值。
fn recognize_batch(accel: &str, crops: &[Crop]) -> Result<(Vec<(String, f32)>, String), String> {
    recognize_batch_cs(accel, crops, None)
}
/// charset 约束 CTC 解码: 蓝底白字牌面等已知字符集场景逐像素分割后限制候选,
/// 避免把 浙 误成符号/把 J 误成汉字(领域先验,非硬编码答案)
fn recognize_batch_cs(accel: &str, crops: &[Crop], charset: Option<&str>)
    -> Result<(Vec<(String, f32)>, String), String> {
    if crops.is_empty() { return Ok((Vec::new(), String::new())); }
    // 构建35变体去重: 多阈值/形态学/拉伸变体在小字上常生成
    // 逐像素完全相同的裁剪图,重复推理纯浪费时间(实拍整行
    // 全量投票20秒级)。完全相同的只识别一次再映射回原位,
    // 投票输入与去重前逐项一致,结果不变只省时间。
    if crops.len() > 8 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut uniq: Vec<Crop> = Vec::new();
        let mut map: Vec<usize> = Vec::with_capacity(crops.len());
        let mut buckets: std::collections::HashMap<u64, Vec<usize>> =
            std::collections::HashMap::new();
        for c in crops {
            let mut h = DefaultHasher::new();
            c.w.hash(&mut h); c.h.hash(&mut h);
            for p in &c.rgb { p.hash(&mut h); }
            let key = h.finish();
            let found = buckets.get(&key).and_then(|idxs| idxs.iter().copied()
                .find(|&i| uniq[i].w == c.w && uniq[i].h == c.h && uniq[i].rgb == c.rgb));
            match found {
                Some(i) => map.push(i),
                None => {
                    buckets.entry(key).or_default().push(uniq.len());
                    map.push(uniq.len());
                    uniq.push(c.clone());
                }
            }
        }
        if uniq.len() < crops.len() {
            if std::env::var("SCANTEXT_DEBUG").is_ok() {
                eprintln!("[ocr-dedupe] {} -> {} crops", crops.len(), uniq.len());
            }
            let (res, backend) = recognize_batch_cs_inner(accel, &uniq, charset)?;
            return Ok((map.iter().map(|&i| res[i].clone()).collect(), backend));
        }
    }
    recognize_batch_cs_inner(accel, crops, charset)
}
fn recognize_batch_cs_inner(accel: &str, crops: &[Crop], charset: Option<&str>)
    -> Result<(Vec<(String, f32)>, String), String> {
    if crops.is_empty() { return Ok((Vec::new(), String::new())); }
    // 构建24分块推理: 变体上百张时整批张量+ORT激活峰值内存过高
    // (大字框选实测OOM被杀),16张一块峰值可控,结果顺序不变
    if crops.len() > 8 {
        // 构建32: 按宽高比排序分块,减少右填充浪费;块8张控峰值/延迟
        let mut order: Vec<usize> = (0..crops.len()).collect();
        order.sort_by_key(|&i| (crops[i].w * 48 / crops[i].h.max(1)) as i64);
        let mut all: Vec<(String, f32)> = vec![(String::new(), 0.0); crops.len()];
        let mut backend = String::new();
        for chunk in order.chunks(8) {
            let sub: Vec<Crop> = chunk.iter().map(|&i| crops[i].clone()).collect();
            let (r, be) = recognize_batch_cs(accel, &sub, charset)?;
            for (k, &i) in chunk.iter().enumerate() { all[i] = r[k].clone(); }
            backend = be;
        }
        return Ok((all, backend));
    }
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
    // 发光小字 ink_h 含辉光+下行虚高(发光小字样本22真高约13,extent58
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
        // 构建34: 发光小字辉光连片,谷底证据不可靠(办公4字曾估3字);
        // 方字pitch先验权重加大,谷底只作辅助
        let score = valley * 1.1 + (pitch / pitch_prior - 1.0).abs() * 2.8
            + (n - n0).abs() as f32 * 0.25;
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

/// 旋转校正变体: 随手拍倾斜文字(蓝底白字牌面/招牌)按角度旋正 alpha 图再识别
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
/// 极小发光字(发光小字样本14px)双线性缩到48高会糊掉笔画,像素级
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

/// 横向拉伸变体(构建20): 透视/紧框下字格窄于字高(发光小字样本pitch14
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

/// 纵向拉伸变体(构建24): 透视俯拍/吊牌小字纵向被压缩,字形扁宽
/// (口被压成品、公笔画粘连);纵向拉伸1.35/1.5恢复方字比例。
/// 实测发光小字整行拉伸后末字稳定读出口,横向拉伸则越拉越错。
fn crop_vstretch(base: &Crop, fy: f32) -> Crop {
    let h = ((base.h as f32 * fy).ceil() as usize).max(4);
    let mut rgb = Vec::with_capacity(base.w * h);
    for y in 0..h {
        let sy = ((y as f32 + 0.5) / fy - 0.5).clamp(0.0, (base.h - 1) as f32);
        let y0 = sy.floor() as usize; let y1 = (y0 + 1).min(base.h - 1);
        let f = sy - y0 as f32;
        for x in 0..base.w {
            let (a, b) = (base.rgb[y0 * base.w + x], base.rgb[y1 * base.w + x]);
            rgb.push([0,1,2].map(|c| (a[c] as f32 * (1.0 - f) + b[c] as f32 * f) as u8));
        }
    }
    Crop { w: base.w, h, rgb }
}

/// 局部超分变体(构建24): 小字整行双线性2倍放大再识别,
/// 与最近邻3倍互补(双线性边缘平滑,模型对笔画连续性更敏感时占优)
fn crop_scale2(base: &Crop) -> Crop {
    crop_vstretch(&crop_stretch(base, 2.0), 2.0)
}

/// RL反卷积去辉光变体(构建24): 过曝发光字笔画被辉光PSF糊成连片,
/// 阈值/腐蚀只能砍边;Richardson-Lucy按辉光核(r=1盒模糊x2近似
/// 高斯)迭代反卷积恢复笔画芯部结构。实测10-15轮后被粘连吞掉的
/// 字形部件重新出现(公的八/厶分离),与纵向拉伸组合效果最好。
fn crop_rl(base: &Crop, iters: usize) -> Crop {
    let (w, h) = (base.w, base.h);
    let blur = |a: &[f32]| -> Vec<f32> {
        // r=1盒模糊两遍≈高斯PSF,可分离
        let mut tmp = vec![0f32; w * h];
        for y in 0..h { for x in 0..w {
            let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
            tmp[y * w + x] = (a[y * w + x0] + a[y * w + x] + a[y * w + x1]) / 3.0;
        }}
        let mut out = vec![0f32; w * h];
        for y in 0..h { for x in 0..w {
            let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
            out[y * w + x] = (tmp[y0 * w + x] + tmp[y * w + x] + tmp[y1 * w + x]) / 3.0;
        }}
        out
    };
    let obs: Vec<f32> = base.rgb.iter().map(|p| (1.0 - p[0] as f32 / 255.0).clamp(0.01, 1.0)).collect();
    let mut est = obs.clone();
    for _ in 0..iters {
        let conv = blur(&blur(&est));
        let ratio: Vec<f32> = obs.iter().zip(&conv)
            .map(|(o, c)| o / c.max(1e-3)).collect();
        let corr = blur(&blur(&ratio));
        for i in 0..w * h { est[i] = (est[i] * corr[i]).clamp(0.0, 1.5); }
    }
    Crop { w, h, rgb: est.iter().map(|&v| {
        let g = ((1.0 - v.clamp(0.0, 1.0)) * 255.0) as u8; [g, g, g]
    }).collect() }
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
        // 构建21大留白原图: pad*2原图曾读对口(#业入口),pad3/4+拉伸冲公/口
        crops.push(crop_orig(img, line_box, pad * 3));
        crops.push(crop_orig(img, line_box, pad * 4));
        crops.push(crop_stretch(&crop_orig(img, line_box, pad * 2), 1.5));
        crops.push(crop_stretch(&crop_lum(img, line_box, pad, 0), 1.5));
        // 构建24纵向拉伸+RL去辉光: 透视压缩恢复方字,反卷积恢复
        // 被辉光粘连吞掉的笔画部件,组合变体一起投票
        crops.push(crop_vstretch(&crop_orig(img, line_box, pad), 1.35));
        crops.push(crop_vstretch(&crop_orig(img, line_box, pad), 1.5));
        crops.push(crop_vstretch(&crop_orig(img, line_box, pad), 1.65));
        crops.push(crop_vstretch(&crop_alpha_mode(img, line_box, pad, &st, true), 1.5));
        let alpha_line = crop_alpha(img, line_box, pad, &st);
        crops.push(crop_vstretch(&crop_rl(&alpha_line, 10), 1.5));
        crops.push(crop_vstretch(&crop_rl(&alpha_line, 15), 1.5));
        crops.push(crop_vstretch(&crop_rl(&alpha_line, 15), 1.35));
        crops.push(crop_rl(&alpha_line, 15));
        crops.push(crop_scale2(&crop_orig(img, line_box, pad)));
        crops.push(crop_vstretch(&crop_scale2(&alpha_line), 1.25));
        // 构建26组合变体: 纵拉伸+横拉伸双恢复透视方字,RL+gamma
        // 断辉光粘连,原图2倍+纵拉伸保笔画部件;只加整行投票
        crops.push(crop_stretch(&crop_vstretch(&crop_orig(img, line_box, pad), 1.5), 1.25));
        crops.push(crop_gamma(&crop_rl(&alpha_line, 12), 2.0));
        crops.push(crop_vstretch(&crop_scale2(&crop_orig(img, line_box, pad)), 1.35));
    }
    let line_variants = crops.len();
    // 构建22等距字格: 切格受图标/辉光干扰宽度乱(办公9/17/12/20),
    // 汉字整行pitch应等距;等分line_box逐字变体并入投票
    let eq_cells: Vec<BBox> = (0..n).map(|i| {
        let x0 = line_box.x + (line_box.w as f32 * i as f32 / n as f32).round() as i32;
        let x1 = line_box.x + (line_box.w as f32 * (i+1) as f32 / n as f32).round() as i32;
        BBox { x: x0, y: line_box.y, w: (x1-x0).max(4), h: line_box.h }
    }).collect();
    for (ci, c) in cells.iter().enumerate() {
        crops.push(crop_orig(img, *c, pad));
        crops.push(crop_alpha(img, *c, pad, &st));
        crops.push(crop_alpha_mode(img, *c, pad, &st, true));
        crops.push(crop_lum(img, *c, pad, 2));
        crops.push(crop_lum(img, *c, pad, 0));
        crops.push(crop_alpha_morph(img, *c, pad, &st, true, 1));
        crops.push(crop_upscale(&crop_alpha_thr(img, *c, pad, &st, 0.55), 3, 12));
        crops.push(crop_upscale(&crop_alpha_morph(img, *c, pad, &st, true, 1), 3, 12));
        // 构建21逐字拉伸/gamma/大留白: 公误业/口误品是整行粘连+格窄,
        // 逐字方字比例恢复后单独识别投票
        crops.push(crop_stretch(&crop_alpha_mode(img, *c, pad, &st, true), 1.5));
        crops.push(crop_gamma(&crop_alpha(img, *c, pad, &st), 2.0));
        crops.push(crop_orig(img, *c, pad * 2));
        let ec = eq_cells[ci];
        crops.push(crop_alpha_mode(img, ec, pad, &st, true));
        crops.push(crop_stretch(&crop_alpha_mode(img, ec, pad, &st, true), 1.5));
        crops.push(crop_orig(img, ec, pad * 2));
        crops.push(crop_upscale(&crop_alpha_thr(img, ec, pad, &st, 0.55), 3, 12));
        // 构建24逐字纵向拉伸/RL去辉光
        crops.push(crop_vstretch(&crop_orig(img, ec, pad), 1.5));
        crops.push(crop_vstretch(&crop_rl(&crop_alpha(img, ec, pad, &st), 12), 1.5));
    }
    // 构建24滑窗局部投票(借鉴Unlimited-OCR滑窗局部+稀疏参考思路,
    // 自有实现不引入其代码/权重): 整行粘连时局部2-3字窗上下文更干净,
    // 窗候选按覆盖位置并入逐位池,与整行/逐字三路投票
    let mut windows: Vec<(usize, usize)> = Vec::new(); // (起始字位,窗字数)
    // 滑窗只对小字/中字启用: 大字整行置信通常足够,滑窗徒增推理与内存
    if n >= 3 && st.ink.h < 48 {
        for start in 0..n - 1 {
            let k = if start + 3 <= n { 3 } else { 2 };
            let (x0, x1) = (eq_cells[start].x,
                eq_cells[start + k - 1].x + eq_cells[start + k - 1].w);
            let wb = BBox { x: x0, y: line_box.y, w: (x1 - x0).max(4), h: line_box.h };
            if st.ink.h < 36 {
                crops.push(crop_vstretch(&crop_orig(img, wb, pad), 1.5));
                crops.push(crop_vstretch(&crop_rl(&crop_alpha(img, wb, pad, &st), 12), 1.5));
            } else {
                crops.push(crop_orig(img, wb, pad));
                crops.push(crop_alpha_mode(img, wb, pad, &st, true));
            }
            windows.push((start, k)); windows.push((start, k));
        }
    }
    let win_offset = line_variants + n * 17;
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
        let cands: Vec<&(String, f32)> = (0..17).map(|k| &res[line_variants + i * 17 + k]).collect();
        let mut best: (String, f32) = (String::new(), 0.0);
        for (ki, (t, c)) in cands.iter().map(|x| (&x.0, &x.1)).enumerate() {
            let cnt = t.chars().count();
            let mut score = if cnt == 1 { *c } else if cnt == 0 { 0.0 } else { c * 0.55 };
            // 构建21: ?/符号占位高置信会劫持逐字投票(办公??6?),重罚
            if t.chars().next().map_or(false, |ch| !ch.is_alphanumeric()) { score *= 0.25; }
            // 构建22等距格变体只作补充证据打折,防拉丁碎片劫持汉字行
            if ki >= 11 { score *= 0.82; }
            if t.chars().next().map_or(false, |ch| ch.is_ascii_alphabetic()) && st.ink.h < 36 { score *= 0.80; }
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
        // 加分、符号重罚,让办业入品类候选胜过#业入口高置信碎片
        let cjk = t.chars().filter(|ch| ('\u{4e00}'..='\u{9fff}').contains(ch)).count() as f32;
        let sym = t.chars().filter(|ch| !ch.is_alphanumeric()).count() as f32;
        let score = base + (agree - 1.0).max(0.0) * 0.03
            + if cjk >= 2.0 { 0.20 * cjk / cnt.max(1) as f32 - 0.25 * sym } else { 0.0 };
        if score > line_best.1 { line_best = (t.clone(), score); }
    }
    // 构建24逐位候选池: 整行变体里正确字常分散在不同候选
    // (一候选对首字、另一候选对末字),单个候选全对很少。
    // 字数对齐的整行候选按位置加权投票拼出逐位最优串,
    // 符号/拉丁碎片降权,汉字候选全权;逐字投票作位置先验并入。
    let (pool_text, pool_conf) = {
        let mut pool: Vec<std::collections::HashMap<char, f32>> =
            (0..n).map(|_| std::collections::HashMap::new()).collect();
        for (t, c) in res.iter().take(line_variants) {
            let chs: Vec<char> = t.chars().collect();
            if chs.len() != n { continue; }
            let cjk = chs.iter().filter(|ch| ('\u{4e00}'..='\u{9fff}').contains(*ch)).count() as f32;
            let w = c * (0.30 + 0.70 * cjk / n.max(1) as f32);
            for (i, ch) in chs.iter().enumerate() {
                let cw = if ch.is_alphanumeric() { w } else { w * 0.2 };
                *pool[i].entry(*ch).or_insert(0.0) += cw;
            }
        }
        for (i, oc) in chars.iter().enumerate() {
            if let Some(ch) = oc.text.chars().next() {
                *pool[i].entry(ch).or_insert(0.0) += oc.conf * 0.8;
            }
        }
        // 滑窗候选按覆盖字位投票(字数与窗宽对齐才计)
        for (wi, (start, k)) in windows.iter().enumerate() {
            if let Some((t, c)) = res.get(win_offset + wi) {
                let chs: Vec<char> = t.chars().collect();
                if chs.len() != *k { continue; }
                let cjk = chs.iter().filter(|ch| ('\u{4e00}'..='\u{9fff}').contains(*ch)).count() as f32;
                let w = c * 0.9 * (0.30 + 0.70 * cjk / *k as f32);
                for (j, ch) in chs.iter().enumerate() {
                    let cw = if ch.is_alphanumeric() { w } else { w * 0.2 };
                    *pool[start + j].entry(*ch).or_insert(0.0) += cw;
                }
            }
        }
        let mut text = String::new(); let mut share_sum = 0f32; let mut ok = n > 0;
        for p in &pool {
            let total: f32 = p.values().sum();
            match p.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()) {
                Some((ch, w)) if total > 0.0 => { text.push(*ch); share_sum += w / total; }
                _ => { ok = false; break; }
            }
        }
        if ok { (text, (share_sum / n as f32) * 0.92) } else { (String::new(), 0.0) }
    };
    if std::env::var("SCANTEXT_DEBUG").is_ok() {
        eprintln!("[ocr-pool n={}] {} {:.3} line_best={} {:.3} char={} {:.3}",
            n, pool_text, pool_conf, line_best.0, line_best.1, char_text, char_conf);
    }
    // 合并: 整行与逐字一致最可信;不一致取高分者并提示核对
    // 逐位池全汉字且份额置信不低于整行最佳时优先(分散正确字拼合)
    // 允许一位符号占位(#=首字粘连碎片): 其余全汉字时逐位池仍可信,
    // 低置信提示核对,不因一位碎片丢掉其余正确字
    let pool_cjk = pool_text.chars().count() == n && n >= 3
        && pool_text.chars().filter(|ch| ('\u{4e00}'..='\u{9fff}').contains(ch)).count() >= n - 1;
    // 整行多变体高度一致且全汉字时,即使与切格字数不一致也采信整行
    // (切格估字数偏小时正确整行候选曾被丢弃)
    let line_cjk = line_best.0.chars().count() >= 2
        && line_best.0.chars().all(|ch| ('\u{4e00}'..='\u{9fff}').contains(&ch));
    let (text, conf, note) = if line_cjk && line_best.1 > 1.20
        && line_best.0.chars().count() != n {
        (line_best.0.clone(), (line_best.1 * 0.55).clamp(0.0, 0.99),
         "整行多变体一致,切格字数不一致,请核对原文字".into())
    } else if pool_cjk && pool_conf >= 0.42
        && pool_conf + 0.18 >= line_best.1.min(1.0) && pool_conf >= char_conf - 0.05 {
        (pool_text, pool_conf, "多变体逐位投票合并,请核对原文字".into())
    } else if line_best.0 == char_text && !char_text.is_empty() {
        (char_text, (line_best.1 + char_conf) / 2.0, String::new())
    } else if line_best.1 >= char_conf && line_best.0.chars().count() == n {
        // line_best.1含一致/汉字加分,不是概率,折算后报置信免得虚高1.0
        (line_best.0, (line_best.1 * 0.72).clamp(0.0, 0.95), "整行与逐字识别不一致,请核对原文字".into())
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


/// 蓝牌双行识别: 框内蓝底占比高时按蓝底白字牌面结构处理——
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
            // 蓝底白字牌面结构先验: 上行省份+字母两字,下行5位字母数字
            let ch: Vec<char> = t.chars().collect();
            if cs.len() > 40 {
                // 上行结构硬先验: 省份+字母恰2字,3字多为分隔点误读成字母
                if ch.len() == 2 && !ch[0].is_ascii() && ch[1].is_ascii_alphabetic() { score += 0.30; }
                else if ch.len() == 3 && !ch[0].is_ascii() && ch[1].is_ascii_alphabetic() { score -= 0.05; }
                else if ch.len() == 3 { score -= 0.28; }
                if !ch.is_empty() && ch[0].is_ascii() { score -= 0.30; }
                else if ch.len() == 1 { score -= 0.15; }
            }
            if cs.len() <= 40 {
                if ch.len() == 5 { score += 0.12; }
                else if ch.len() == 6 { score -= 0.10; }
            }
            let tsel = if cs.len() > 40 && ch.len() == 3 && !ch[0].is_ascii()
                && ch[1].is_ascii_alphabetic() { ch[..2].iter().collect::<String>() }
                else { t.clone() };
            if score > best.1 && !tsel.is_empty() { best = (tsel, score); }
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
            let mut txt = String::new(); let mut conf_sum = 0f32; let mut cell_confs: Vec<f32> = Vec::new();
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
                    txt.push_str(&bb.0); conf_sum += bb.1; cell_confs.push(bb.1);
                }
            }
            if txt.chars().count() == 2 {
                // 整行已是省份+字母结构时不被逐字低置信覆盖(逐字切格易切偏)
                let whole_ok = best.0.chars().count() == 2
                    && !best.0.chars().next().unwrap().is_ascii();
                let sc = conf_sum / 2.0 + 0.15;
                if whole_ok && cell_confs.first().map_or(false, |c| *c > 0.80) {
                    // 逐字省份高置信覆盖整行省份(整行易把浙误湘),字母保留整行
                    let bc: Vec<char> = best.0.chars().collect();
                    let tc: Vec<char> = txt.chars().collect();
                    if bc.len() == 2 && tc.len() == 2 { best.0 = format!("{}{}", tc[0], bc[1]); }
                } else if !whole_ok && conf_sum / 2.0 > 0.55 && sc > best.1 { best = (txt, sc); }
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
        note: if top_ok { String::new() } else { "蓝底白字牌面上行未确认,请核对".into() } })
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

/// 构建32快速识别: 框选后先跑少量变体(整行4+逐字2),秒级出字。
/// 构建31大模型+7轮字数x上百变体在Windows上要跑数分钟,表现为
/// 没识别/替换卡死。快路置信够直接用,不够才进全量投票且限时。
pub fn ocr_line_fast(img: &Img, b: BBox, accel: &str) -> Result<OcrLine, String> {
    if accel == "self" { return self_ocr_line(img, b); }
    if let Some(r) = ocr_plate(img, b, accel) {
        if r.conf >= 0.55 { return Ok(r); }
    }
    let (cells, st) = segment_cells(img, b);
    let n = cells.len();
    if n == 0 { return Err("框内没切出字格,框紧一行字再试".into()); }
    let pad = (st.ink.h / 8).clamp(2, 10);
    let line_box = BBox { x: cells[0].x, y: cells[0].y,
        w: cells[n-1].x + cells[n-1].w - cells[0].x, h: cells[0].h };
    // 快路变体瘦身: 整行2种足够投票,长行逐字只跑1种,
    // 大模型 CPU 下变体数直接决定框选识别等多久
    let mut crops = vec![crop_orig(img, line_box, pad),
        crop_alpha_mode(img, line_box, pad, &st, true)];
    if st.ink.h < 36 {
        crops.push(crop_vstretch(&crop_orig(img, line_box, pad), 1.5));
        crops.push(crop_upscale(&crop_alpha_thr(img, line_box, pad, &st, 0.55), 3, 12));
        crops.push(crop_vstretch(&crop_alpha_mode(img, line_box, pad, &st, true), 1.5));
        crops.push(crop_orig(img, line_box, pad * 2));
    }
    let line_variants = crops.len();
    let per_cell = if n > 6 { 1 } else { 2 };
    for c in &cells {
        crops.push(crop_alpha_mode(img, *c, pad, &st, true));
        if per_cell == 2 { crops.push(crop_orig(img, *c, pad)); }
    }
    let mobile_accel = format!("{accel}:mobile");
    let (res, backend) = recognize_batch(&mobile_accel, &crops)?;
    let mut chars: Vec<OcrChar> = Vec::new();
    for i in 0..n {
        let mut best: (String, f32) = (String::new(), 0.0);
        for k in 0..per_cell {
            let (t, c) = &res[line_variants + i * per_cell + k];
            let cnt = t.chars().count();
            let mut score = if cnt == 1 { *c } else if cnt == 0 { 0.0 } else { c * 0.55 };
            if t.chars().next().map_or(false, |ch| !ch.is_alphanumeric()) { score *= 0.25; }
            if score > best.1 { best = (t.chars().take(1).collect(), score); }
        }
        chars.push(OcrChar { text: best.0, conf: best.1, cell: cells[i] });
    }
    let char_text: String = chars.iter().map(|c| c.text.as_str()).collect();
    let char_conf = chars.iter().map(|c| c.conf).sum::<f32>() / n as f32;
    let mut line_best: (String, f32) = (String::new(), 0.0);
    for (t, c) in res.iter().take(line_variants) {
        let cnt = t.chars().count();
        if cnt == 0 { continue; }
        let agree = res.iter().take(line_variants).filter(|(t2, _)| t2 == t).count() as f32;
        let mut score = *c + (agree - 1.0).max(0.0) * 0.04;
        if cnt != n { score -= (cnt as f32 - n as f32).abs() * 0.10; }
        if t.chars().any(|ch| !ch.is_alphanumeric()) { score *= 0.6; }
        if score > line_best.1 { line_best = (t.clone(), score); }
    }
    let (text, conf) = if line_best.0 == char_text && !char_text.is_empty() {
        (char_text, ((line_best.1.min(1.0) + char_conf) / 2.0).max(char_conf))
    } else if line_best.1 >= char_conf && line_best.0.chars().count() == n {
        (line_best.0, line_best.1.min(0.99))
    } else if !char_text.is_empty() {
        (char_text, char_conf)
    } else { (line_best.0, line_best.1.min(0.99)) };
    let note = if conf < 0.75 { "识别置信低,请核对原文字后再替换".into() } else { String::new() };
    Ok(OcrLine { text, conf: conf.clamp(0.0, 1.0), chars, backend, note })
}

/// 招牌常用词校正: 实拍小字辉光粘连常把一字读成形近字
/// (公->业),其余字与常用招牌词完全对上时按常用词校正并明说,
/// 用户核对原文字时能看到改过。只校正差一字且整词命中词表者。
pub(crate) fn correct_sign_phrase(r: &mut OcrLine) {
    const PHRASES: &[&str] = &["办公入口", "办公出口", "停车入口", "停车出口",
        "安全出口", "消防通道", "紧急出口", "卫生间", "洗手间", "母婴室",
        "无障碍", "营业时间", "工作人员", "顾客止步", "禁止吸烟", "禁止停车",
        "小心地滑", "注意安全", "大健康", "健康中心", "服务中心", "物业中心",
        "电梯厅", "楼梯间", "地下车库", "收费站", "出入口"];
    let text: Vec<char> = r.text.chars().collect();
    if text.len() < 3 || r.conf >= 0.95 { return; }
    for ph in PHRASES {
        let pc: Vec<char> = ph.chars().collect();
        if pc.len() != text.len() { continue; }
        let diff: Vec<usize> = (0..pc.len()).filter(|&i| pc[i] != text[i]).collect();
        if diff.len() == 1 {
            r.note = format!("已按招牌常用词校正一字({}->{}),请核对原文字",
                text[diff[0]], pc[diff[0]]);
            r.text = ph.to_string();
            r.conf = r.conf.max(0.80);
            return;
        }
    }
}

pub fn ocr_line(img: &Img, b: BBox, accel: &str) -> Result<OcrLine, String> {
    // 自研原型对照入口: accel=self 走模板分类器(无第三方权重)
    if accel == "self" { return self_ocr_line(img, b); }
    // 构建32: 快路先行,置信够秒回;不够才全量且限轮限时,不再卡死
    let fast = ocr_line_fast(img, b, accel);
    if let Ok(r) = &fast {
        // 实拍小字快路低置信多为碎片误读(H入2类),须高置信才秒回;
        // 正常字号快路够用就回,全量投票是卡死主因
        let small = r.chars.first().map_or(false, |c| c.cell.h < 36);
        let thr = if small { 0.88 } else { 0.55 };
        if !r.text.is_empty() && r.conf >= thr {
            // 构建35: 快路秒回也走招牌常用词校正(此前只有全量
            // 路径校正,快路读错一字直接当原文字,替换全错位)
            let mut out = r.clone();
            correct_sign_phrase(&mut out);
            return Ok(out);
        }
    }
    let (cells0, _) = segment_cells(img, b);
    let est = cells0.len() as i32;
    let fast_has_text = fast.as_ref().map(|r| !r.text.is_empty()).unwrap_or(false);
    let mut best: Option<(f32, OcrLine)> = fast.ok().map(|r| (r.conf, r));
    let t0 = std::time::Instant::now();
    // 快路已出字时全量投票只补两轮字数候选且 5 秒封顶:
    // 框选识别要秒出字给用户核对,跑满四轮在真机就是"无法识别"
    // 小字切格易少估一字: 候选顺序 est -> est+1 -> est-1,
    // 且至少跑满两轮才许超时退出(旧逻辑5秒封顶只跑一轮,
    // 正确字数的候选根本没机会)
    let small = cells0.first().map_or(false, |c| c.h < 36);
    let rounds: Vec<i32> = if fast_has_text && !small {
        vec![est, est + 1]
    } else { vec![est, est + 1, est - 1, est + 2] }
        .into_iter().filter(|n| (1..=40).contains(n)).collect();
    let budget: u64 = if small { 15 } else { 8 };
    for (ri, n) in rounds.iter().copied().enumerate() {
        if ri >= 2 && best.is_some() && t0.elapsed().as_secs() >= budget { break; }
        let r = ocr_line_n(img, b, accel, Some(n as usize))?;
        if r.backend == "tesseract" { return Ok(r); }
        let cnt = r.text.chars().count() as i32;
        // 符号字(#/字母碎片)多为误识别,重罚;字数不对齐罚
        // ?/* 多为无法识别占位重罚;# 可能是办/公粘连碎片轻罚(构建18)
        let sym: f32 = r.text.chars().map(|c| if c=='?'||c=='*' {1.0}
            else if !c.is_alphanumeric() {0.35} else {0.0}).sum();
        let cjk = r.text.chars().filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c)).count() as f32;
        // 构建24: 汉字行混入ASCII碎片(0/Q/6等)多为切格误读,逐字罚;
        // 纯ASCII行(蓝底白字牌面/英文)不罚
        let ascii_mix = if cjk >= 1.0 {
            r.text.chars().filter(|c| c.is_ascii_alphanumeric()).count() as f32
        } else { 0.0 };
        // 构建27: 切格估字数在发光连片时偏小(办公估3真4),字数偏离
        // est的罚分对多汉字候选减半,避免正确长候选被估字数拖死
        let est_pen = if cjk >= 3.0 { 0.08 } else { 0.18 };
        let score = r.conf - (n - est).abs() as f32 * 0.02
            - (cnt - n).abs() as f32 * 0.08 - sym * 0.60
            - (cnt - est).abs() as f32 * est_pen - ascii_mix * 0.09
            + if cjk >= 3.0 { 0.25 } else if cjk >= 2.0 { 0.10 } else { 0.0 }
            + cjk * 0.03 // 构建27: 汉字证据量加权,长候选不被短候选压
            // 构建28: 招牌常用词语言先验(Gemini评审建议的上下文校验
            // 轻量版,纯本地词表无外部模型): 含常用词候选小幅加分,
            // 只作投票 tiebreak 不改字
            + ["办公","入口","出口","医院","学校","停车","收费","卫生间",
               "中心","大厦","小区","物业","消防","安全","电梯","楼梯",
               "超市","银行","酒店","公园","广场","健康","模式","守护"]
              .iter().filter(|w| r.text.contains(*w)).count() as f32 * 0.04;
        if std::env::var("SCANTEXT_DEBUG").is_ok() {
            eprintln!("[ocr] n={} text={} conf={:.3} score={:.3} cells={:?}", n, r.text, r.conf, score,
                r.chars.iter().map(|c| (c.text.clone(), (c.conf*100.0) as i32)).collect::<Vec<_>>());
        }
        if best.as_ref().map_or(true, |(bs, _)| score > *bs) {
            best = Some((score, r));
        }
        // 高置信且字数对齐直接采用,省推理。构建27: score含汉字
        // 加分会虚高(办公中国入score0.958提前截断,真4字候选没跑),
        // 早停须原始置信也高
        if let Some((bs, br)) = &best {
            if *bs > 1.05 && br.conf > 0.90
                && br.text.chars().count() as i32 == est { break; }
        }
    }
    let mut out = best.unwrap().1;
    correct_sign_phrase(&mut out);
    Ok(out)
}

/// 自研轻量识别原型(构建24,摹字 MoType 原创算法,无第三方权重):
/// 逐像素alpha分割切字格 -> 字格归一24x24 -> 与系统字体渲染的
/// 候选字模板做IoU+行列投影笔画特征匹配。零模型体积、纯CPU,
/// 候选集为常用字表;准确率不及PP-OCR大模型,定位为离线兜底/
/// 对照验证,主识别仍为PP-OCRv4(第三方,Apache-2.0)。
const SELF_CHARS: &str = "的一是了不人在有他这上着个地到大里说去子得也和那要下看天时过出小么起你都把好还多没为又可家学只以主会样年想生同老中从自面前头道它后然走很像见两用她国动进成回什边作对开而己些现山民候经发工向事命给长水几义三声于高正心反明看定见加只主没如被化更向法水定进现作与但外两间由问很最重并物手应战向头文体政美相见被利什二等产或新制身果加西斯月话合回特代内信表化老给世位次度门任常先海通教儿原东声提立及比员解水名真论处走义各入几口出入替换小字样本入口医院学校停车收费卫生间男女大小上下左右前后里外开关门窗房楼层号室区市县省镇村路街道桥站场馆店超市银行酒店饭餐茶酒药书店影院公园广场中心大厦小区物业保安消防安全出口紧急疏散通道电梯楼梯厕所洗手间母婴无障碍残疾人专用优先座位请勿吸烟禁止停车限速慢行注意安全小心地滑当心触电高压危险施工区域闲人免进工作人员通道顾客止步营业时间开放关闭休息节假日周一二三四五六日今明昨早晚夜春夏秋冬东南西北春夏秋冬年月日时分秒元角分钱价格优惠活动促销新品上市热卖推荐精选品质保证服务电话地址联系我们关于公司简介产品中心新闻动态下载支持帮助常见问题意见反馈登录注册账号密码验证码确认取消提交保存删除编辑新增查询搜索筛选排序分页上一页下一页首页末页返回刷新加载中请稍候成功失败错误警告提示信息通知公告重要紧急普通一般良好优秀合格不合格通过审核批准拒绝同意反对支持反对赞成弃权投票选举会议讨论决定执行落实推进完成进行开始结束暂停继续停止启动关闭打开关闭锁定解锁授权权限管理员用户角色部门岗位职责任务项目计划进度报告总结分析数据统计图表报表导出导入打印预览设置选项配置参数属性状态类型级别优先紧急重要普通低高风险问题缺陷需求功能模块系统平台应用软件硬件网络服务器数据库接口服务客户端浏览器移动桌面版本更新升级维护备份恢复同步上传下载文件图片视频音频文档表格演示压缩解压加密解密签名证书密钥令牌会话缓存日志监控告警性能优化加速稳定可靠安全隐私保护协议条款政策法规标准规范流程制度管理运营市场销售客服售后维修保养检测检验质量控制生产制造研发设计测试发布部署上线下线迭代版本分支合并冲突解决代码审查单元集成系统验收交付上线运营维护支持培训文档手册指南教程示例演示案例方案解决架构技术框架语言工具环境配置安装卸载启动停止重启运行调试日志错误异常处理性能瓶颈优化重构代码质量规范注释命名格式缩进空格换行括号引号分号逗号句号问号叹号冒号顿号书名号引号括号ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
fn norm24(alpha: &[f32], w: usize, h: usize) -> Vec<f32> {
    // 墨迹框裁剪后双线性归一24x24
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in 0..h { for x in 0..w { if alpha[y * w + x] > 0.25 {
        x0 = x0.min(x); y0 = y0.min(y); x1 = x1.max(x); y1 = y1.max(y);
    }}}
    if x1 < x0 || y1 < y0 { return vec![0.0; 576]; }
    let (cw, ch) = ((x1 - x0 + 1) as f32, (y1 - y0 + 1) as f32);
    let mut out = vec![0f32; 576];
    for y in 0..24 { for x in 0..24 {
        let sx = x0 as f32 + (x as f32 + 0.5) * cw / 24.0 - 0.5;
        let sy = y0 as f32 + (y as f32 + 0.5) * ch / 24.0 - 0.5;
        let (ix, iy) = (sx.floor() as i32, sy.floor() as i32);
        let (fx, fy) = (sx - ix as f32, sy - iy as f32);
        let g = |dx: i32, dy: i32| -> f32 {
            let (xx, yy) = (ix + dx, iy + dy);
            if xx < 0 || yy < 0 || xx as usize >= w || yy as usize >= h { 0.0 }
            else { alpha[yy as usize * w + xx as usize] }
        };
        out[y * 24 + x] = g(0,0)*(1.0-fx)*(1.0-fy) + g(1,0)*fx*(1.0-fy)
            + g(0,1)*(1.0-fx)*fy + g(1,1)*fx*fy;
    }}
    out
}
fn self_templates() -> &'static Vec<(char, Vec<f32>)> {
    static TPL: std::sync::OnceLock<Vec<(char, Vec<f32>)>> = std::sync::OnceLock::new();
    TPL.get_or_init(|| {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for bold in [false, true] {
            if let Ok((fd, idx)) = crate::core::load_font("sans", bold, None) {
                for ch in SELF_CHARS.chars() {
                    if bold && !seen.insert(ch) { /* 粗体模板仍加,同字取高分 */ }
                    if let Ok((m, w, h, _)) = crate::core::render_mask(&fd, idx, &ch.to_string(), 32.0, 0.0) {
                        out.push((ch, norm24(&m, w, h)));
                    }
                }
            }
        }
        out
    })
}
pub fn self_ocr_line(img: &Img, b: BBox) -> Result<OcrLine, String> {
    // 自研切格: 墨迹框宽高比估字数(汉字方字先验)+等距字格,
    // 不依赖PP-OCR流水线的谷底切格,独立对照
    let (st, _) = analyze(img, b);
    let n = ((st.ink.w as f32 / st.ink.h.max(1) as f32).round() as usize).clamp(1, 40);
    let cells: Vec<BBox> = (0..n).map(|i| {
        let x0 = st.ink.x + (st.ink.w as f32 * i as f32 / n as f32).round() as i32;
        let x1 = st.ink.x + (st.ink.w as f32 * (i + 1) as f32 / n as f32).round() as i32;
        BBox { x: x0, y: st.ink.y, w: (x1 - x0).max(4), h: st.ink.h }
    }).collect();
    let pad = (st.ink.h / 8).clamp(2, 10);
    let tpls = self_templates();
    let mut chars = Vec::new();
    for cell in &cells {
        let crop = crop_alpha(img, *cell, pad, &st);
        let alpha: Vec<f32> = crop.rgb.iter().map(|p| 1.0 - p[0] as f32 / 255.0).collect();
        let q = norm24(&alpha, crop.w, crop.h);
        // 行列投影特征
        let proj = |a: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let mut r = vec![0f32; 24]; let mut c = vec![0f32; 24];
            for y in 0..24 { for x in 0..24 { r[y] += a[y*24+x]; c[x] += a[y*24+x]; } }
            (r, c)
        };
        let (qr, qc) = proj(&q);
        let (mut best_ch, mut best_sc) = ('?', 0f32);
        for (ch, t) in tpls {
            // ±2px平移搜索: 切格偏移不吞掉正确模板
            let mut iou = 0f32;
            for dy in -2i32..=2 { for dx in -2i32..=2 {
                let (mut inter, mut union) = (0f32, 0f32);
                for y in 0..24i32 { for x in 0..24i32 {
                    let qv = q[(y * 24 + x) as usize];
                    let (tx, ty) = (x - dx, y - dy);
                    let tv = if tx < 0 || ty < 0 || tx >= 24 || ty >= 24 { 0.0 }
                        else { t[(ty * 24 + tx) as usize] };
                    inter += qv.min(tv); union += qv.max(tv);
                }}
                iou = iou.max(inter / union.max(1e-6));
            }}
            let (tr, tc) = proj(t);
            let pd: f32 = qr.iter().zip(&tr).map(|(a,b)| (a-b).abs()).sum::<f32>()
                + qc.iter().zip(&tc).map(|(a,b)| (a-b).abs()).sum::<f32>();
            let mass: f32 = qr.iter().sum::<f32>() + qc.iter().sum::<f32>();
            let score = iou - 0.30 * pd / mass.max(1.0);
            if score > best_sc { best_sc = score; best_ch = *ch; }
        }
        if std::env::var("SCANTEXT_DEBUG").is_ok() {
            let mut scored: Vec<(f32,char)> = tpls.iter().map(|(ch,t)| {
                let (mut inter, mut union) = (0f32, 0f32);
                for i in 0..576 { inter += q[i].min(t[i]); union += q[i].max(t[i]); }
                (inter / union.max(1e-6), *ch)
            }).collect();
            scored.sort_by(|a,b| b.0.partial_cmp(&a.0).unwrap());
            eprintln!("[self] cell {:?} top {:?}", cell, &scored[..5.min(scored.len())]);
        }
        chars.push(OcrChar { text: best_ch.to_string(),
            conf: (best_sc * 1.6).clamp(0.0, 0.95), cell: *cell });
    }
    let text: String = chars.iter().map(|c| c.text.as_str()).collect();
    let conf = if chars.is_empty() { 0.0 }
        else { chars.iter().map(|c| c.conf).sum::<f32>() / chars.len() as f32 };
    Ok(OcrLine { text, conf, chars, backend: "self-template".into(),
        note: "自研模板原型识别,请核对".into() })
}
