//! 多模型交叉引擎(构建42):统一调度/选路/融合/回退。
//! 路线:原字形复用 > 偏旁拼接 > 神经ONNX(combo77) > 16网格TPS >
//! 旧6网格TPS > 字体直出。逐字质量门(Tversky+真人判别)选最佳,
//! 任一路线失败/权重缺失自动回退下一条,不卡死不毁图。
//! 神经权重:combo77 IoU钢笔0.4396 墨色MAE0.3283;基线模型
//! 偏移0.461px 零偏移率89.6%(Kaggle ONNX bundle,取回后放
//! vendor/models/motype_combo77.onnx + motype_baseline.onnx)。
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Route { GlyphReuse, Radical, Neural, Grid16, Grid6, Font }
impl Route {
    pub fn name(self) -> &'static str {
        match self { Route::GlyphReuse => "原字形复用", Route::Radical => "偏旁拼接",
            Route::Neural => "神经模型", Route::Grid16 => "16网格变形",
            Route::Grid6 => "6网格变形", Route::Font => "字体直出" }
    }
    /// 先验分:越像本人路线越高,质量门同分时优先
    pub fn prior(self) -> f32 {
        match self { Route::GlyphReuse => 0.30, Route::Radical => 0.18,
            Route::Neural => -0.05, Route::Grid16 => 0.08,
            Route::Grid6 => 0.04, Route::Font => 0.0 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tier { Low, Balanced, Extreme }
impl Tier {
    pub fn from_quality(q: &str) -> Tier {
        match q { "fluid" | "low" => Tier::Low, "extreme" => Tier::Extreme, _ => Tier::Balanced }
    }
    /// 分档跑哪些路线:低配只跑便宜的,高配全跑交叉
    pub fn routes(self) -> &'static [Route] {
        match self {
            Tier::Low => &[Route::GlyphReuse, Route::Grid6, Route::Font],
            Tier::Balanced => &[Route::GlyphReuse, Route::Radical, Route::Neural, Route::Grid16, Route::Font],
            Tier::Extreme => &[Route::GlyphReuse, Route::Radical, Route::Neural, Route::Grid16, Route::Grid6, Route::Font],
        }
    }
}

pub struct Candidate { pub route: Route, pub alpha: Vec<f32> }

/// Tversky重叠:丢笔画(FN)罚重于多墨(FP),防变形摊没笔画
pub fn tversky(a: &[f32], orig: &[f32]) -> f32 {
    let (mut tp, mut fp, mut fn_) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(orig.iter()) {
        tp += x.min(*y); fp += (x - y).max(0.0); fn_ += (y - x).max(0.0);
    }
    tp / (tp + 0.35 * fp + 0.65 * fn_ + 1e-6)
}

/// 质量门选最佳:score=Tversky+0.35*真人判别+路线先验。
/// realness由调用方传入(hand::realness),引擎不耦合具体判别器。
pub fn pick_best(cands: Vec<Candidate>, orig: &[f32],
                 realness: impl Fn(&[f32]) -> f32) -> Option<(Route, Vec<f32>, f32)> {
    cands.into_iter().map(|c| {
        let s = tversky(&c.alpha, orig) + 0.35 * realness(&c.alpha) + c.route.prior();
        (c.route, c.alpha, s)
    }).max_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
}

/// 融合:两候选按权重取大保芯(主体实墨),边缘加权平均
pub fn fuse(a: &[f32], b: &[f32], wa: f32) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| {
        let avg = x * wa + y * (1.0 - wa);
        avg.max(x.min(*y)).clamp(0.0, 1.0)
    }).collect()
}

// ---------- 神经权重 bundle 发现与 ort 推理 ----------
pub const COMBO_MODEL: &str = "single_char_A_grid16_73.onnx";
pub const BASELINE_MODEL: &str = "template_baseline_76.onnx";

fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(d) = std::env::var("MOTYPE_MODEL_DIR") { dirs.push(PathBuf::from(d)); }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            dirs.push(p.join("models")); dirs.push(p.to_path_buf());
            if let Some(pp) = p.parent() { dirs.push(pp.join("models")); }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("vendor/models")); dirs.push(cwd.join("models")); dirs.push(cwd);
    }
    dirs
}
pub fn find_model(name: &str) -> Option<PathBuf> {
    search_dirs().into_iter().map(|d| d.join(name)).find(|p| p.is_file())
}
pub fn neural_available() -> bool { find_model(COMBO_MODEL).is_some() }
pub fn baseline_available() -> bool { find_model(BASELINE_MODEL).is_some() }

static STATUS: Mutex<String> = Mutex::new(String::new());
pub fn status() -> String {
    let s = STATUS.lock().map(|s| s.clone()).unwrap_or_default();
    if !s.is_empty() { return s; }
    match (neural_available(), baseline_available()) {
        (true, true) => "神经模型+基线模型已接入".into(),
        (true, false) => "神经模型已接入,基线走规则吸附".into(),
        _ => "神经权重未到位,走CPU多模型交叉(16网格/偏旁/原字形)".into(),
    }
}
fn set_status(s: String) { if let Ok(mut g) = STATUS.lock() { *g = s; } }

/// 神经推理接口:输入单字alpha+风格向量[倾斜,笔画,字距,宽高比,波动],
/// 输出变形后alpha。权重缺失/形状不符/推理失败返回Err,上层回退
/// Grid16,不冒充。bundle取回后按其输入输出名对接(默认alpha/style->alpha)。
pub fn neural_warp(alpha: &[f32], w: usize, h: usize, style: [f32; 5], accel: &str)
    -> Result<Vec<f32>, String> {
    let model = find_model(COMBO_MODEL)
        .ok_or_else(|| "神经权重未到位".to_string())?;
    use ort::execution_providers::{CUDAExecutionProvider, DirectMLExecutionProvider};
    use ort::session::Session;
    use ort::value::Tensor;
    let mut session = None;
    if accel != "cpu" {
        for ep in [DirectMLExecutionProvider::default().build().error_on_failure(),
                   CUDAExecutionProvider::default().build().error_on_failure()] {
            if let Ok(b) = Session::builder() {
                if let Ok(b) = b.with_execution_providers([ep]) {
                    if let Ok(s) = b.commit_from_file(&model) { session = Some(s); break; }
                }
            }
        }
    }
    let mut session = match session {
        Some(s) => s,
        None => Session::builder().map_err(|e| e.to_string())?
            .commit_from_file(&model).map_err(|e| e.to_string())?,
    };
    // manifest规格: glyph/dist [1,1,96,96], params [1,28] -> pred [1,1,96,96]
    let resize = |src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize| -> Vec<f32> {
        (0..dh).flat_map(|y| (0..dw).map(move |x| {
            let sx = (x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5;
            let sy = (y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5;
            let (x0, y0) = (sx.floor() as i32, sy.floor() as i32);
            let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
            let g = |xx: i32, yy: i32| src[yy.clamp(0, sh as i32 - 1) as usize * sw
                + xx.clamp(0, sw as i32 - 1) as usize];
            g(x0, y0) * (1.0 - fx) * (1.0 - fy) + g(x0 + 1, y0) * fx * (1.0 - fy)
                + g(x0, y0 + 1) * (1.0 - fx) * fy + g(x0 + 1, y0 + 1) * fx * fy
        })).collect()
    };
    let glyph = resize(alpha, w, h, 96, 96);
    // 距离变换近似:墨内深度(两遍chamfer),归一化
    let mut dist: Vec<f32> = glyph.iter().map(|&a| if a > 0.3 { 1e3 } else { 0.0 }).collect();
    for _ in 0..2 {
        for y in 0..96 { for x in 0..96 { let i = y * 96 + x;
            if dist[i] > 0.0 {
                let m = [if x > 0 { dist[i - 1] } else { 0.0 },
                         if y > 0 { dist[i - 96] } else { 0.0 }].iter()
                    .cloned().fold(1e3f32, f32::min);
                dist[i] = dist[i].min(m + 1.0);
            } } }
        for y in (0..96).rev() { for x in (0..96).rev() { let i = y * 96 + x;
            if dist[i] > 0.0 {
                let m = [if x < 95 { dist[i + 1] } else { 0.0 },
                         if y < 95 { dist[i + 96] } else { 0.0 }].iter()
                    .cloned().fold(1e3f32, f32::min);
                dist[i] = dist[i].min(m + 1.0);
            } } }
    }
    for d in dist.iter_mut() { *d = (*d / 8.0).clamp(0.0, 1.0); }
    // params28: 倾斜/宽高/纵缩/平移/笔画/墨色/笔压梯度/DCT骨架(未知维填0)
    let mut params = vec![0f32; 28];
    params[0] = (style[0] / 15.0).clamp(-0.3, 0.3); let _ = style;
    let g = Tensor::from_array(([1usize, 1, 96, 96], glyph)).map_err(|e| e.to_string())?;
    let d = Tensor::from_array(([1usize, 1, 96, 96], dist)).map_err(|e| e.to_string())?;
    let p = Tensor::from_array(([1usize, 28], params)).map_err(|e| e.to_string())?;
    let out = session.run(ort::inputs!["glyph" => g, "dist" => d, "params" => p])
        .map_err(|e| e.to_string())?;
    let (_, data) = out[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
    if data.len() != 96 * 96 {
        return Err(format!("神经输出形状不符 {}", data.len()));
    }
    set_status("神经模型已接入并推理".into());
    Ok(resize(data, 96, 96, w, h).iter().map(|v| v.clamp(0.0, 1.0)).collect())
}

// ---------- 构建41:全部神经模型注册与推理 ----------
// 修复包82共7模型:combo76基线/combo77三件套/combo74修复三件套;
// Retinex包79:retinex_skeleton+patchgan纹理。加上73单字16网格,
// 交叉引擎共10个自研神经模型,逐项核对都在包内(models/)。
pub const ALL_MODELS: &[&str] = &[
    "single_char_A_grid16_73.onnx",
    "combo74_style_encoder.onnx", "combo74_generator.onnx",
    "combo74_discriminator.onnx",
    "combo77_style_encoder48.onnx", "combo77_generator.onnx",
    "combo77_discriminator.onnx",
    "template_baseline_76.onnx",
    "retinex_skeleton_79.onnx", "patchgan_texture_79.onnx",
    "ocr80_A_base64.onnx", "ocr80_B_base48deep.onnx",
    "ocr80_C_base80k5.onnx",
];
pub fn models_present() -> Vec<(&'static str, bool)> {
    ALL_MODELS.iter().map(|n| (*n, find_model(n).is_some())).collect()
}
pub fn all_models_present() -> bool {
    ALL_MODELS.iter().all(|n| find_model(n).is_some())
}

use std::collections::HashMap;
static SESSIONS: Mutex<Option<HashMap<String, ort::session::Session>>> =
    Mutex::new(None);
fn with_session<T>(name: &str,
    f: impl FnOnce(&mut ort::session::Session) -> Result<T, String>)
    -> Result<T, String> {
    let path = find_model(name).ok_or_else(|| format!("模型缺失 {name}"))?;
    let mut guard = SESSIONS.lock().map_err(|_| "引擎锁中毒".to_string())?;
    let map = guard.get_or_insert_with(HashMap::new);
    if !map.contains_key(name) {
        use ort::execution_providers::{CUDAExecutionProvider,
            DirectMLExecutionProvider};
        let mut built = None;
        for ep in [DirectMLExecutionProvider::default().build().error_on_failure(),
                   CUDAExecutionProvider::default().build().error_on_failure()] {
            if let Ok(b) = ort::session::Session::builder() {
                if let Ok(b) = b.with_execution_providers([ep]) {
                    if let Ok(s) = b.commit_from_file(&path) { built = Some(s); break; }
                }
            }
        }
        let s = match built {
            Some(s) => s,
            None => ort::session::Session::builder().map_err(|e| e.to_string())?
                .commit_from_file(&path).map_err(|e| e.to_string())?,
        };
        map.insert(name.to_string(), s);
    }
    f(map.get_mut(name).unwrap())
}
fn resize_alpha(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize)
    -> Vec<f32> {
    (0..dh).flat_map(|y| (0..dw).map(move |x| {
        let sx = (x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5;
        let sy = (y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5;
        let (x0, y0) = (sx.floor() as i32, sy.floor() as i32);
        let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
        let g = |xx: i32, yy: i32| src[yy.clamp(0, sh as i32 - 1) as usize * sw
            + xx.clamp(0, sw as i32 - 1) as usize];
        g(x0, y0) * (1.0 - fx) * (1.0 - fy) + g(x0 + 1, y0) * fx * (1.0 - fy)
            + g(x0, y0 + 1) * (1.0 - fx) * fy + g(x0 + 1, y0 + 1) * fx * fy
    })).collect()
}

/// 风格编码(combo74/77):3行样本alpha[3,64,256]->(style_vec64,params5)
pub fn style_encode(model: &str, lines: &[f32])
    -> Result<(Vec<f32>, Vec<f32>), String> {
    if lines.len() != 3 * 64 * 256 { return Err("样本行形状不符".into()); }
    with_session(model, |s| {
        let t = ort::value::Tensor::from_array(([1usize, 3, 64, 256],
            lines.to_vec())).map_err(|e| e.to_string())?;
        let out = s.run(ort::inputs!["style_lines" => t])
            .map_err(|e| e.to_string())?;
        let (_, v) = out[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (_, p) = out[1].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        Ok((v.to_vec(), p.to_vec()))
    })
}
/// 行生成(combo74/77):模板行[64,256]+风格向量+笔型->alpha[64,256]
pub fn generate_line(model: &str, template: &[f32], style_vec: &[f32],
                     pen: i64) -> Result<Vec<f32>, String> {
    if template.len() != 64 * 256 || style_vec.len() != 64 {
        return Err("生成输入形状不符".into());
    }
    with_session(model, |s| {
        let t = ort::value::Tensor::from_array(([1usize, 1, 64, 256],
            template.to_vec())).map_err(|e| e.to_string())?;
        let v = ort::value::Tensor::from_array(([1usize, 64],
            style_vec.to_vec())).map_err(|e| e.to_string())?;
        let p = ort::value::Tensor::from_array(([1usize], vec![pen]))
            .map_err(|e| e.to_string())?;
        let r = ort::value::Tensor::from_array(([1usize, 4], vec![0i64; 4]))
            .map_err(|e| e.to_string())?;
        let out = s.run(ort::inputs!["template" => t, "style_vec64" => v,
            "pen" => p, "radicals" => r]).map_err(|e| e.to_string())?;
        let (_, d) = out[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        if d.len() != 64 * 256 { return Err("生成输出形状不符".into()); }
        Ok(d.iter().map(|x| x.clamp(0.0, 1.0)).collect())
    })
}
/// 真人判别(combo74/77):行alpha[64,256]->logit(越大越像真人)
pub fn discriminate(model: &str, ink: &[f32]) -> Result<f32, String> {
    if ink.len() != 64 * 256 { return Err("判别输入形状不符".into()); }
    with_session(model, |s| {
        let t = ort::value::Tensor::from_array(([1usize, 1, 64, 256],
            ink.to_vec())).map_err(|e| e.to_string())?;
        let out = s.run(ort::inputs!["ink" => t]).map_err(|e| e.to_string())?;
        let (_, d) = out[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        Ok(d.first().cloned().unwrap_or(0.0))
    })
}
/// 单字真人分:字alpha铺到64x256行画布喂combo77判别器,sigmoid归一
pub fn neural_realness(alpha: &[f32], w: usize, h: usize) -> Option<f32> {
    let glyph = resize_alpha(alpha, w, h, 64, 64);
    let mut canvas = vec![0f32; 64 * 256];
    for y in 0..64 { for x in 0..64 { canvas[y * 256 + 96 + x] = glyph[y * 64 + x]; } }
    discriminate("combo77_discriminator.onnx", &canvas).ok()
        .map(|l| 1.0 / (1.0 + (-l).exp()))
}
/// 基线模型76:页alpha->(类型0横线1格线2斜线3空白,角度度,行距px@192高,偏移,行剖面96)
pub fn baseline_detect(alpha: &[f32], w: usize, h: usize)
    -> Result<(usize, f32, f32, f32, Vec<f32>), String> {
    let page = resize_alpha(alpha, w, h, 256, 192);
    with_session("template_baseline_76.onnx", |s| {
        let t = ort::value::Tensor::from_array(([1usize, 1, 192, 256], page))
            .map_err(|e| e.to_string())?;
        let out = s.run(ort::inputs!["page_ink" => t])
            .map_err(|e| e.to_string())?;
        let (_, ty) = out[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (_, reg) = out[1].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let (_, prof) = out[2].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let kind = ty.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i).unwrap_or(3);
        Ok((kind, reg[0] * 10.0, reg[1] * 40.0, reg[2] * 40.0, prof.to_vec()))
    })
}
/// Retinex79:光照解耦,输入[3,64,64]=[照片,模板字形,骨架先验]->墨迹alpha
pub fn retinex_ink(x: &[f32]) -> Result<Vec<f32>, String> {
    if x.len() != 3 * 64 * 64 { return Err("retinex输入形状不符".into()); }
    with_session("retinex_skeleton_79.onnx", |s| {
        let t = ort::value::Tensor::from_array(([1usize, 3, 64, 64], x.to_vec()))
            .map_err(|e| e.to_string())?;
        let out = s.run(ort::inputs!["x" => t]).map_err(|e| e.to_string())?;
        let (_, d) = out[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        Ok(d.iter().map(|v| v.clamp(0.0, 1.0)).collect())
    })
}
/// PatchGAN79纹理分:墨迹/照片[64,64]->8x8 patch logits均值
pub fn patchgan_score(ink: &[f32], photo: &[f32]) -> Result<f32, String> {
    if ink.len() != 64 * 64 || photo.len() != 64 * 64 {
        return Err("patchgan输入形状不符".into());
    }
    with_session("patchgan_texture_79.onnx", |s| {
        let a = ort::value::Tensor::from_array(([1usize, 1, 64, 64],
            ink.to_vec())).map_err(|e| e.to_string())?;
        let b = ort::value::Tensor::from_array(([1usize, 1, 64, 64],
            photo.to_vec())).map_err(|e| e.to_string())?;
        let out = s.run(ort::inputs!["ink" => a, "photo" => b])
            .map_err(|e| e.to_string())?;
        let (_, d) = out[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        Ok(d.iter().sum::<f32>() / d.len().max(1) as f32)
    })
}
/// 全部模型自检:逐个真推理一遍,返回(模型,OK/错误)清单
pub fn selftest_all() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let line = vec![0.1f32; 64 * 256];
    let lines3 = vec![0.1f32; 3 * 64 * 256];
    let cell = vec![0.1f32; 64 * 64];
    let mut push = |n: &str, r: Result<String, String>| {
        out.push((n.to_string(), r.unwrap_or_else(|e| format!("FAIL {e}"))));
    };
    push("single_char_A_grid16_73.onnx",
        neural_warp(&cell, 64, 64, [0.0; 5], "cpu")
            .map(|v| format!("OK out{}", v.len())));
    for (enc, gen, dis) in [
        ("combo74_style_encoder.onnx", "combo74_generator.onnx",
         "combo74_discriminator.onnx"),
        ("combo77_style_encoder48.onnx", "combo77_generator.onnx",
         "combo77_discriminator.onnx")] {
        let sv = style_encode(enc, &lines3);
        push(enc, sv.as_ref().map(|(v, p)| format!("OK vec{} params{}", v.len(), p.len()))
            .map_err(|e| e.clone()));
        let vec64 = sv.map(|(v, _)| v).unwrap_or_else(|_| vec![0.0; 64]);
        push(gen, generate_line(gen, &line, &vec64, 0)
            .map(|v| format!("OK out{}", v.len())));
        push(dis, discriminate(dis, &line).map(|l| format!("OK logit{l:.3}")));
    }
    push("template_baseline_76.onnx",
        baseline_detect(&line, 256, 64)
            .map(|(k, a, s, o, _)| format!("OK type{k} angle{a:.2} spacing{s:.1} offset{o:.1}")));
    push("retinex_skeleton_79.onnx",
        retinex_ink(&vec![0.1f32; 3 * 64 * 64])
            .map(|v| format!("OK out{}", v.len())));
    push("patchgan_texture_79.onnx",
        patchgan_score(&cell, &cell).map(|s| format!("OK score{s:.3}")));
    for m in OCR_MODELS {
        push(m, ocr_gate(&vec![0.9f32; 48 * 48])
            .map(|(a, c, mg)| format!("OK agree{a} conf{c:.3} margin{mg:.3}")));
    }
    out
}

pub const OCR_MODELS: &[&str] = &["ocr80_A_base64.onnx",
    "ocr80_B_base48deep.onnx", "ocr80_C_base80k5.onnx"];
/// OCR80词表(构建42):从ocr_ensemble80.pt元数据按序提取263字
/// (中文188+英文52+数字标点空格),独立解码不再只做门控。
/// 词表外字OCR80无此字,解码必错,须靠PP-OCR+标红兜底。
pub const OCR_VOCAB: &str = "城市交通学校教育乡村发展环境保护科技创新文化传承健康生活青年成长社区服务数字经济调查报告据显示进方案完善建设项目动会议课程章讨论式未来向选择观点读者分享见解思考改变春天夏秋冬清晨夜晚雨后黄昏阳光窗前小路微风心里温暖平静喜悦感希望力量自由安宁记道今日布消息民关注医院图书馆企业览比赛全气晴朗我和朋友去公园散步习情愉快上回家写录滴恩亲爱的老师母父同邻居作谢帮助祝福身体工顺利期待面ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,!?;:'\"()-% ";
pub fn ocr_vocab_char(idx: usize) -> Option<char> {
    OCR_VOCAB.chars().nth(idx)
}
#[derive(Clone, Copy, Debug)]
pub struct OcrDecode {
    pub ch: char, pub conf: f32, pub margin: f32,
    pub agree: bool, pub second: char,
}
/// OCR80独立解码:单字格[48,48]三模型软投票->(字,置信,边距,一致)
pub fn ocr_decode(cell: &[f32]) -> Result<OcrDecode, String> {
    if cell.len() != 48 * 48 { return Err("ocr格形状不符".into()); }
    let mut avg = vec![0f32; 263];
    let mut tops = Vec::new();
    for m in OCR_MODELS {
        let logits = with_session(m, |s| {
            let t = ort::value::Tensor::from_array(([1usize, 1, 48, 48],
                cell.to_vec())).map_err(|e| e.to_string())?;
            let out = s.run(ort::inputs!["cell" => t])
                .map_err(|e| e.to_string())?;
            let (_, d) = out[0].try_extract_tensor::<f32>()
                .map_err(|e| e.to_string())?;
            Ok(d.to_vec())
        })?;
        if logits.len() != 263 { return Err("ocr输出形状不符".into()); }
        let mx = logits.iter().cloned().fold(f32::MIN, f32::max);
        let exps: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut top = 0usize;
        for i in 0..263 {
            avg[i] += exps[i] / sum / 3.0;
            if logits[i] > logits[top] { top = i; }
        }
        tops.push(top);
    }
    let mut idx: Vec<usize> = (0..263).collect();
    idx.sort_by(|a, b| avg[*b].partial_cmp(&avg[*a]).unwrap());
    let agree = tops.iter().all(|t| *t == tops[0]) && tops[0] == idx[0];
    Ok(OcrDecode {
        ch: ocr_vocab_char(idx[0]).unwrap_or('?'),
        conf: avg[idx[0]], margin: avg[idx[0]] - avg[idx[1]],
        agree, second: ocr_vocab_char(idx[1]).unwrap_or('?'),
    })
}
/// 标红放行策略(构建42,Noah原则:宁误红不漏检):
/// 双引擎同字互证才降误红——PP-OCR字与OCR80独立解码字相同,
/// 且PP置信够、集成一致或置信边距够,才放行;任一不一致必红。
/// 词表外字:OCR80解不出,只有PP置信极高(>=0.99)才放行,其余标红。
pub fn ocr_accept(pp_ch: char, pp_conf: f32, d: &OcrDecode) -> bool {
    if !OCR_VOCAB.contains(pp_ch) {
        return pp_conf >= 0.99 && d.conf < 0.30;
    }
    if d.ch != pp_ch { return false; }
    // 易混守卫(实测双同错全是大小写/形近字):次选是同字母异大小写,
    // 或字本身属形近集,PP置信不够极高一律标红,防同错漏检
    let case_ambig = d.ch.is_ascii_alphabetic()
        && (d.ch.is_ascii_uppercase()
            || (d.second != d.ch
                && d.second.to_ascii_lowercase()
                    == d.ch.to_ascii_lowercase()));
    if (case_ambig || "2ZIl1O0S5B8".contains(pp_ch))
        && !(pp_conf >= 0.97 && d.conf >= 0.80) {
        return false;
    }
    pp_conf >= 0.80 && ((d.agree && d.conf >= 0.60 && d.margin >= 0.08)
        || (d.conf >= 0.85 && d.margin >= 0.15))
}
/// OCR80三模型集成门控(兼容旧接口,内部走独立解码)
pub fn ocr_gate(cell: &[f32]) -> Result<(bool, f32, f32), String> {
    ocr_decode(cell).map(|d| (d.agree, d.conf, d.margin))
}
/// 批量独立解码(校准/整页扫描用):cells每格48x48,批64推理
pub fn ocr_decode_batch(cells: &[Vec<f32>]) -> Result<Vec<OcrDecode>, String> {
    let n = cells.len();
    let mut avg = vec![vec![0f32; 263]; n];
    let mut tops: Vec<Vec<usize>> = vec![Vec::new(); n];
    for m in OCR_MODELS {
        for start in (0..n).step_by(64) {
            let end = (start + 64).min(n);
            let bs = end - start;
            let flat: Vec<f32> = cells[start..end].iter()
                .flat_map(|c| c.iter().cloned()).collect();
            let logits = with_session(m, |s| {
                let t = ort::value::Tensor::from_array(([bs, 1, 48, 48], flat))
                    .map_err(|e| e.to_string())?;
                let out = s.run(ort::inputs!["cell" => t])
                    .map_err(|e| e.to_string())?;
                let (_, d) = out[0].try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?;
                Ok(d.to_vec())
            })?;
            if logits.len() != bs * 263 { return Err("批量输出形状不符".into()); }
            for i in 0..bs {
                let row = &logits[i * 263..(i + 1) * 263];
                let mx = row.iter().cloned().fold(f32::MIN, f32::max);
                let exps: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let mut top = 0usize;
                for j in 0..263 {
                    avg[start + i][j] += exps[j] / sum / 3.0;
                    if row[j] > row[top] { top = j; }
                }
                tops[start + i].push(top);
            }
        }
    }
    Ok((0..n).map(|i| {
        let mut idx: Vec<usize> = (0..263).collect();
        idx.sort_by(|a, b| avg[i][*b].partial_cmp(&avg[i][*a]).unwrap());
        OcrDecode { ch: ocr_vocab_char(idx[0]).unwrap_or('?'),
            conf: avg[i][idx[0]], margin: avg[i][idx[0]] - avg[i][idx[1]],
            agree: tops[i].iter().all(|t| *t == tops[i][0]) && tops[i][0] == idx[0],
            second: ocr_vocab_char(idx[1]).unwrap_or('?') }
    }).collect())
}
