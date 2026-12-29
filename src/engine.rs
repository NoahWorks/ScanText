//! 多模型交叉引擎(构建40):统一调度/选路/融合/回退。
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
pub const BASELINE_MODEL: &str = "motype_baseline.onnx";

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
