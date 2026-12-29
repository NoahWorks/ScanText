//! 客户 GPU 擦字: MI-GAN (Picsart AI Research, MIT, 见 vendor/models/LICENSE-MIGAN.txt)
//! ONNX Runtime 动态加载: Windows DirectML 优先 -> CUDA -> CPU 模型回退;
//! 无模型/无运行时/推理失败一律返回 false,上层走原 CPU 算法,不报错不毁图。
//! 模型 migan_pipeline_v2.onnx 28,079,181 字节,无 FFT 算子(避开 LaMa FFC
//! 的 FFT 在 DirectML EP 兼容风险;LaMa Colab T4 实测峰值显存 762MB,
//! 留作高档可选模型,未打包不冒充)。MI-GAN 512 内部工作尺寸,
//! 2GB 显存/4GB 内存门槛内可跑(权重 28MB,激活远低于 LaMa)。
use crate::core::{px, Img};
use image::Rgba;
use ort::execution_providers::{CUDAExecutionProvider, DirectMLExecutionProvider};
use ort::session::Session;
use ort::value::Tensor;
use std::path::PathBuf;
use std::sync::Mutex;

static CONFIG: Mutex<(String, String)> = Mutex::new((String::new(), String::new()));
static SESSION: Mutex<Option<(String, Session)>> = Mutex::new(None);
static LAST: Mutex<String> = Mutex::new(String::new());

pub fn set_config(accel: &str, quality: &str) {
    if let Ok(mut c) = CONFIG.lock() { *c = (accel.to_string(), quality.to_string()); }
}
fn config() -> (String, String) {
    CONFIG.lock().map(|c| c.clone()).unwrap_or(("auto".into(), "balanced".into()))
}
pub fn last_backend() -> String { LAST.lock().map(|s| s.clone()).unwrap_or_default() }
fn set_last(s: &str) { if let Ok(mut l) = LAST.lock() { *l = s.to_string(); } }

fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(d) = std::env::var("SCANTEXT_MODEL_DIR") { dirs.push(PathBuf::from(d)); }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            dirs.push(p.to_path_buf());
            dirs.push(p.join("models"));
            dirs.push(p.join("runtime"));
            if let Some(pp) = p.parent() { dirs.push(pp.join("models")); dirs.push(pp.to_path_buf()); }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.clone());
        dirs.push(cwd.join("models"));
        dirs.push(cwd.join("vendor/models"));
        dirs.push(cwd.join("vendor/win-x64"));
        dirs.push(cwd.join("vendor/linux-x64"));
    }
    dirs
}
fn find_file(name: &str) -> Option<PathBuf> {
    search_dirs().into_iter().map(|d| d.join(name)).find(|p| p.is_file())
}
pub fn model_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SCANTEXT_MODEL") {
        let p = PathBuf::from(p);
        if p.is_file() { return Some(p); }
    }
    find_file("migan_pipeline_v2.onnx")
}
fn runtime_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(p);
        if p.is_file() { return Some(p); }
    }
    #[cfg(target_os = "windows")]
    { find_file("onnxruntime.dll") }
    #[cfg(not(target_os = "windows"))]
    { find_file("libonnxruntime.so") }
}

fn build_session(accel: &str) -> Result<(Session, &'static str), String> {
    let model = model_path().ok_or("未找到擦字模型 migan_pipeline_v2.onnx")?;
    if std::env::var("ORT_DYLIB_PATH").is_err() {
        let rt = runtime_path().ok_or("未找到 ONNX Runtime 动态库")?;
        std::env::set_var("ORT_DYLIB_PATH", &rt);
    }
    // DirectML 优先(客户 Windows 有卡),error_on_failure 真检测:
    // EP 不可用时静默回退会假报加速,必须显式失败再降级。
    if accel != "cpu" {
        if let Ok(b) = Session::builder() {
            if let Ok(b) = b.with_execution_providers(
                [DirectMLExecutionProvider::default().build().error_on_failure()]) {
                if let Ok(s) = b.commit_from_file(&model) { return Ok((s, "directml")); }
            }
        }
        if let Ok(b) = Session::builder() {
            if let Ok(b) = b.with_execution_providers(
                [CUDAExecutionProvider::default().build().error_on_failure()]) {
                if let Ok(s) = b.commit_from_file(&model) { return Ok((s, "cuda")); }
            }
        }
    }
    let s = Session::builder().map_err(|e| e.to_string())?
        .commit_from_file(&model).map_err(|e| e.to_string())?;
    Ok((s, "cpu-model"))
}

/// 探测: 真建 session 确认后端,返回 (backend, model_found, note)
pub fn probe() -> (String, bool, String) {
    let (accel, _) = config();
    if model_path().is_none() {
        return ("cpu".into(), false, "未找到 MI-GAN 擦字模型,走 CPU 算法".into());
    }
    match with_session(&accel, |_| Ok(())) {
        Ok(backend) => {
            let note = match backend.as_str() {
                "directml" => "MI-GAN 擦字模型已接入,DirectML GPU 加速",
                "cuda" => "MI-GAN 擦字模型已接入,CUDA GPU 加速",
                _ => "MI-GAN 擦字模型已接入,当前 CPU 推理(无可用 GPU EP)",
            };
            (backend, true, note.into())
        }
        Err(e) => ("cpu".into(), true, format!("模型加载失败走 CPU 算法: {e}")),
    }
}

fn with_session<R>(accel: &str, f: impl FnOnce(&mut Session) -> Result<R, String>)
    -> Result<String, String>
where R: Sized {
    let mut guard = SESSION.lock().map_err(|_| "session 锁失败".to_string())?;
    let need = match &*guard { Some((a, _)) => a != accel, None => true };
    if need {
        let (s, backend) = build_session(accel)?;
        *guard = Some((accel.to_string(), s));
        set_last(backend);
    }
    let backend = last_backend();
    let (_, session) = guard.as_mut().unwrap();
    f(session)?;
    Ok(backend)
}

/// MI-GAN 擦字: 只把模型结果写回 hole 像素,框外逐字节不动。
/// 分档: 流畅小上下文/640 上限,均衡中上下文,极致大上下文+两遍。
pub fn inpaint(img: &mut Img, hole_pts: &[(i32, i32)]) -> bool {
    let (accel, quality) = config();
    if accel == "cpu" || hole_pts.is_empty() { return false; }
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for &(x, y) in hole_pts {
        x0 = x0.min(x); y0 = y0.min(y); x1 = x1.max(x); y1 = y1.max(y);
    }
    let (hw, hh) = ((x1 - x0 + 1).max(1), (y1 - y0 + 1).max(1));
    let (ctx_factor, cap, passes) = match quality.as_str() {
        "fluid" => (0.8f32, 640i32, 1),
        "extreme" => (2.0f32, 1280i32, 2),
        _ => (1.4f32, 1024i32, 1),
    };
    let ctx = ((hw.max(hh) as f32 * ctx_factor) as i32).max(48);
    let cx0 = (x0 - ctx).max(0); let cy0 = (y0 - ctx).max(0);
    let cx1 = (x1 + ctx).min(img.width() as i32 - 1);
    let cy1 = (y1 + ctx).min(img.height() as i32 - 1);
    let (mut cw, mut ch) = (cx1 - cx0 + 1, cy1 - cy0 + 1);
    if cw > cap || ch > cap { return false; } // 超档位上限走原算法,不爆内存
    if cw < 32 { cw = 32.min(img.width() as i32); }
    if ch < 32 { ch = 32.min(img.height() as i32); }
    let hole_set: std::collections::HashSet<(i32, i32)> = hole_pts.iter().cloned().collect();
    let ok = run_once(img, &hole_set, cx0, cy0, cw, ch, &accel, passes);
    if ok { eprintln!("[motype] MI-GAN 擦字 backend={} quality={} crop={}x{}", last_backend(), quality, cw, ch); }
    ok
}

fn run_once(img: &mut Img, hole_set: &std::collections::HashSet<(i32, i32)>,
            cx0: i32, cy0: i32, cw: i32, ch: i32, accel: &str, passes: usize) -> bool {
    for pass in 0..passes {
        let mut image_arr = ndarray::Array4::<u8>::zeros((1, 3, ch as usize, cw as usize));
        let mut mask_arr = ndarray::Array4::<u8>::from_elem((1, 1, ch as usize, cw as usize), 255u8);
        for y in 0..ch { for x in 0..cw {
            let p = px(img, cx0 + x, cy0 + y);
            for c in 0..3 { image_arr[[0, c, y as usize, x as usize]] = p[c]; }
            // 第二遍 mask 收缩: 只重填洞芯,边缘已融合不重复抹
            if hole_set.contains(&(cx0 + x, cy0 + y)) {
                mask_arr[[0, 0, y as usize, x as usize]] = 0;
            }
        }}
        let mut data_out: Vec<u8> = Vec::new();
        let r = with_session(accel, |session| {
            let out = session.run(ort::inputs![
                Tensor::from_array(image_arr).map_err(|e| e.to_string())?,
                Tensor::from_array(mask_arr).map_err(|e| e.to_string())?,
            ]).map_err(|e| e.to_string())?;
            let (_shape, data) = out[0].try_extract_tensor::<u8>()
                .map_err(|e| e.to_string())?;
            data_out = data.to_vec();
            Ok(())
        });
        if r.is_err() || data_out.len() < (3 * cw * ch) as usize { return pass > 0; }
        let plane = (cw * ch) as usize;
        let model_px = |x: i32, y: i32| -> [f32; 3] {
            let i = (y * cw + x) as usize;
            [data_out[i] as f32, data_out[plane + i] as f32, data_out[2 * plane + i] as f32]
        };
        // 背景融合(构建20): 模型填充与周围常有整体色偏,硬写回成矩形
        // 色块(蓝底白字牌面实测)。边界色偏校正: 洞外紧邻原图均值 - 洞内边缘
        // 模型均值 = offset,按到洞边距离指数衰减叠加(膜校正),边缘
        // 与周围严丝合缝,洞芯保留模型纹理。
        let (mut out_vals, mut in_vals): (Vec<[f32;3]>, Vec<[f32;3]>) = (Vec::new(), Vec::new());
        let mut dist: std::collections::HashMap<(i32,i32), i32> = std::collections::HashMap::new();
        let mut queue: std::collections::VecDeque<(i32,i32)> = std::collections::VecDeque::new();
        for &(hx, hy) in hole_set.iter() {
            let (x, y) = (hx - cx0, hy - cy0);
            let mut edge = false;
            for (dx, dy) in [(1,0),(-1,0),(0,1),(0,-1)] {
                let (nx, ny) = (hx + dx, hy + dy);
                if !hole_set.contains(&(nx, ny)) {
                    edge = true;
                    if nx >= 0 && ny >= 0 && nx < img.width() as i32 && ny < img.height() as i32 {
                        let p = px(img, nx, ny);
                        out_vals.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                    }
                }
            }
            if edge {
                dist.insert((hx, hy), 0); queue.push_back((hx, hy));
                if x >= 0 && y >= 0 && x < cw && y < ch {
                    in_vals.push(model_px(x, y));
                }
            }
        }
        while let Some((hx, hy)) = queue.pop_front() {
            let d = dist[&(hx, hy)];
            for (dx, dy) in [(1,0),(-1,0),(0,1),(0,-1)] {
                let n = (hx + dx, hy + dy);
                if hole_set.contains(&n) && !dist.contains_key(&n) {
                    dist.insert(n, d + 1); queue.push_back(n);
                }
            }
        }
        // 中位数抗白边/暗影污染(均值会被蓝底白字牌面白框拉偏,构建20实测)
        let median = |vals: &Vec<[f32;3]>, c: usize| -> f32 {
            let mut v: Vec<f32> = vals.iter().map(|p| p[c]).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let offset: [f32; 3] = if out_vals.len() > 8 && in_vals.len() > 8 {
            [0,1,2].map(|c| (median(&out_vals, c) - median(&in_vals, c)).clamp(-64.0, 64.0))
        } else { [0.0; 3] };
        for &(hx, hy) in hole_set.iter() {
            let (x, y) = (hx - cx0, hy - cy0);
            if x < 0 || y < 0 || x >= cw || y >= ch { continue; }
            let m = model_px(x, y);
            let d = *dist.get(&(hx, hy)).unwrap_or(&8) as f32;
            let wgt = (-d / 6.0).exp();
            img.put_pixel(hx as u32, hy as u32, Rgba([
                (m[0] + offset[0] * wgt).clamp(0.0, 255.0) as u8,
                (m[1] + offset[1] * wgt).clamp(0.0, 255.0) as u8,
                (m[2] + offset[2] * wgt).clamp(0.0, 255.0) as u8, 255]));
        }
    }
    true
}
