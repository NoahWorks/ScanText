// 命令行入口: serve 本地服务 / replace 单图替换 / pdf 拆页。
// 桌面版走 src-tauri, 这里留着是为了无界面时也能测核心算法。
mod core;
use core::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("serve");
    match cmd {
        "serve" => serve(args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8765)),
        "replace" => {
            // replace 输入 输出 x y w h 新文字 [auto|sans|serif|kai|fang] [--font 路径] [--orig 原文字]
            if args.len() < 9 {
                eprintln!("用法: motype replace 输入图 输出图 x y w h 新文字 [字体] [--font 路径] [--orig 原文字(缺省自动OCR)] [--rotate 度] [--glow 0-1] [--blur 像素] [--quality auto|fluid|balanced|extreme] [--export original|high|compressed]");
                std::process::exit(2);
            }
            let mut img = image::open(&args[2]).expect("打开输入图失败").to_rgba8();
            let g = |i: usize| args[i].parse::<i32>().expect("坐标须为整数");
            let b = BBox { x: g(4), y: g(5), w: g(6), h: g(7) };
            let mut p = Params::default();
            if let Some(s) = args.get(9) { if !s.starts_with("--") { p.style = s.clone(); } }
            let opt = |name: &str| args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
            if let Some(v) = opt("--orig") { p.orig_text = v; }
            if let Some(v) = opt("--rotate") { p.rotate = v.parse().ok(); }
            if let Some(v) = opt("--glow") { p.glow = v.parse().ok(); }
            if let Some(v) = opt("--blur") { p.blur = v.parse().ok(); }
            if let Some(v) = opt("--size") { p.size_pct = v.parse().unwrap_or(100.0); }
            if let Some(v) = opt("--quality") { p.quality = v; }
            if let Some(v) = opt("--accel") { p.accel = v; }
            let font = opt("--font");
            match replace_text(&mut img, b, &args[8], &p, font.as_deref()) {
                Ok(r) => {
                    save_img_mode(&img, &args[3], opt("--export").as_deref().unwrap_or("original")).expect("保存失败");
                    println!("完成: 字色 #{:02x}{:02x}{:02x} 背景 #{:02x}{:02x}{:02x} 原字高 {} 新字高 {} \
                        笔画 {:.2}->{:.2} 字体 {}{} 匹配 {:.3} 倾斜 {:.2}°",
                        r.style.fg[0], r.style.fg[1], r.style.fg[2],
                        r.style.bg[0], r.style.bg[1], r.style.bg[2],
                        r.style.ink.h, r.new_ink_h, r.style.stroke, r.new_stroke,
                        r.used_style, if r.used_bold { "粗" } else { "" }, r.match_score, r.angle);
                    if !r.note.is_empty() { println!("{}", r.note); }
                }
                Err(e) => { eprintln!("失败: {e}"); std::process::exit(1); }
            }
        }
        "analyze" => {
            let img = image::open(&args[2]).expect("打开失败").to_rgba8();
            let g = |i: usize| args[i].parse::<i32>().unwrap_or(0);
            let b = BBox { x: g(3), y: g(4), w: g(5), h: g(6) };
            let (st, mask) = analyze(&img, b);
            let orig = args.get(7).cloned().unwrap_or_default();
            let (style, bold, score) = auto_style(&img, b, &st, &mask, &orig);
            println!("字色 #{:02x}{:02x}{:02x} 背景 #{:02x}{:02x}{:02x} 墨迹框 {:?} 笔画 {:.2} \
                倾斜 {:.2}° 辉光 {:.2} 柔边 {:.2} 背景{} 渐变{:.1}/10px 噪声{:.1} 置信{:.2} 自动字体 {}{} 匹配 {:.3}",
                st.fg[0], st.fg[1], st.fg[2], st.bg[0], st.bg[1], st.bg[2], st.ink,
                st.stroke, st.angle, st.glow, st.softness, st.bg_model.kind, st.bg_model.grad, st.bg_model.noise, st.bg_model.confidence, style,
                if bold { "粗" } else { "" }, score);
        }
        "pdf" => {
            // pdf 输入.pdf 输出目录 [dpi]
            let data = std::fs::read(&args[2]).expect("打开 PDF 失败");
            let dir = args.get(3).cloned().unwrap_or_else(|| ".".into());
            let dpi: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(200.0);
            std::fs::create_dir_all(&dir).expect("创建目录失败");
            match pdf_pages(&data) {
                Ok(n) => {
                    for i in 0..n {
                        match pdf_render_page(&data, i, dpi) {
                            Ok(img) => {
                                let path = format!("{dir}/page-{}.png", i + 1);
                                save_img(&img, &path).expect("保存失败");
                                println!("第 {} 页 -> {path} ({}x{})", i + 1, img.width(), img.height());
                            }
                            Err(e) => { eprintln!("第 {} 页失败: {e}", i + 1); std::process::exit(1); }
                        }
                    }
                }
                Err(e) => { eprintln!("{e}"); std::process::exit(1); }
            }
        }
        "export-pdf" => {
            // export-pdf 输出.pdf 图片1 [图片2...]
            let mut pages = Vec::new();
            for path in &args[3..] {
                pages.push(image::open(path).expect("打开图片失败").to_rgba8());
            }
            match images_to_pdf(&pages, 200.0) {
                Ok(pdf) => { std::fs::write(&args[2], pdf).expect("写入失败");
                    println!("已导出 {} 页 -> {}", pages.len(), args[2]); }
                Err(e) => { eprintln!("{e}"); std::process::exit(1); }
            }
        }
        "ocr-line" => {
            // ocr-line 输入 x y w h [auto|gpu|cpu]  框选整行自动识别原文字
            let img = image::open(&args[2]).expect("打开失败").to_rgba8();
            let g = |i: usize| args[i].parse::<i32>().unwrap_or(0);
            let b = BBox { x: g(3), y: g(4), w: g(5), h: g(6) };
            let accel = args.get(7).map(|s| s.as_str()).unwrap_or("auto");
            match ocr::ocr_line(&img, b, accel) {
                Ok(r) => {
                    println!("识别「{}」置信{:.3} backend={} {}", r.text, r.conf, r.backend, r.note);
                    for c in &r.chars {
                        println!("  {} {} {} {} conf={:.3} {}", c.cell.x, c.cell.y, c.cell.w, c.cell.h, c.conf, c.text);
                    }
                }
                Err(e) => { eprintln!("{e}"); std::process::exit(1); }
            }
        }
        "ocr" => {
            let img = image::open(&args[2]).expect("打开失败").to_rgba8();
            match ocr(&img) {
                Ok(words) => for (b, t, c) in words {
                    println!("{} {} {} {} conf={:.0} {}", b.x, b.y, b.w, b.h, c, t);
                },
                Err(e) => { eprintln!("{e}"); std::process::exit(1); }
            }
        }
        "ocr-cells" => {
            let data = std::fs::read(&args[2]).expect("打开失败");
            let cells: Vec<Vec<f32>> = data.chunks_exact(48 * 48 * 4)
                .map(|chunk| chunk.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
                .collect();
            match core::engine::ocr_decode_batch(&cells) {
                Ok(ds) => for (i, d) in ds.iter().enumerate() {
                    println!("{i}\t{}\t{:.4}\t{:.4}\t{}\t{}",
                        d.ch, d.conf, d.margin, d.agree as u8, d.second);
                },
                Err(e) => { eprintln!("{e}"); std::process::exit(1); }
            }
        }
        "engine-selftest" => {
            for (n, r) in core::engine::selftest_all() { println!("{n} {r}"); }
            println!("all_models_present={}", core::engine::all_models_present());
        }
        "selftest" => {
            // 构建29自复检: 合成图整行替换后框外逐像素零变化才算过
            let mut img = image::RgbaImage::from_pixel(320, 96, image::Rgba([245,245,245,255]));
            let b = BBox { x: 40, y: 30, w: 240, h: 40 };
            let mut p = Params::default(); p.orig_text = "发光小字样本".into();
            // 先在图上画原字(用替换本身在空白底生成参考)
            let _ = replace_text(&mut img, b, "发光小字样本", &p, None);
            let before = img.clone();
            let mut p2 = Params::default(); p2.orig_text = "发光小字样本".into();
            match replace_text(&mut img, b, "替换小字样本", &p2, None) {
                Ok(_) => {
                    let mut outside = 0usize;
                    for (x, y, px) in img.enumerate_pixels() {
                        let inside = (x as i32) >= b.x - 2 && (x as i32) < b.x + b.w + 2
                            && (y as i32) >= b.y - 2 && (y as i32) < b.y + b.h + 2;
                        if !inside && px.0 != before.get_pixel(x, y).0 { outside += 1; }
                    }
                    println!("selftest 框外变化像素={outside} {}", if outside == 0 { "PASS" } else { "FAIL" });
                    if outside > 0 { std::process::exit(1); }
                }
                Err(e) => { eprintln!("selftest FAIL: {e}"); std::process::exit(1); }
            }
        }
        _ => {
            println!("摹字 MoType 图片/扫描件/PDF 文字替换\n  serve [端口]                          启动界面(默认8765)\n  replace 输入 输出 x y w h 新文字 [字体] [--orig 原文字]  命令行替换\n  analyze 输入 x y w h [原文字]          采样字色/笔画/倾斜/字体\n  pdf 输入.pdf 输出目录 [dpi]            PDF 逐页渲染成图\n  export-pdf 输出.pdf 图片...            图片合成 PDF\n  ocr-line 输入 x y w h                 框选整行自动识别原文字(内置PP-OCR)\n  ocr 输入                              OCR识别(tesseract回退)");
        }
    }
}
