#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#[path = "../../src/core.rs"]
mod core;

#[tauri::command]
async fn api(req: String, body: String) -> String {
    tauri::async_runtime::spawn_blocking(move || core::handle(&req, &body).1)
        .await
        .unwrap_or_else(|_| "{\"error\":\"内部错误\"}".into())
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![api])
        .run(tauri::generate_context!())
        .expect("ScanText 启动失败");
}
