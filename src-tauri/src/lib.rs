use std::fs::File;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{RunEvent, State};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

const BACKEND_ADDR: &str = "127.0.0.1:7860";
const BACKEND_URL: &str = "http://127.0.0.1:7860";

pub struct BackendState {
    pub child: Arc<Mutex<Option<Child>>>,
    pub project_root: PathBuf,
}

fn check_tcp_port() -> bool {
    if let Ok(addr) = BACKEND_ADDR.parse() {
        TcpStream::connect_timeout(&addr, Duration::from_millis(250)).is_ok()
    } else {
        false
    }
}

fn find_project_root() -> PathBuf {
    // 1. Check current directory
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("app.py").exists() || cwd.join("run.py").exists() {
            return cwd;
        }
        if cwd.join("..").join("app.py").exists() {
            return cwd.join("..");
        }
    }
    // 2. Check executable directory and walk up
    if let Ok(exe_path) = std::env::current_exe() {
        let mut cur = exe_path.parent();
        while let Some(dir) = cur {
            if dir.join("app.py").exists() || dir.join("run.py").exists() {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }
    // Fallback
    PathBuf::from(r"D:\AI\Hyper-Captioner")
}

fn find_python_executable(root: &Path) -> PathBuf {
    let candidates = [
        root.join("venv").join("Scripts").join("python.exe"),
        root.join("..").join("venv").join("Scripts").join("python.exe"),
        PathBuf::from(r"D:\AI\Hyper-Captioner\venv\Scripts\python.exe"),
        PathBuf::from("python"),
    ];

    for c in &candidates {
        if c.exists() {
            return c.clone();
        }
    }

    PathBuf::from("python")
}

fn spawn_backend_process(root: &Path) -> Option<Child> {
    let python = find_python_executable(root);
    let app_py = if root.join("run.py").exists() {
        root.join("run.py")
    } else {
        root.join("app.py")
    };

    println!("[Hyper-Captioner Tauri] Using python: {:?}", python);
    println!("[Hyper-Captioner Tauri] Using entry point: {:?}", app_py);
    println!("[Hyper-Captioner Tauri] Root directory: {:?}", root);

    let log_path = root.join("hyper_captioner_backend.log");
    let out_file = match File::create(&log_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("[Hyper-Captioner Tauri] Failed to create log file: {}", e);
            return None;
        }
    };
    let err_file = match out_file.try_clone() {
        Ok(f) => f,
        Err(e) => {
            eprintln!("[Hyper-Captioner Tauri] Failed to clone log handle: {}", e);
            return None;
        }
    };

    let mut cmd = Command::new(&python);
    cmd.arg(&app_py)
        .current_dir(root)
        .stdout(out_file)
        .stderr(err_file)
        .env("PYTHONUTF8", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("HF_DATASETS_OFFLINE", "1")
        .env("GRADIO_ANALYTICS_ENABLED", "False");

    // Add venv to PATH if venv exists
    let venv_scripts = root.join("venv").join("Scripts");
    if venv_scripts.exists() {
        if let Ok(current_path) = std::env::var("PATH") {
            let new_path = format!("{};{}", venv_scripts.display(), current_path);
            cmd.env("PATH", new_path);
            cmd.env("VIRTUAL_ENV", root.join("venv"));
        }
    }

    #[cfg(target_os = "windows")]
    {
        // CREATE_NO_WINDOW (0x08000000) suppresses popup console window
        cmd.creation_flags(0x08000000);
    }

    match cmd.spawn() {
        Ok(child) => {
            println!("[Hyper-Captioner Tauri] Backend process spawned successfully (PID: {})", child.id());
            Some(child)
        }
        Err(e) => {
            eprintln!("[Hyper-Captioner Tauri] Failed to spawn backend process: {}", e);
            None
        }
    }
}

#[tauri::command]
fn check_backend_health() -> bool {
    check_tcp_port()
}

#[tauri::command]
fn get_backend_url() -> String {
    BACKEND_URL.to_string()
}

#[tauri::command]
fn start_backend_if_needed(state: State<'_, BackendState>) -> Result<bool, String> {
    if check_tcp_port() {
        return Ok(true);
    }

    let mut lock = state.child.lock().unwrap();
    if lock.is_none() {
        if let Some(child) = spawn_backend_process(&state.project_root) {
            *lock = Some(child);
            return Ok(true);
        } else {
            return Err("Failed to launch Python backend process".to_string());
        }
    }

    Ok(false)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let root = find_project_root();
    let _ = std::env::set_current_dir(&root);

    let backend_child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));

    if !check_tcp_port() {
        println!("[Hyper-Captioner Tauri] Backend not running on {}, launching...", BACKEND_ADDR);
        if let Some(child) = spawn_backend_process(&root) {
            let mut lock = backend_child.lock().unwrap();
            *lock = Some(child);
        }
    } else {
        println!("[Hyper-Captioner Tauri] Backend already active on {}.", BACKEND_ADDR);
    }

    let child_for_cleanup = backend_child.clone();

    let app = tauri::Builder::default()
        .manage(BackendState {
            child: backend_child,
            project_root: root,
        })
        .invoke_handler(tauri::generate_handler![
            check_backend_health,
            get_backend_url,
            start_backend_if_needed
        ])
        .setup(|app| {
            if cfg!(debug_assertions) {
                app.handle().plugin(
                    tauri_plugin_log::Builder::default()
                        .level(log::LevelFilter::Info)
                        .build(),
                )?;
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(move |_app_handle, event| {
        if let RunEvent::ExitRequested { .. } = event {
            let mut lock = child_for_cleanup.lock().unwrap();
            if let Some(mut child) = lock.take() {
                println!("[Hyper-Captioner Tauri] Terminating Python backend process...");
                let _ = child.kill();
            }
        }
    });
}
