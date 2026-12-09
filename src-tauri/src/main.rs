#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod epub;

use epub::{Archive, BookInfo, Hit, Query};
use parking_lot::Mutex;
use percent_encoding::percent_decode_str;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, VecDeque},
    fs::{self, File},
    io::{BufReader, Read},
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst},
        Arc,
    },
};
use tauri::{
    http::{Request, Response},
    AppHandle, Emitter, Manager, State,
};
use walkdir::WalkDir;

/// Total limit of the ready-response cache (unpacked and processed book resources).
const CACHE_LIMIT: usize = 192 << 20;
/// A single resource larger than this is not cached.
const CACHE_ITEM_MAX: usize = 32 << 20;
/// How many of the first chapters are warmed up right away when a book is opened.
const WARM_CHAPTERS: usize = 8;
/// How many disk operations (replace / save) can be undone.
const HISTORY_MAX: usize = 30;

/// A ready-to-serve response: already unpacked, and for html - with the injected script.
#[derive(Clone)]
struct Cached {
    ct: String,
    body: Arc<Vec<u8>>,
    no_store: bool,
}

/// FIFO cache limited by bytes. Key = (book id, path inside the epub).
#[derive(Default)]
struct RespCache {
    map: HashMap<(usize, String), Cached>,
    order: VecDeque<(usize, String)>,
    bytes: usize,
}

impl RespCache {
    fn get(&self, id: usize, name: &str) -> Option<Cached> {
        self.map.get(&(id, name.to_string())).cloned()
    }

    fn put(&mut self, id: usize, name: &str, c: Cached) {
        let size = c.body.len();
        if size > CACHE_ITEM_MAX {
            return;
        }
        let key = (id, name.to_string());
        match self.map.insert(key.clone(), c) {
            Some(old) => self.bytes -= old.body.len(),
            None => self.order.push_back(key),
        }
        self.bytes += size;
        while self.bytes > CACHE_LIMIT {
            let Some(k) = self.order.pop_front() else { break };
            if let Some(old) = self.map.remove(&k) {
                self.bytes -= old.body.len();
            }
        }
    }

    fn drop_book(&mut self, id: usize) {
        let mut freed = 0;
        self.map.retain(|(i, _), v| {
            if *i == id {
                freed += v.body.len();
                false
            } else {
                true
            }
        });
        self.bytes -= freed;
        self.order.retain(|(i, _)| *i != id);
    }

    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.bytes = 0;
    }
}

// ───────────────────────────── undo history on disk ─────────────────────────────

/// One undoable operation: a list of (book file, snapshot of its other state).
#[derive(Default)]
struct HistEntry {
    files: Vec<(PathBuf, PathBuf)>,
}

impl HistEntry {
    fn discard(&self) {
        for (_, snap) in &self.files {
            let _ = fs::remove_file(snap);
        }
    }
}

/// Snapshots live in the temp folder and are wiped on exit.
#[derive(Default)]
struct History {
    undo: Vec<HistEntry>,
    redo: Vec<HistEntry>,
    seq: u64,
}

impl History {
    fn dir() -> PathBuf {
        std::env::temp_dir().join("epub-viewer-history")
    }

    fn wipe() {
        let _ = fs::remove_dir_all(Self::dir());
    }

    fn snapshot_path(&mut self) -> PathBuf {
        self.seq += 1;
        let d = Self::dir();
        let _ = fs::create_dir_all(&d);
        d.join(format!("{}-{}.epub", std::process::id(), self.seq))
    }

    /// A new operation: the redo branch becomes invalid, the oldest entries fall out of the history.
    fn record(&mut self, e: HistEntry) {
        if e.files.is_empty() {
            return;
        }
        for r in self.redo.drain(..) {
            r.discard();
        }
        self.undo.push(e);
        while self.undo.len() > HISTORY_MAX {
            self.undo.remove(0).discard();
        }
    }
}

#[derive(Default)]
struct AppState {
    files: Mutex<Vec<PathBuf>>,
    /// Open zip archives (table of contents already read) - so pages load instantly.
    archives: Mutex<HashMap<usize, Arc<Mutex<Archive>>>>,
    /// Cache of unpacked responses: repeated requests for the same CSS/font/chapter do not touch the zip.
    cache: Mutex<RespCache>,
    /// Grows on every cache invalidation: a late background load will not put stale data into the cache.
    epoch: AtomicU64,
    search_gen: AtomicU64,
    history: Mutex<History>,
}

impl AppState {
    /// Drop the cache of one book (Some) or of all books (None) - after a file was written to disk.
    fn invalidate(&self, id: Option<usize>) {
        let mut c = self.cache.lock();
        self.epoch.fetch_add(1, SeqCst);
        match id {
            Some(i) => c.drop_book(i),
            None => c.clear(),
        }
    }
}

fn archive(st: &AppState, id: usize) -> Option<Arc<Mutex<Archive>>> {
    if let Some(a) = st.archives.lock().get(&id) {
        return Some(a.clone());
    }
    // Open and read the zip directory WITHOUT the shared lock, so requests for other books don't stall.
    let path = st.files.lock().get(id)?.clone();
    let z = Archive::new(BufReader::new(File::open(path).ok()?)).ok()?;
    let mut c = st.archives.lock();
    if let Some(a) = c.get(&id) {
        return Some(a.clone()); // a parallel request got there first
    }
    if c.len() > 64 {
        c.clear();
    }
    let a = Arc::new(Mutex::new(z));
    c.insert(id, a.clone());
    Some(a)
}

/// A book resource in ready form: from the cache, or - if absent - unpack, process and cache it.
fn load(st: &AppState, id: usize, name: &str) -> Option<Cached> {
    if let Some(c) = st.cache.lock().get(id, name) {
        return Some(c);
    }
    let ep = st.epoch.load(SeqCst);
    let bytes = {
        let a = archive(st, id)?;
        let mut z = a.lock();
        // While waiting for the archive lock, a neighbouring request (the same CSS/font from another
        // chapter) may already have cached the resource - don't unpack it a second time.
        if let Some(c) = st.cache.lock().get(id, name) {
            return Some(c);
        }
        let mut f = z.by_name(name).ok()?;
        let mut buf = Vec::with_capacity(f.size() as usize);
        f.read_to_end(&mut buf).ok()?;
        buf
    };
    // Heavy processing - already without the archive lock.
    let c = if epub::is_html_name(name) {
        let (ct, body) = epub::html_response(name, &bytes);
        Cached { ct: ct.to_string(), body: Arc::new(body), no_store: true }
    } else {
        let mime = mime_guess::from_path(name).first_or_octet_stream();
        Cached { ct: mime.essence_str().to_string(), body: Arc::new(bytes), no_store: false }
    };
    let mut cache = st.cache.lock();
    if st.epoch.load(SeqCst) == ep {
        cache.put(id, name, c.clone());
    }
    Some(c)
}

fn is_shared_asset(n: &str) -> bool {
    let l = n.to_ascii_lowercase();
    [".css", ".ttf", ".otf", ".woff", ".woff2"].iter().any(|e| l.ends_with(e))
}

/// Background warm-up when a book is opened: shared styles and fonts + the first chapters.
fn warm(st: &AppState, id: usize, spine: &[String]) {
    let ep = st.epoch.load(SeqCst);
    let names: Vec<String> = {
        let Some(a) = archive(st, id) else { return };
        let z = a.lock();
        let v: Vec<String> = z.file_names().filter(|n| is_shared_asset(n)).map(String::from).collect();
        v
    };
    for n in names.iter().chain(spine.iter().take(WARM_CHAPTERS)) {
        if st.epoch.load(SeqCst) != ep {
            return; // the book was changed - no point in warming further
        }
        let _ = load(st, id, n);
    }
}

// ───────────────────────── protocol epub://localhost/{id}/{path inside epub} ─────────────────────────

fn respond(status: u16, ctype: &str, body: Vec<u8>, no_store: bool) -> Response<Vec<u8>> {
    Response::builder()
        .status(status)
        .header("Content-Type", ctype)
        .header("Access-Control-Allow-Origin", "*")
        .header("Cache-Control", if no_store { "no-store" } else { "max-age=300" })
        .body(body)
        .unwrap()
}

fn handle(st: &AppState, req: Request<Vec<u8>>) -> Response<Vec<u8>> {
    let path = req.uri().path().to_string();
    let Some((ids, rest)) = path.trim_start_matches('/').split_once('/') else {
        return respond(400, "text/plain", b"bad request".to_vec(), true);
    };
    let Ok(id) = ids.parse::<usize>() else {
        return respond(400, "text/plain", b"bad id".to_vec(), true);
    };
    let name = percent_decode_str(rest).decode_utf8_lossy().into_owned();
    match load(st, id, &name) {
        Some(c) => respond(200, &c.ct, c.body.as_ref().clone(), c.no_store),
        None => respond(404, "text/plain", b"not found".to_vec(), true),
    }
}

// ───────────────────────────── settings ─────────────────────────────

fn settings_path(app: &AppHandle) -> Result<PathBuf, String> {
    app.path().app_config_dir().map(|d| d.join("settings.json")).map_err(|e| e.to_string())
}

/// Saved UI settings (JSON text): last folder, panel sizes, zoom, theme, toggles.
#[tauri::command]
fn get_settings(app: AppHandle) -> String {
    settings_path(&app)
        .ok()
        .and_then(|p| fs::read_to_string(p).ok())
        .unwrap_or_else(|| "{}".into())
}

#[tauri::command]
fn set_settings(app: AppHandle, json: String) -> Result<(), String> {
    serde_json::from_str::<serde_json::Value>(&json).map_err(|e| e.to_string())?;
    let p = settings_path(&app)?;
    if let Some(d) = p.parent() {
        fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    fs::write(p, json).map_err(|e| e.to_string())
}

// ───────────────────────────── commands ─────────────────────────────

#[derive(Serialize)]
struct FileEntry {
    id: usize,
    name: String,
    rel: String,
    size: u64,
}

/// A folder passed on the command line (takes priority over the saved one).
#[tauri::command]
async fn initial_dir() -> Option<String> {
    std::env::args().nth(1).filter(|a| PathBuf::from(a).is_dir())
}

#[tauri::command]
async fn list_dir(
    state: State<'_, AppState>,
    path: String,
    recursive: bool,
) -> Result<Vec<FileEntry>, String> {
    let root = PathBuf::from(&path);
    if !root.is_dir() {
        return Err(format!("Not a folder: {path}"));
    }
    let mut found: Vec<PathBuf> = WalkDir::new(&root)
        .max_depth(if recursive { usize::MAX } else { 1 })
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_type().is_file()
                && e.path().extension().map_or(false, |x| x.eq_ignore_ascii_case("epub"))
        })
        .map(|e| e.into_path())
        .collect();
    found.sort_by_key(|p| p.to_string_lossy().to_lowercase());

    let entries = found
        .iter()
        .enumerate()
        .map(|(id, p)| FileEntry {
            id,
            name: p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            rel: p.strip_prefix(&root).unwrap_or(p).to_string_lossy().into_owned(),
            size: p.metadata().map(|m| m.len()).unwrap_or(0),
        })
        .collect();

    *state.files.lock() = found;
    state.archives.lock().clear();
    state.invalidate(None);
    Ok(entries)
}

/// Открыть перетащенные в окно `.epub`-файлы и/или папки. Заменяет текущий список книг
/// (так же, как `list_dir`), возвращает записи в том же формате, что `list_dir`.
#[tauri::command]
async fn open_files(
    state: State<'_, AppState>,
    paths: Vec<String>,
) -> Result<Vec<FileEntry>, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    for s in paths {
        let p = PathBuf::from(&s);
        if p.is_dir() {
            for e in WalkDir::new(&p).into_iter().filter_map(|e| e.ok()) {
                if e.file_type().is_file()
                    && e.path().extension().map_or(false, |x| x.eq_ignore_ascii_case("epub"))
                {
                    files.push(e.into_path());
                }
            }
        } else if p.is_file()
            && p.extension().map_or(false, |x| x.eq_ignore_ascii_case("epub"))
        {
            files.push(p);
        }
    }
    if files.is_empty() {
        return Err("Среди перетащенных объектов нет .epub".into());
    }
    files.sort_by_key(|p| p.to_string_lossy().to_lowercase());
    let root = files[0].parent().map(PathBuf::from).unwrap_or_default();
    let entries: Vec<FileEntry> = files
        .iter()
        .enumerate()
        .map(|(id, p)| FileEntry {
            id,
            name: p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            rel: p.strip_prefix(&root).unwrap_or(p).to_string_lossy().into_owned(),
            size: p.metadata().map(|m| m.len()).unwrap_or(0),
        })
        .collect();
    *state.files.lock() = files;
    state.archives.lock().clear();
    state.invalidate(None);
    Ok(entries)
}

#[tauri::command]
async fn get_book(app: AppHandle, state: State<'_, AppState>, id: usize) -> Result<BookInfo, String> {
    let a = archive(&state, id).ok_or("File is unavailable")?;
    let info = {
        let mut z = a.lock();
        epub::book_info(&mut z).map_err(|e| e.to_string())?
    };
    // While the user looks at the first chapter, unpack styles, fonts and the start of the book in the background.
    let spine: Vec<String> = info.spine.iter().map(|c| c.path.clone()).collect();
    std::thread::spawn(move || {
        let st = app.state::<AppState>();
        warm(&st, id, &spine);
    });
    Ok(info)
}

/// Preloading chapters into the backend cache: the frontend calls it for chapters the scroll has not
/// reached yet. By the time the iframe is created, the unpacked page is already in memory.
#[tauri::command]
async fn prefetch(app: AppHandle, id: usize, paths: Vec<String>) {
    let _ = tauri::async_runtime::spawn_blocking(move || {
        let st = app.state::<AppState>();
        let ep = st.epoch.load(SeqCst);
        for p in &paths {
            if st.epoch.load(SeqCst) != ep {
                break;
            }
            let _ = load(&st, id, p);
        }
    });
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct Batch {
    gen: u64,
    file_id: usize,
    hits: Vec<Hit>,
    error: Option<String>,
    done: usize,
    total: usize,
}

#[derive(Serialize, Clone)]
struct Done {
    gen: u64,
}

/// Starts the search in the background. Results arrive as `search-batch` events (one per file)
/// and `search-done`. A new run with a different `gen` cancels the previous one.
#[tauri::command]
fn start_search(
    app: AppHandle,
    state: State<'_, AppState>,
    query: Query,
    ids: Vec<usize>,
    gen: u64,
) -> Result<(), String> {
    let re = query.regex()?;
    state.search_gen.store(gen, SeqCst);
    let paths: Vec<(usize, PathBuf)> = {
        let f = state.files.lock();
        ids.iter().filter_map(|&i| f.get(i).map(|p| (i, p.clone()))).collect()
    };
    let total = paths.len();
    let repl = query.replacement.clone();
    let expand = query.expand();

    std::thread::spawn(move || {
        let done = AtomicUsize::new(0);
        let cancelled = || app.state::<AppState>().search_gen.load(SeqCst) != gen;
        paths.par_iter().for_each(|(id, p)| {
            if cancelled() {
                return;
            }
            let res = epub::search_file(*id, p, &re, repl.as_deref(), expand, &cancelled);
            let d = done.fetch_add(1, SeqCst) + 1;
            if cancelled() {
                return;
            }
            let (hits, error) = match res {
                Ok(h) => (h, None),
                Err(e) => (vec![], Some(e.to_string())),
            };
            let _ = app.emit("search-batch", Batch { gen, file_id: *id, hits, error, done: d, total });
        });
        if !cancelled() {
            let _ = app.emit("search-done", Done { gen });
        }
    });
    Ok(())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReplaceResult {
    id: usize,
    count: usize,
    error: Option<String>,
}

#[tauri::command]
async fn replace_files(
    state: State<'_, AppState>,
    query: Query,
    ids: Vec<usize>,
    backup: bool,
) -> Result<Vec<ReplaceResult>, String> {
    let re = query.regex()?;
    let expand = query.expand();
    let repl = query.replacement.clone().ok_or("No replacement string provided")?;
    // (file id, path, where the previous version goes for Undo)
    let jobs: Vec<(usize, PathBuf, PathBuf)> = {
        let f = state.files.lock();
        let mut h = state.history.lock();
        ids.iter()
            .filter_map(|&i| f.get(i).map(|p| (i, p.clone())))
            .map(|(i, p)| (i, p, h.snapshot_path()))
            .collect()
    };
    state.archives.lock().clear();

    let out = tauri::async_runtime::spawn_blocking(move || {
        jobs.par_iter()
            .map(|(id, p, snap)| match epub::replace_file(p, &re, &repl, expand, backup, Some(snap)) {
                Ok(n) => (
                    ReplaceResult { id: *id, count: n, error: None },
                    (n > 0 && snap.exists()).then(|| (p.clone(), snap.clone())),
                ),
                Err(e) => {
                    let _ = fs::remove_file(snap);
                    (ReplaceResult { id: *id, count: 0, error: Some(e.to_string()) }, None)
                }
            })
            .collect::<Vec<_>>()
    })
    .await
    .map_err(|e| e.to_string())?;

    let mut entry = HistEntry::default();
    let mut res = Vec::with_capacity(out.len());
    for (r, s) in out {
        res.push(r);
        if let Some(x) = s {
            entry.files.push(x);
        }
    }
    state.history.lock().record(entry);

    // Files on disk have changed: old handles and cached pages are no longer valid.
    state.archives.lock().clear();
    state.invalidate(None);
    Ok(res)
}

#[derive(Deserialize)]
struct ChapterEdit {
    path: String,
    html: String,
}

/// Saves chapter edits made in edit mode.
#[tauri::command]
async fn save_chapters(
    state: State<'_, AppState>,
    id: usize,
    items: Vec<ChapterEdit>,
    backup: bool,
) -> Result<(), String> {
    let path = state.files.lock().get(id).cloned().ok_or("File is unavailable")?;
    let snap = state.history.lock().snapshot_path();
    state.archives.lock().remove(&id);
    let items: Vec<(String, String)> = items.into_iter().map(|e| (e.path, e.html)).collect();
    let r = tauri::async_runtime::spawn_blocking(move || {
        epub::save_chapters(&path, items, backup, Some(&snap))
            .map(|_| snap.exists().then(|| (path, snap)))
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?;
    state.archives.lock().remove(&id);
    state.invalidate(Some(id));
    if let Some(x) = r? {
        state.history.lock().record(HistEntry { files: vec![x] });
    }
    Ok(())
}

// ───────────────────────────── undo / redo of disk operations ─────────────────────────────

#[derive(Serialize)]
struct HistInfo {
    undo: usize,
    redo: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HistResult {
    ids: Vec<usize>,
    files: usize,
}

#[tauri::command]
fn history_info(state: State<'_, AppState>) -> HistInfo {
    let h = state.history.lock();
    HistInfo { undo: h.undo.len(), redo: h.redo.len() }
}

/// Takes the latest entry from one stack, swaps every file with its snapshot
/// and puts the inverse entry onto the opposite stack.
fn step_history(st: &AppState, undo: bool) -> Result<Option<HistResult>, String> {
    let entry = {
        let mut h = st.history.lock();
        if undo { h.undo.pop() } else { h.redo.pop() }
    };
    let Some(entry) = entry else { return Ok(None) };

    st.archives.lock().clear();
    let mut inverse = HistEntry::default();
    let mut left = HistEntry::default();
    let mut done: Vec<PathBuf> = Vec::new();
    let mut err: Option<String> = None;

    for (target, snap) in entry.files {
        if err.is_some() {
            left.files.push((target, snap));
            continue;
        }
        let cur = st.history.lock().snapshot_path();
        let r = (|| -> std::io::Result<()> {
            fs::copy(&target, &cur)?; // current state -> for the opposite action
            let tmp = target.with_extension("epub.tmp");
            fs::copy(&snap, &tmp)?;
            fs::rename(&tmp, &target)
        })();
        match r {
            Ok(()) => {
                let _ = fs::remove_file(&snap);
                inverse.files.push((target.clone(), cur));
                done.push(target);
            }
            Err(e) => {
                let _ = fs::remove_file(&cur);
                err = Some(format!("{}: {e}", target.display()));
                left.files.push((target, snap));
            }
        }
    }

    {
        let mut guard = st.history.lock();
        let h = &mut *guard;
        let (same, other) = if undo { (&mut h.undo, &mut h.redo) } else { (&mut h.redo, &mut h.undo) };
        if !left.files.is_empty() {
            same.push(left);
        }
        if !inverse.files.is_empty() {
            other.push(inverse);
        }
    }

    st.archives.lock().clear();
    st.invalidate(None);
    let ids: Vec<usize> = {
        let f = st.files.lock();
        done.iter().filter_map(|p| f.iter().position(|x| x == p)).collect()
    };
    match err {
        Some(e) if done.is_empty() => Err(e),
        _ => Ok(Some(HistResult { ids, files: done.len() })),
    }
}

#[tauri::command]
async fn undo_files(state: State<'_, AppState>) -> Result<Option<HistResult>, String> {
    step_history(&state, true)
}

#[tauri::command]
async fn redo_files(state: State<'_, AppState>) -> Result<Option<HistResult>, String> {
    step_history(&state, false)
}

fn main() {
    History::wipe(); // leftovers from a previous run
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_window_state::Builder::default().build())
        .manage(AppState::default())
        .register_asynchronous_uri_scheme_protocol("epub", |ctx, req, responder| {
            let app = ctx.app_handle().clone();
            tauri::async_runtime::spawn_blocking(move || {
                let st = app.state::<AppState>();
                responder.respond(handle(&st, req));
            });
        })
        .invoke_handler(tauri::generate_handler![
            initial_dir,
            list_dir,
            open_files,
            get_book,
            prefetch,
            start_search,
            replace_files,
            save_chapters,
            history_info,
            undo_files,
            redo_files,
            get_settings,
            set_settings
        ])
        .build(tauri::generate_context!())
        .expect("error while building the application")
        .run(|_app, event| {
            if let tauri::RunEvent::Exit = event {
                History::wipe();
            }
        });
}