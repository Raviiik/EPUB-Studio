//! Core: reading EPUB (zip), search/replace over text only (tags are never touched), book metadata.

use fancy_regex::{Captures, Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use zip::{write::SimpleFileOptions, CompressionMethod, ZipArchive, ZipWriter};

pub type R<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub type Archive = ZipArchive<BufReader<File>>;

/// Maximum number of matches returned from a single file (protects against `.*` over a whole library).
const MAX_HITS_PER_FILE: usize = 5000;
/// Previews are capped: for `.*` a match can be megabytes, and the UI list must not receive them.
const PREVIEW_CHARS: usize = 240;
/// How many chars from each end of the real match are sent for verification in the iframe.
const PROBE_CHARS: usize = 160;
/// true  - .xhtml is served as application/xhtml+xml (exact rendering, but broken XML = error page).
/// false - served as text/html (more forgiving).
const SERVE_XHTML_AS_XML: bool = true;
const INJECT: &str = include_str!("inject.html");

// ───────────────────────────── query ─────────────────────────────

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Query {
    pub pattern: String,
    /// None - "search only" mode. Some("") - delete whatever was found.
    pub replacement: Option<String>,
    pub case_insensitive: bool,
    /// true  - plain text mode (pattern and replacement are both taken literally).
    /// false - full regular expression mode. Supported:
    ///   • lookahead  `(?=...)` `(?!...)`
    ///   • lookbehind `(?<=...)` `(?<!...)`
    ///   • backreferences `\1`, `\k<name>`
    ///   • inline flags `(?i)`, `(?s)`, `(?m)`, `(?x)`
    ///   • in replacement: `$1`, `${name}`, `$$`
    pub literal: bool,
    pub whole_word: bool,
}

impl Query {
    pub fn regex(&self) -> Result<Regex, String> {
        let mut p = if self.literal {
            regex::escape(&self.pattern)
        } else {
            self.pattern.clone()
        };
        if self.whole_word {
            p = format!(r"\b(?:{p})\b");
        }
        RegexBuilder::new(&p)
            .case_insensitive(self.case_insensitive)
            .multi_line(true)
            // Hard cap on backtracking steps per match (guards against `(a+)+b` etc.).
            .backtrack_limit(10_000_000)
            // Size limit for the inner `regex` delegate.
            .delegate_size_limit(64 << 20)
            .build()
            .map_err(|e| e.to_string())
    }

    /// Whether `$1` / `${name}` in the replacement must be expanded (regex mode only).
    pub fn expand(&self) -> bool {
        !self.literal
    }
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Hit {
    pub file_id: usize,
    pub chapter: String,
    /// UTF-16 offsets in the browser's flattened DOM text index.
    /// These offsets are used only for paint-only search highlighting.
    pub start_utf16: usize,
    pub end_utf16: usize,
    /// Ordinal number of this same text among the chapter's matches - used as a tie-breaker.
    pub occ: usize,
    pub before: String,
    /// Display preview only (truncated with "…").
    pub matched: String,
    /// First chars of the real match (the whole match when short) - verified by the iframe.
    pub head: String,
    /// Last chars of the real match; empty when `head` already is the whole match.
    pub tail: String,
    pub after: String,
    pub replacement: Option<String>,
}

// ───────────────────────── HTML: text nodes ─────────────────────────

pub fn is_html_name(n: &str) -> bool {
    let l = n.to_ascii_lowercase();
    l.ends_with(".xhtml") || l.ends_with(".html") || l.ends_with(".htm")
}

fn find_tag_end(b: &[u8]) -> Option<usize> {
    let mut q = 0u8;
    for (k, &c) in b.iter().enumerate().skip(1) {
        if q == 0 {
            match c {
                b'"' | b'\'' => q = c,
                b'>' => return Some(k + 1),
                _ => {}
            }
        } else if c == q {
            q = 0;
        }
    }
    None
}

fn tag_name(tag: &str) -> String {
    tag.trim_start_matches('<')
        .trim_start_matches('/')
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Byte ranges of text nodes (outside tags, comments, and non-rendered script/style/template areas).
pub fn text_ranges(s: &str) -> Vec<(usize, usize)> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let (mut i, mut text_start) = (0usize, 0usize);
    while i < b.len() {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        if text_start < i {
            out.push((text_start, i));
        }
        let rest = &s[i..];
        let len = if rest.starts_with("<!--") {
            rest.find("-->").map(|p| p + 3)
        } else if rest.starts_with("<![CDATA[") {
            rest.find("]]>").map(|p| p + 3)
        } else {
            find_tag_end(rest.as_bytes())
        };
        let Some(len) = len else { return out };
        let tag = &rest[..len];
        i += len;
        let name = tag_name(tag);
        if matches!(name.as_str(), "script" | "style" | "title" | "noscript" | "template")
            && !tag.starts_with("</")
            && !tag.ends_with("/>")
        {
            let close = format!("</{name}");
            match s[i..].to_ascii_lowercase().find(&close) {
                Some(p) => i += p,
                None => return out,
            }
        }
        text_start = i;
    }
    if text_start < b.len() {
        out.push((text_start, b.len()));
    }
    out
}

/// Named entities beyond the five XML ones (HTML 4 set + a few typographic extras).
static ENTITIES: &[(&str, u32)] = &[
    ("nbsp", 0xa0), ("mdash", 0x2014), ("ndash", 0x2013), ("hellip", 0x2026),
    ("lsquo", 0x2018), ("rsquo", 0x2019), ("ldquo", 0x201c), ("rdquo", 0x201d),
    ("laquo", 0xab), ("raquo", 0xbb), ("bull", 0x2022), ("middot", 0xb7),
    ("copy", 0xa9), ("reg", 0xae), ("trade", 0x2122), ("euro", 0x20ac),
    ("pound", 0xa3), ("yen", 0xa5), ("sect", 0xa7), ("para", 0xb6), ("deg", 0xb0),
    ("times", 0xd7), ("divide", 0xf7), ("plusmn", 0xb1), ("micro", 0xb5),
    ("acute", 0xb4), ("shy", 0xad), ("ensp", 0x2002), ("emsp", 0x2003), ("thinsp", 0x2009),
    ("AElig", 0xc6), ("Aacute", 0xc1), ("Acirc", 0xc2), ("Agrave", 0xc0), ("Alpha", 0x391),
    ("Aring", 0xc5), ("Atilde", 0xc3), ("Auml", 0xc4), ("Beta", 0x392), ("Ccedil", 0xc7),
    ("Chi", 0x3a7), ("Dagger", 0x2021), ("Delta", 0x394), ("ETH", 0xd0), ("Eacute", 0xc9),
    ("Ecirc", 0xca), ("Egrave", 0xc8), ("Epsilon", 0x395), ("Eta", 0x397), ("Euml", 0xcb),
    ("Gamma", 0x393), ("Iacute", 0xcd), ("Icirc", 0xce), ("Igrave", 0xcc), ("Iota", 0x399),
    ("Iuml", 0xcf), ("Kappa", 0x39a), ("Lambda", 0x39b), ("Mu", 0x39c), ("Ntilde", 0xd1),
    ("Nu", 0x39d), ("OElig", 0x152), ("Oacute", 0xd3), ("Ocirc", 0xd4), ("Ograve", 0xd2),
    ("Omega", 0x3a9), ("Omicron", 0x39f), ("Oslash", 0xd8), ("Otilde", 0xd5), ("Ouml", 0xd6),
    ("Phi", 0x3a6), ("Pi", 0x3a0), ("Prime", 0x2033), ("Psi", 0x3a8), ("Rho", 0x3a1),
    ("Scaron", 0x160), ("Sigma", 0x3a3), ("THORN", 0xde), ("Tau", 0x3a4), ("Theta", 0x398),
    ("Uacute", 0xda), ("Ucirc", 0xdb), ("Ugrave", 0xd9), ("Upsilon", 0x3a5), ("Uuml", 0xdc),
    ("Xi", 0x39e), ("Yacute", 0xdd), ("Yuml", 0x178), ("Zeta", 0x396),
    ("aacute", 0xe1), ("acirc", 0xe2), ("aelig", 0xe6), ("agrave", 0xe0), ("alefsym", 0x2135),
    ("alpha", 0x3b1), ("and", 0x2227), ("ang", 0x2220), ("aring", 0xe5), ("asymp", 0x2248),
    ("atilde", 0xe3), ("auml", 0xe4), ("bdquo", 0x201e), ("beta", 0x3b2), ("brvbar", 0xa6),
    ("cap", 0x2229), ("ccedil", 0xe7), ("cedil", 0xb8), ("cent", 0xa2), ("chi", 0x3c7),
    ("circ", 0x2c6), ("clubs", 0x2663), ("cong", 0x2245), ("crarr", 0x21b5), ("cup", 0x222a),
    ("curren", 0xa4), ("dArr", 0x21d3), ("dagger", 0x2020), ("darr", 0x2193), ("delta", 0x3b4),
    ("diams", 0x2666), ("eacute", 0xe9), ("ecirc", 0xea), ("egrave", 0xe8), ("empty", 0x2205),
    ("epsilon", 0x3b5), ("equiv", 0x2261), ("eta", 0x3b7), ("eth", 0xf0), ("euml", 0xeb),
    ("exist", 0x2203), ("fnof", 0x192), ("forall", 0x2200), ("frac12", 0xbd), ("frac14", 0xbc),
    ("frac34", 0xbe), ("frasl", 0x2044), ("gamma", 0x3b3), ("ge", 0x2265), ("hArr", 0x21d4),
    ("harr", 0x2194), ("hearts", 0x2665), ("iacute", 0xed), ("icirc", 0xee), ("iexcl", 0xa1),
    ("igrave", 0xec), ("image", 0x2111), ("infin", 0x221e), ("int", 0x222b), ("iota", 0x3b9),
    ("iquest", 0xbf), ("isin", 0x2208), ("iuml", 0xef), ("kappa", 0x3ba), ("lArr", 0x21d0),
    ("lambda", 0x3bb), ("lang", 0x2329), ("larr", 0x2190), ("lceil", 0x2308), ("le", 0x2264),
    ("lfloor", 0x230a), ("lowast", 0x2217), ("loz", 0x25ca), ("lrm", 0x200e), ("lsaquo", 0x2039),
    ("macr", 0xaf), ("minus", 0x2212), ("mu", 0x3bc), ("nabla", 0x2207), ("ne", 0x2260),
    ("ni", 0x220b), ("not", 0xac), ("notin", 0x2209), ("nsub", 0x2284), ("ntilde", 0xf1),
    ("nu", 0x3bd), ("oacute", 0xf3), ("ocirc", 0xf4), ("oelig", 0x153), ("ograve", 0xf2),
    ("oline", 0x203e), ("omega", 0x3c9), ("omicron", 0x3bf), ("oplus", 0x2295), ("or", 0x2228),
    ("ordf", 0xaa), ("ordm", 0xba), ("oslash", 0xf8), ("otilde", 0xf5), ("otimes", 0x2297),
    ("ouml", 0xf6), ("part", 0x2202), ("permil", 0x2030), ("perp", 0x22a5), ("phi", 0x3c6),
    ("pi", 0x3c0), ("piv", 0x3d6), ("prime", 0x2032), ("prod", 0x220f), ("prop", 0x221d),
    ("psi", 0x3c8), ("rArr", 0x21d2), ("radic", 0x221a), ("rang", 0x232a), ("rarr", 0x2192),
    ("rceil", 0x2309), ("real", 0x211c), ("rfloor", 0x230b), ("rho", 0x3c1), ("rlm", 0x200f),
    ("rsaquo", 0x203a), ("sbquo", 0x201a), ("scaron", 0x161), ("sdot", 0x22c5), ("sigma", 0x3c3),
    ("sigmaf", 0x3c2), ("sim", 0x223c), ("spades", 0x2660), ("sub", 0x2282), ("sube", 0x2286),
    ("sum", 0x2211), ("sup", 0x2283), ("sup1", 0xb9), ("sup2", 0xb2), ("sup3", 0xb3),
    ("supe", 0x2287), ("szlig", 0xdf), ("tau", 0x3c4), ("there4", 0x2234), ("theta", 0x3b8),
    ("thetasym", 0x3d1), ("thorn", 0xfe), ("tilde", 0x2dc), ("uArr", 0x21d1), ("uacute", 0xfa),
    ("uarr", 0x2191), ("ucirc", 0xfb), ("ugrave", 0xf9), ("uml", 0xa8), ("upsih", 0x3d2),
    ("upsilon", 0x3c5), ("uuml", 0xfc), ("weierp", 0x2118), ("xi", 0x3be), ("yacute", 0xfd),
    ("yuml", 0xff), ("zeta", 0x3b6), ("zwj", 0x200d), ("zwnj", 0x200c),
];

fn named_entity(ent: &str) -> Option<char> {
    match ent {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ => ENTITIES
            .iter()
            .find(|(n, _)| *n == ent)
            .and_then(|(_, c)| char::from_u32(*c)),
    }
}

pub fn decode(s: &str) -> Cow<'_, str> {
    if !s.contains('&') {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(p) = rest.find('&') {
        out.push_str(&rest[..p]);
        rest = &rest[p..];
        let mut done = false;
        if let Some(semi) = rest.bytes().take(64).position(|c| c == b';') {
            let ent = &rest[1..semi];
            let ch = if ent.starts_with("#x") || ent.starts_with("#X") {
                u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
            } else if ent.starts_with('#') {
                ent[1..].parse::<u32>().ok().and_then(char::from_u32)
            } else {
                named_entity(ent)
            };
            if let Some(c) = ch {
                out.push(c);
                rest = &rest[semi + 1..];
                done = true;
            }
        }
        if !done {
            out.push('&');
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

pub fn encode(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            _ => o.push(c),
        }
    }
    o
}

fn ctx_before(s: &str, end: usize, n: usize) -> &str {
    let start = s[..end].char_indices().rev().nth(n.saturating_sub(1)).map(|(i, _)| i).unwrap_or(0);
    &s[start..end]
}

fn ctx_after(s: &str, start: usize, n: usize) -> &str {
    let end = s[start..].char_indices().nth(n).map(|(i, _)| start + i).unwrap_or(s.len());
    &s[start..end]
}

/// Builds the replacement text for one match: with `$1` / `${name}` expansion (regex mode) or verbatim.
fn make_replacement(caps: &Captures<str>, repl: &str, expand: bool) -> String {
    if expand {
        let mut o = String::new();
        caps.expand(repl, &mut o);
        o
    } else {
        repl.to_string()
    }
}

// ───────────────────── flat text (cross-node search) ─────────────────────

struct FlatNode {
    /// (start, end) in the original HTML string (raw, still entity-encoded).
    html: (usize, usize),
    /// (start, end) in `FlatDoc::flat`.
    flat: (usize, usize),
    /// Decoded, LF-normalized text of this node.
    text: String,
    /// The raw node contained CR (CRLF file): restore it when the node is rewritten.
    raw_cr: bool,
}

/// All text nodes glued together (one virtual LF at block boundaries).
/// CRLF/CR are normalized to LF exactly like the browser's parser does, so regex `$`, `.`
/// and every offset are the same in Rust and in the WebView.
struct FlatDoc {
    nodes: Vec<FlatNode>,
    flat: String,
}

/// Keep this set in sync with BLOCK_NAMES in inject.html.
fn is_search_block_tag(name: &str) -> bool {
    matches!(
        name,
        "address" | "article" | "aside" | "blockquote" | "body" | "caption"
            | "dd" | "div" | "dl" | "dt" | "fieldset" | "figcaption" | "figure"
            | "footer" | "form" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
            | "header" | "hr" | "li" | "main" | "nav" | "ol" | "p" | "pre"
            | "section" | "table" | "tbody" | "td" | "tfoot" | "th" | "thead"
            | "tr" | "ul"
    )
}

/// Return true when the markup between two source text nodes creates a visual line boundary.
fn has_search_line_break(s: &str, start: usize, end: usize) -> bool {
    if start >= end || end > s.len() {
        return false;
    }
    let gap = &s[start..end];
    let lower = gap.to_ascii_lowercase();
    let mut i = 0usize;
    while i < gap.len() {
        let Some(rel) = gap[i..].find('<') else { break };
        i += rel;
        let rest = &gap[i..];
        let len = if rest.starts_with("<!--") {
            rest.find("-->").map(|p| p + 3)
        } else if rest.starts_with("<![CDATA[") {
            rest.find("]]>").map(|p| p + 3)
        } else {
            find_tag_end(rest.as_bytes())
        };
        let Some(len) = len else { break };
        let tag = &rest[..len];
        let name = tag_name(tag);
        if name == "br" || is_search_block_tag(&name) {
            return true;
        }
        // A text range can skip an entire script/style element. Do not mistake
        // markup-looking strings inside its content for real block tags.
        if matches!(name.as_str(), "script" | "style" | "title" | "noscript" | "template")
            && !tag.starts_with("</")
            && !tag.ends_with("/>")
        {
            let close = format!("</{name}");
            if let Some(p) = lower[i + len..].find(&close) {
                let close_start = i + len + p;
                if let Some(close_len) = find_tag_end(gap[close_start..].as_bytes()) {
                    i = close_start + close_len;
                    continue;
                }
            }
            break;
        }
        i += len;
    }
    false
}

fn normalize_lf(s: &str) -> (String, bool) {
    if s.contains('\r') {
        (s.replace("\r\n", "\n").replace('\r', "\n"), true)
    } else {
        (s.to_string(), false)
    }
}

fn build_flat_doc(s: &str) -> FlatDoc {
    let ranges = text_ranges(s);
    let mut nodes = Vec::new();
    let mut flat = String::new();
    let mut previous_html_end: Option<usize> = None;
    let mut pending_break = false;

    for (i, &(a, b)) in ranges.iter().enumerate() {
        if let Some(prev_end) = previous_html_end {
            if has_search_line_break(s, prev_end, a) {
                pending_break = true;
            }
        }
        let (text, raw_cr) = normalize_lf(&decode(&s[a..b]));
        let break_after = ranges
            .get(i + 1)
            .map(|(next_a, _)| has_search_line_break(s, b, *next_a))
            .unwrap_or(false);

        // Indentation between </p> and <p> is not a visual line: drop it, keep exactly one LF.
        if text.trim().is_empty() && (pending_break || break_after) {
            if break_after {
                pending_break = true;
            }
            previous_html_end = Some(b);
            continue;
        }
        if pending_break && !flat.is_empty() && !flat.ends_with('\n') {
            flat.push('\n');
        }
        pending_break = false;

        let fs = flat.len();
        flat.push_str(&text);
        let fe = flat.len();
        nodes.push(FlatNode { html: (a, b), flat: (fs, fe), text, raw_cr });
        previous_html_end = Some(b);
    }
    FlatDoc { nodes, flat }
}

/// Incremental byte -> UTF-16 offset converter. `flat` is already LF-normalized, so this is a
/// plain code-unit count. Offsets are requested in ascending order, which makes the whole
/// search O(n) instead of O(n * hits).
struct Utf16Cursor<'a> {
    s: &'a str,
    byte: usize,
    units: usize,
}

impl<'a> Utf16Cursor<'a> {
    fn new(s: &'a str) -> Self {
        Self { s, byte: 0, units: 0 }
    }
    fn at(&mut self, target: usize) -> usize {
        let target = target.min(self.s.len());
        if target < self.byte {
            self.byte = 0;
            self.units = 0;
        }
        self.units += self.s[self.byte..target].encode_utf16().count();
        self.byte = target;
        self.units
    }
}

/// Index of the first text node that overlaps `[ms, me)`, if any. A match made only of
/// virtual LFs touches no text: it can be neither highlighted nor replaced, so it is ignored.
fn first_node_touched(doc: &FlatDoc, ms: usize, me: usize) -> Option<usize> {
    let i = doc.nodes.partition_point(|n| n.flat.1 <= ms);
    match doc.nodes.get(i) {
        Some(n) if n.flat.0 < me => Some(i),
        _ => None,
    }
}

fn truncate_chars(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

fn head_tail(s: &str) -> (String, String) {
    if s.char_indices().nth(PROBE_CHARS * 2).is_none() {
        return (s.to_string(), String::new());
    }
    let head_end = s.char_indices().nth(PROBE_CHARS).map(|(i, _)| i).unwrap_or(s.len());
    let tail_start = s.char_indices().rev().nth(PROBE_CHARS - 1).map(|(i, _)| i).unwrap_or(0);
    (s[..head_end].to_string(), s[tail_start..].to_string())
}

// ───────────────────────────── search ─────────────────────────────

pub fn search_file(
    id: usize,
    path: &Path,
    re: &Regex,
    repl: Option<&str>,
    expand: bool,
    cancelled: &dyn Fn() -> bool,
) -> R<Vec<Hit>> {
    let mut zip = Archive::new(BufReader::new(File::open(path)?))?;
    let mut names: Vec<String> =
        zip.file_names().filter(|n| is_html_name(n)).map(String::from).collect();
    names.sort();
    let mut hits = Vec::new();

    for name in names {
        if cancelled() {
            break;
        }
        let mut s = String::new();
        if zip.by_name(&name)?.read_to_string(&mut s).is_err() {
            continue;
        }
        let doc = build_flat_doc(&s);
        let mut cursor = Utf16Cursor::new(&doc.flat);
        // Occurrence counter keyed by a hash: huge matches are not copied into the map.
        let mut seen: HashMap<u64, usize> = HashMap::new();
        for caps in re.captures_iter(doc.flat.as_str()) {
            // Do not silently drop a regex match when fancy-regex hits its
            // backtracking limit: report a per-file search error instead.
            let caps = caps.map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Regex evaluation failed in '{name}': {e}"),
                )
            })?;
            let Some(m) = caps.get(0) else { continue };
            if m.as_str().is_empty() || first_node_touched(&doc, m.start(), m.end()).is_none() {
                continue;
            }
            let start_utf16 = cursor.at(m.start());
            let end_utf16 = cursor.at(m.end());
            let key = {
                let mut h = DefaultHasher::new();
                m.as_str().hash(&mut h);
                h.finish()
            };
            let c = seen.entry(key).or_insert(0);
            let occ = *c;
            *c += 1;
            let (head, tail) = head_tail(m.as_str());
            let replacement = repl
                .map(|r| truncate_chars(&make_replacement(&caps, r, expand), PREVIEW_CHARS));
            hits.push(Hit {
                file_id: id,
                chapter: name.clone(),
                start_utf16,
                end_utf16,
                occ,
                before: ctx_before(&doc.flat, m.start(), 60).to_string(),
                matched: truncate_chars(m.as_str(), PREVIEW_CHARS),
                head,
                tail,
                after: ctx_after(&doc.flat, m.end(), 60).to_string(),
                replacement,
            });
            if hits.len() >= MAX_HITS_PER_FILE {
                return Ok(hits);
            }
        }
    }
    Ok(hits)
}

// ───────────────────────────── replace ─────────────────────────────

/// Applies `re` over the flattened text and writes the result back into the original HTML
/// without touching tag bytes. Text nodes that contain no match are copied byte-for-byte
/// (entities and line endings stay as they were). A match spanning several nodes puts the
/// whole replacement into the *first* node; the matched parts of the others are removed.
fn replace_across_nodes(
    s: &str,
    doc: &FlatDoc,
    re: &Regex,
    repl: &str,
    expand: bool,
) -> (String, usize) {
    // (flat_start, flat_end, expansion, first touched node)
    let mut matches: Vec<(usize, usize, String, usize)> = Vec::new();
    for caps in re.captures_iter(doc.flat.as_str()) {
        let Ok(caps) = caps else { continue };
        let Some(m) = caps.get(0) else { continue };
        if m.as_str().is_empty() {
            continue; // same rule as in search: empty matches are ignored
        }
        let Some(first) = first_node_touched(doc, m.start(), m.end()) else { continue };
        matches.push((m.start(), m.end(), make_replacement(&caps, repl, expand), first));
    }
    if matches.is_empty() {
        return (s.to_string(), 0);
    }
    let total = matches.len();

    let mut per_node: HashMap<usize, Vec<(usize, usize, String)>> = HashMap::new();
    for (ms, me, rep, first) in matches {
        let mut is_first = true;
        let mut i = first;
        while i < doc.nodes.len() && doc.nodes[i].flat.0 < me {
            let (fs, fe) = doc.nodes[i].flat;
            let ls = ms.max(fs) - fs;
            let le = me.min(fe) - fs;
            let ins = if is_first { rep.clone() } else { String::new() };
            per_node.entry(i).or_default().push((ls, le, ins));
            is_first = false;
            i += 1;
        }
    }

    let mut out = String::with_capacity(s.len());
    let mut last = 0usize;
    for (i, node) in doc.nodes.iter().enumerate() {
        let Some(mut segs) = per_node.remove(&i) else { continue };
        segs.sort_by_key(|(a, _, _)| *a);
        let mut t = String::with_capacity(node.text.len() + 16);
        let mut pos = 0usize;
        for (ls, le, ins) in segs {
            t.push_str(&node.text[pos..ls]);
            t.push_str(&ins);
            pos = le;
        }
        t.push_str(&node.text[pos..]);
        let mut enc = encode(&t);
        if node.raw_cr {
            enc = enc.replace('\n', "\r\n");
        }
        out.push_str(&s[last..node.html.0]);
        out.push_str(&enc);
        last = node.html.1;
    }
    out.push_str(&s[last..]);
    (out, total)
}

pub fn replace_in_html(s: &str, re: &Regex, repl: &str, expand: bool) -> (String, usize) {
    let doc = build_flat_doc(s);
    replace_across_nodes(s, &doc, re, repl, expand)
}

/// Rewrites the zip: entries from `changed` are written anew (deflate), the rest are copied "as is"
/// (raw copy); order and the uncompressed `mimetype` are preserved. Written via a temp file + rename.
/// `backup` - leaves a `.bak` copy next to the book; `stash` - saves the previous version
/// at the given path (used for the Undo history).
fn rewrite_zip(
    path: &Path,
    zin: &mut Archive,
    changed: &HashMap<String, Vec<u8>>,
    backup: bool,
    stash: Option<&Path>,
) -> R<()> {
    let tmp = path.with_extension("epub.tmp");
    {
        let mut zw = ZipWriter::new(BufWriter::new(File::create(&tmp)?));
        for i in 0..zin.len() {
            let f = zin.by_index(i)?;
            let name = f.name().to_string();
            if let Some(new) = changed.get(&name) {
                drop(f);
                let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
                zw.start_file(name, opts)?;
                zw.write_all(new)?;
            } else {
                zw.raw_copy_file(f)?;
            }
        }
        zw.finish()?.flush()?;
    }
    if backup {
        fs::copy(path, path.with_extension("epub.bak"))?;
    }
    if let Some(s) = stash {
        fs::copy(path, s)?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn replace_file(
    path: &Path,
    re: &Regex,
    repl: &str,
    expand: bool,
    backup: bool,
    stash: Option<&Path>,
) -> R<usize> {
    let mut zin = Archive::new(BufReader::new(File::open(path)?))?;
    let mut changed: HashMap<String, Vec<u8>> = HashMap::new();
    let mut total = 0usize;

    for i in 0..zin.len() {
        let mut f = zin.by_index(i)?;
        let name = f.name().to_string();
        if !is_html_name(&name) {
            continue;
        }
        let mut s = String::new();
        if f.read_to_string(&mut s).is_err() {
            continue;
        }
        let (new, n) = replace_in_html(&s, re, repl, expand);
        if n > 0 {
            changed.insert(name, new.into_bytes());
            total += n;
        }
    }
    if total == 0 {
        return Ok(0);
    }
    rewrite_zip(path, &mut zin, &changed, backup, stash)?;
    Ok(total)
}

/// Saves chapters edited in the WebView. Everything before the `<html` tag (xml declaration, doctype)
/// is taken from the original; the rest is the markup sent by the page.
pub fn save_chapters(
    path: &Path,
    items: Vec<(String, String)>,
    backup: bool,
    stash: Option<&Path>,
) -> R<usize> {
    let mut zin = Archive::new(BufReader::new(File::open(path)?))?;
    let mut changed: HashMap<String, Vec<u8>> = HashMap::new();
    for (name, html) in items {
        let orig = read_string(&mut zin, &name)?;
        let head = orig.to_ascii_lowercase().find("<html").map(|p| &orig[..p]).unwrap_or("");
        changed.insert(name, format!("{head}{html}").into_bytes());
    }
    rewrite_zip(path, &mut zin, &changed, backup, stash)?;
    Ok(changed.len())
}

// ───────────────────────────── book ─────────────────────────────

#[derive(Serialize)]
pub struct Chapter {
    pub path: String,
    pub label: String,
}

#[derive(Serialize)]
pub struct BookInfo {
    pub title: String,
    pub spine: Vec<Chapter>,
}

fn read_string(z: &mut Archive, name: &str) -> R<String> {
    let mut s = String::new();
    z.by_name(name)?.read_to_string(&mut s)?;
    Ok(s)
}

fn resolve(base: &str, href: &str) -> String {
    let href = href.split('#').next().unwrap_or("");
    let href = percent_encoding::percent_decode_str(href).decode_utf8_lossy().into_owned();
    let mut parts: Vec<&str> = if base.is_empty() { vec![] } else { base.split('/').collect() };
    for seg in href.split('/') {
        match seg {
            ".." => {
                parts.pop();
            }
            "." | "" => {}
            s => parts.push(s),
        }
    }
    parts.join("/")
}

fn stem(path: &str) -> String {
    let f = path.rsplit('/').next().unwrap_or(path);
    f.rsplit_once('.').map(|x| x.0).unwrap_or(f).to_string()
}

fn name_is(n: &roxmltree::Node, want: &str) -> bool {
    n.is_element() && n.tag_name().name() == want
}

pub fn book_info(z: &mut Archive) -> R<BookInfo> {
    let c = read_string(z, "META-INF/container.xml")?;
    let cd = roxmltree::Document::parse(c.trim_start_matches('\u{feff}'))?;
    let opf_path = cd
        .descendants()
        .find(|n| name_is(n, "rootfile"))
        .and_then(|n| n.attribute("full-path"))
        .ok_or("container.xml: no rootfile")?
        .to_string();
    let base = opf_path.rsplit_once('/').map(|x| x.0).unwrap_or("").to_string();

    let o = read_string(z, &opf_path)?;
    let od = roxmltree::Document::parse(o.trim_start_matches('\u{feff}'))?;
    let title = od
        .descendants()
        .find(|n| name_is(n, "title"))
        .and_then(|n| n.text())
        .unwrap_or("")
        .trim()
        .to_string();

    let mut manifest: HashMap<&str, (&str, &str)> = HashMap::new();
    for n in od.descendants().filter(|n| name_is(n, "item")) {
        if let (Some(id), Some(h)) = (n.attribute("id"), n.attribute("href")) {
            manifest.insert(id, (h, n.attribute("media-type").unwrap_or("")));
        }
    }

    // Chapter titles come from toc.ncx, if there is one.
    let mut labels: HashMap<String, String> = HashMap::new();
    if let Some((h, _)) = manifest.values().find(|v| v.1 == "application/x-dtbncx+xml") {
        let p = resolve(&base, h);
        let ncx_base = p.rsplit_once('/').map(|x| x.0).unwrap_or("").to_string();
        if let Ok(x) = read_string(z, &p) {
            if let Ok(d) = roxmltree::Document::parse(x.trim_start_matches('\u{feff}')) {
                for np in d.descendants().filter(|n| name_is(n, "navPoint")) {
                    let label = np
                        .children()
                        .find(|c| name_is(c, "navLabel"))
                        .and_then(|l| l.descendants().find(|t| name_is(t, "text")))
                        .and_then(|t| t.text())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let src = np
                        .children()
                        .find(|c| name_is(c, "content"))
                        .and_then(|c| c.attribute("src"));
                    if let Some(src) = src {
                        labels.entry(resolve(&ncx_base, src)).or_insert(label);
                    }
                }
            }
        }
    }

    let mut spine = Vec::new();
    for n in od.descendants().filter(|n| name_is(n, "itemref")) {
        if let Some((h, _)) = n.attribute("idref").and_then(|i| manifest.get(i)) {
            let path = resolve(&base, h);
            let label = labels
                .get(&path)
                .cloned()
                .filter(|l| !l.is_empty())
                .unwrap_or_else(|| stem(&path));
            spine.push(Chapter { path, label });
        }
    }
    Ok(BookInfo { title, spine })
}

// ───────────────────── serving resources to the WebView ─────────────────────

/// Content-Type for an html resource, and the page with the injected highlight/theme/zoom script.
pub fn html_response(name: &str, bytes: &[u8]) -> (&'static str, Vec<u8>) {
    let s = String::from_utf8_lossy(bytes);
    let lower = s.to_ascii_lowercase();
    let page = match lower.rfind("</body>") {
        Some(p) => format!("{}{}{}", &s[..p], INJECT, &s[p..]),
        None => format!("{s}{INJECT}"),
    };
    let ct = if SERVE_XHTML_AS_XML && name.to_ascii_lowercase().ends_with(".xhtml") {
        "application/xhtml+xml; charset=utf-8"
    } else {
        "text/html; charset=utf-8"
    };
    (ct, page.into_bytes())
}