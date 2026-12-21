//! Terminal emulation backed by libghostty-vt.
//!
//! The PTY is still spawned through alacritty's `tty` module; this module owns
//! the IO loop that reads from it and feeds libghostty-vt.

use std::{
    borrow::Cow,
    cell::{Cell as StdCell, RefCell},
    convert::Infallible,
    ffi::OsString,
    io::{self, ErrorKind, Read, Write},
    num::NonZeroUsize,
    ops::Range as StdRange,
    os::{fd::AsRawFd, unix::ffi::OsStringExt as _},
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc, LazyLock, Once,
        mpsc::{self, Receiver, Sender, TryRecvError},
    },
    time::{Duration, Instant},
};

use alacritty_terminal::{
    event::{OnResize, WindowSize},
    tty::{self, EventedPty, EventedReadWrite},
};
use anyhow::{Context as _, Result};
use collections::HashMap;
use futures::channel::mpsc::UnboundedSender;
use gpui::{Bounds, Keystroke, RenderImage, point, size};
use libghostty_vt::{
    Terminal as GhosttyTerminal,
    color::{Palette, Rgb as RgbColor},
    effect::{
        self, ClipboardLocation, ClipboardWriteError, ConformanceLevel, DeviceAttributeFeature,
        DeviceAttributes, DeviceType, PrimaryDeviceAttributes, ProgramStatusState,
        ProgressState as GhosttyProgressState, SecondaryDeviceAttributes, SemanticPromptKind,
    },
    fmt::Formatter,
    grid_ref::{GridRef, TrackedGridRef},
    key::{
        Action as KeyAction, Encoder as KeyEncoder, Event as KeyEvent, Key, Mods as KeyMods,
        OptionAsAlt,
    },
    kitty::graphics::{Image as KittyImage, ImageFormat as KittyImageFormat},
    mode::Mode,
    point::{Coordinate as PointCoordinate, Point as GhosttyPoint, Space as PointSpace},
    render::{
        CellIterator, Dirty, ImageIterator, ImageLayer, ImageProtocol, RenderState, RowId,
        RowIteration, RowIterator, Snapshot,
    },
    report::{ColorScheme, SizeReportSize},
    screen::{CellContentTag, CellWide, RowSemanticPrompt, Screen},
    search::{MatchBuffer, Search as GhosttySearch},
    selection::Selection as GhosttySelection,
    style::{Style, StyleColor, Underline},
    sys,
    terminal::{
        CompressionActivity, CompressionMode, CompressionResult, CursorStyle, ScrollViewport,
    },
};
use parking_lot::{Mutex, MutexGuard};
use polling::{Event as PollEvent, Events, PollMode, Poller};
use theme::{Appearance, Theme};
use util::paths::{PathStyle, UrlExt as _};
use vte::ansi::{Color, NamedColor, Rgb};

use crate::{
    Cell, Content, Cursor, CursorShape, Hyperlink, HyperlinkData, IndexedCell, Modes, Point,
    ProgramState, ProgramStatusKind, ProgramStatusReport, ProgressState, PtyEvent, Range,
    RenderableCells, Scroll, Search, Selection, SelectionAnchor, SelectionRange, SelectionSide,
    SelectionType, TerminalBackendEvent, TerminalBounds, TerminalImage, TerminalImageLayer,
    TerminalProgress, ViMotion, WorkingDirectoryReport, adjusted_last_hovered_word,
    get_color_at_index,
    mappings::{colors::to_vte_rgb, keys::to_esc_str},
    pty_info::ProcessIdGetter,
    terminal_settings::{AlternateScroll, CursorShape as SettingsCursorShape},
};

#[cfg(windows)]
compile_error!("the `ghostty` terminal backend does not support Windows yet");

/// Keys under which alacritty's `Pty` registers its file and child-exit
/// signal with the poller.
const PTY_READ_WRITE_TOKEN: usize = 0;
const PTY_CHILD_EVENT_TOKEN: usize = 1;

const READ_BUFFER_SIZE: usize = 0x10_0000;
/// Bytes parsed before the IO loop turns to input and timers again, so a flood
/// of output doesn't starve them.
const MAX_LOCKED_READ: usize = u16::MAX as usize;
/// Poll events handled per wake-up.
const POLL_EVENTS: NonZeroUsize = NonZeroUsize::new(64).unwrap();

/// Characters that end a word for double-click selection, matching alacritty's.
const WORD_BOUNDARY_CHARS: &[char] = &[
    ',', '│', '`', '|', ':', '"', '\'', ' ', '(', ')', '[', ']', '{', '}', '<', '>', '\t', '─',
];

const BRACKET_PAIRS: [(char, char); 4] = [('(', ')'), ('[', ']'), ('{', '}'), ('<', '>')];

/// The terminal stays locked while a bracket's partner is searched for.
const MAX_BRACKET_SEARCH_LINES: i32 = 1000;

pub(super) type HyperlinkHandle = Infallible;

#[derive(Clone, Debug)]
pub(super) enum SearchData {
    Literal(String),
    Regex(regex::Regex),
}

#[derive(Clone)]
pub(super) struct TermConfig {
    pub(super) scrolling_history: usize,
    cursor_shape: SettingsCursorShape,
    clipboard_writes: bool,
}

/// Zed-owned copy of a rendered cell.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(super) struct CellData {
    character: char,
    fg: Color,
    bg: Color,
    flags: CellFlags,
    /// Every frame copies every cell, so the rarely set fields live behind one pointer.
    extra: Option<Arc<CellExtra>>,
}

#[derive(Debug, Eq, PartialEq)]
struct CellExtra {
    zerowidth: Option<Box<[char]>>,
    hyperlink: Option<Hyperlink>,
}

impl Default for CellData {
    fn default() -> Self {
        Self {
            character: ' ',
            fg: Color::Named(NamedColor::Foreground),
            bg: Color::Named(NamedColor::Background),
            flags: CellFlags::default(),
            extra: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct CellFlags(u16);

impl CellFlags {
    const INVERSE: u16 = 1 << 0;
    const WIDE_CHAR_SPACER: u16 = 1 << 1;
    const DIM: u16 = 1 << 2;
    const UNDERLINE: u16 = 1 << 3;
    const UNDERCURL: u16 = 1 << 4;
    const STRIKEOUT: u16 = 1 << 5;
    const BOLD: u16 = 1 << 6;
    const ITALIC: u16 = 1 << 7;

    fn has(self, flag: u16) -> bool {
        self.0 & flag != 0
    }

    fn set(&mut self, flag: u16, value: bool) {
        if value {
            self.0 |= flag;
        }
    }
}

pub(super) type GridIter<'a> = Box<dyn Iterator<Item = IndexedCell> + 'a>;

/// How long a program may hold the screen before its updates are shown anyway.
const RENDER_HOLD_TIMEOUT: Duration = Duration::from_secs(1);

/// Memory for kitty graphics images per screen, Ghostty's default.
const KITTY_IMAGE_STORAGE_LIMIT: u64 = 320_000_000;

/// Output-free time before scrollback compression starts, as in Ghostty.
const COMPRESSION_IDLE: Duration = Duration::from_millis(250);

/// Pause between compression steps, which releases the lock in between.
const COMPRESSION_STEP: Duration = Duration::from_millis(1);

/// DECSCUSR 0: switch to the default cursor style.
const RESET_CURSOR_STYLE: &[u8] = b"\x1b[0 q";

/// libghostty's render objects and the cells copied out of them.
struct Renderer {
    state: RenderState<'static>,
    rows: RowIterator<'static>,
    cells: CellIterator<'static>,
    /// Each viewport row's cells, kept until libghostty marks the row dirty.
    row_cells: Vec<(RowId, Vec<CellData>)>,
    /// The scroll position and cursor that go with `row_cells`.
    display_offset: usize,
    cursor: Cursor,
    /// The cursor's shape, also while the program hides it.
    cursor_style: CursorShape,
    cursor_blinking: bool,
    /// When the running program began holding back its updates. Until it
    /// ends or times out, the rows copied at the last refresh keep being shown.
    held_since: Option<Instant>,
    /// Whether a program may hold back its updates at all.
    holds_allowed: bool,
    images: ImageIterator<'static>,
    /// The render state's image placements generation as of `placements`.
    placements_generation: Option<u64>,
    placements: Vec<TerminalImage>,
    /// Pixels of the images in `placements`, by image id and generation.
    textures: HashMap<(u32, u64), Arc<RenderImage>>,
    /// Whether a frame was shown since the last refresh. A hold that starts
    /// then refreshes first, so a program that draws back to back still has
    /// a complete frame shown for each frame Zed draws: the first it finished
    /// since the last one shown.
    shown_since_refresh: bool,
}

#[derive(Clone)]
struct Frame {
    cells: Vec<IndexedCell>,
    display_offset: usize,
    cursor: Cursor,
    cursor_style: CursorShape,
    cursor_char: char,
    cursor_blinking: bool,
    images: Vec<TerminalImage>,
}

pub(super) struct Term {
    terminal: GhosttyTerminal<'static>,
    /// Shared with the render hold callback, which captures a frame into it.
    renderer: Rc<RefCell<Renderer>>,
    config: TermConfig,
    /// The theme whose colors libghostty reports to programs.
    theme: Option<Arc<Theme>>,
    /// Shared with the callback that answers color scheme queries.
    color_scheme: Rc<StdCell<Option<ColorScheme>>>,
    selection: Option<TermSelection>,
    /// A cell of the command output the context menu offered to select.
    command_output_anchor: Option<CellAnchor>,
    /// Where vi mode's cursor is, while vi mode is on.
    vi_cursor: Option<CellAnchor>,
    cursor_blinking: StdCell<bool>,
    events: EventSink,
    key_encoder: KeyEncoder<'static>,
    key_event: KeyEvent<'static>,
}

/// The selection as Zed last set it; libghostty keeps its own copy in grid coordinates.
struct TermSelection {
    selection: Selection,
    /// Follows the start's cell as output scrolls it.
    start: TrackedGridRef<'static>,
    /// The screen `start` belongs to.
    screen: Screen,
}

struct CellAnchor {
    /// Follows the cell as output scrolls it.
    cell: TrackedGridRef<'static>,
    /// The screen `cell` belongs to.
    screen: Screen,
}

// SAFETY: libghostty-vt has no thread affinity. Its headers document using
// one terminal from an IO thread and a renderer thread as long as access is
// serialized by a lock, which `TermLock` provides; `Term` is never used
// without holding it. The `Rc`s are shared only with callbacks owned by the
// terminal, which run under the same lock.
unsafe impl Send for Term {}

pub(super) struct TermLock(Mutex<Term>);

impl TermLock {
    pub(super) fn lock(&self) -> MutexGuard<'_, Term> {
        self.0.lock()
    }

    pub(super) fn lock_unfair(&self) -> MutexGuard<'_, Term> {
        self.0.lock()
    }
}

#[derive(Clone)]
struct EventSink {
    sender: UnboundedSender<PtyEvent>,
    generation: u64,
}

impl EventSink {
    fn send(&self, event: TerminalBackendEvent) {
        self.sender
            .unbounded_send(PtyEvent::Event(event, self.generation))
            .ok();
    }
}

pub(super) fn display_only_term_config(
    scrolling_history: usize,
    cursor_shape: SettingsCursorShape,
) -> TermConfig {
    TermConfig {
        scrolling_history,
        cursor_shape,
        clipboard_writes: false,
    }
}

pub(super) fn pty_term_config(
    scrolling_history: usize,
    cursor_shape: SettingsCursorShape,
) -> TermConfig {
    TermConfig {
        scrolling_history,
        cursor_shape,
        clipboard_writes: true,
    }
}

pub(super) fn set_default_cursor_style(config: &mut TermConfig, cursor_shape: SettingsCursorShape) {
    config.cursor_shape = cursor_shape;
}

pub(super) fn apply_config(term: &TermLock, config: &TermConfig) {
    let mut term = term.lock();
    term.config = config.clone();
    set_scrollback_limit(&mut term.terminal, config.scrolling_history);
    // Applies at the next DECSCUSR reset, so a style the program chose is kept.
    apply_cursor_style(&mut term.terminal, config.cursor_shape);
}

/// Limits history by lines only; libghostty's default byte limit keeps a few hundred lines.
fn set_scrollback_limit(terminal: &mut GhosttyTerminal, lines: usize) {
    terminal
        .set_scrollback_max_bytes(Some(usize::MAX))
        .and_then(|terminal| terminal.set_scrollback_max_lines(Some(lines)))
        .expect("set scrollback limit");
}

/// Gives libghostty the theme's colors, which it reports to programs that ask.
pub(super) fn set_theme(term: &mut Term, theme: &Arc<Theme>) {
    if term
        .theme
        .as_ref()
        .is_some_and(|applied| Arc::ptr_eq(applied, theme))
    {
        return;
    }
    let color = |index| {
        let rgb = to_vte_rgb(get_color_at_index(index, theme));
        RgbColor {
            r: rgb.r,
            g: rgb.g,
            b: rgb.b,
        }
    };
    term.terminal
        .set_default_fg_color(Some(color(256)))
        .expect("set foreground color")
        .set_default_bg_color(Some(color(257)))
        .expect("set background color")
        .set_default_cursor_color(Some(color(258)))
        .expect("set cursor color")
        .set_default_color_palette(Some(Palette(std::array::from_fn(color))))
        .expect("set color palette");
    term.theme = Some(theme.clone());

    let scheme = match theme.appearance {
        Appearance::Light => ColorScheme::Light,
        Appearance::Dark => ColorScheme::Dark,
    };
    let previous = term.color_scheme.replace(Some(scheme));
    // Programs that enabled mode 2031 are told when the scheme flips, and
    // usually query the new colors next.
    if previous.is_some_and(|previous| previous != scheme)
        && term
            .terminal
            .mode(Mode::COLOR_SCHEME_REPORT)
            .expect("read color scheme report mode")
    {
        let mut report = [0; 16];
        let length = scheme
            .encode(&mut report)
            .expect("encode color scheme report");
        term.events.send(TerminalBackendEvent::PtyWrite(
            String::from_utf8_lossy(&report[..length]).into_owned(),
        ));
    }
}

/// Longest program-supplied text shown outside the terminal, in characters.
const MAX_DISPLAY_TEXT: usize = 256;

/// Program-supplied text made safe to show outside the terminal: without
/// control, format (such as text direction overrides) or separator characters,
/// invisible fillers, and shortened.
fn display_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .filter(|&character| {
            !character.is_control()
                && !matches!(
                    character,
                    '\u{00AD}'
                        | '\u{0600}'..='\u{0605}'
                        | '\u{061C}'
                        | '\u{06DD}'
                        | '\u{070F}'
                        | '\u{0890}'..='\u{0891}'
                        | '\u{08E2}'
                        | '\u{115F}'..='\u{1160}'
                        | '\u{180E}'
                        | '\u{200B}'..='\u{200F}'
                        | '\u{2028}'..='\u{202E}'
                        | '\u{2060}'..='\u{206F}'
                        | '\u{3164}'
                        | '\u{FEFF}'
                        | '\u{FFA0}'
                        | '\u{FFF9}'..='\u{FFFB}'
                        | '\u{110BD}'
                        | '\u{110CD}'
                        | '\u{13430}'..='\u{1343F}'
                        | '\u{1BCA0}'..='\u{1BCA3}'
                        | '\u{1D173}'..='\u{1D17A}'
                        | '\u{E0000}'..='\u{E007F}'
                )
        })
        .take(MAX_DISPLAY_TEXT)
        .collect()
}

/// Reads an OSC 7 report as libghostty stores it, unparsed: `file://host/path`
/// with percent-encoding, or kitty's `kitty-shell-cwd://host/path` without.
/// Like Ghostty, ignores reports without a host and bare paths (OSC 9;9 and
/// OSC 1337 `CurrentDir`), which can't say which machine they are on.
fn parse_working_directory_url(url: &[u8]) -> Option<WorkingDirectoryReport> {
    let (location, percent_encoded) = if let Some(location) = url.strip_prefix(b"file://") {
        (location, true)
    } else {
        (url.strip_prefix(b"kitty-shell-cwd://")?, false)
    };
    let path_start = location.iter().position(|&byte| byte == b'/')?;
    let (host, path) = location.split_at(path_start);
    if host.is_empty() {
        return None;
    }
    let decode = |bytes: &[u8]| -> Vec<u8> {
        if percent_encoded {
            percent_encoding::percent_decode(bytes).collect()
        } else {
            bytes.to_vec()
        }
    };
    Some(WorkingDirectoryReport {
        host: String::from_utf8(decode(host)).ok()?,
        path: PathBuf::from(OsString::from_vec(decode(path))),
    })
}

/// Writes bytes after aborting any escape sequence a previous writer left unfinished.
fn write_from_ground(terminal: &mut GhosttyTerminal<'static>, bytes: &[u8]) {
    if !terminal.is_vt_ground().expect("read parser state") {
        // CAN cancels the sequence in progress.
        terminal.vt_write(b"\x18");
    }
    terminal.vt_write(bytes);
}

fn apply_cursor_style(terminal: &mut GhosttyTerminal<'static>, shape: SettingsCursorShape) {
    let style = match shape {
        SettingsCursorShape::Block => CursorStyle::Block,
        SettingsCursorShape::Underline => CursorStyle::Underline,
        SettingsCursorShape::Bar => CursorStyle::Bar,
        SettingsCursorShape::Hollow => CursorStyle::BlockHollow,
    };
    terminal
        .set_default_cursor_style(Some(style))
        .expect("set default cursor style")
        .set_default_cursor_blink(Some(false))
        .expect("set default cursor blink");
}

const DEVICE_ATTRIBUTES: PrimaryDeviceAttributes = PrimaryDeviceAttributes::new(
    ConformanceLevel::VT220,
    &[
        DeviceAttributeFeature::COLUMNS_132,
        DeviceAttributeFeature::SELECTIVE_ERASE,
        DeviceAttributeFeature::ANSI_COLOR,
    ],
);

pub(super) fn new_term(
    config: &TermConfig,
    bounds: TerminalBounds,
    events_tx: UnboundedSender<PtyEvent>,
    alternate_scroll: AlternateScroll,
    generation: u64,
) -> Arc<TermLock> {
    // Other terminals wait here until the decoder is installed, so this runs
    // before any libghostty call.
    static PNG_DECODER: Once = Once::new();
    PNG_DECODER.call_once(|| {
        static DECODER: sys::RustPngDecoder = sys::RustPngDecoder::new();
        sys::PNG_DECODER
            .install(&DECODER)
            .expect("install PNG decoder");
    });
    let events = EventSink {
        sender: events_tx,
        generation,
    };
    let (columns, rows) = grid_size(bounds);
    let mut terminal = GhosttyTerminal::new(columns, rows).expect("create libghostty terminal");
    set_scrollback_limit(&mut terminal, config.scrolling_history);
    terminal
        .set_kitty_image_storage_limit(Some(KITTY_IMAGE_STORAGE_LIMIT))
        .expect("enable kitty graphics");
    apply_cursor_style(&mut terminal, config.cursor_shape);
    terminal.vt_write(RESET_CURSOR_STYLE);
    // Size multi-codepoint characters, such as flags and emoji sequences, as
    // one grapheme cluster, like Ghostty does by default.
    terminal
        .set_default_mode(Mode::GRAPHEME_CLUSTER, true)
        .expect("enable grapheme clustering");
    if let AlternateScroll::Off = alternate_scroll {
        terminal
            .set_default_mode(Mode::ALT_SCROLL, false)
            .expect("disable alternate scroll");
    }

    let renderer = Rc::new(RefCell::new(Renderer::new()));
    let color_scheme = Rc::new(StdCell::new(None));
    register_effects(
        &mut terminal,
        EffectHandler {
            events: events.clone(),
            renderer: renderer.clone(),
            color_scheme: color_scheme.clone(),
        },
        config.clipboard_writes,
    )
    .expect("register terminal effects");

    let mut term = Term {
        terminal,
        renderer,
        config: config.clone(),
        theme: None,
        color_scheme,
        selection: None,
        command_output_anchor: None,
        vi_cursor: None,
        cursor_blinking: StdCell::new(false),
        events,
        key_encoder: KeyEncoder::new().expect("create key encoder"),
        key_event: KeyEvent::new().expect("create key event"),
    };
    resize(&mut term, bounds);
    Arc::new(TermLock(Mutex::new(term)))
}

/// Answers what the terminal asks of its host. A panic inside a handler
/// aborts the process, so handlers ignore states that a newer libghostty may add.
struct EffectHandler {
    events: EventSink,
    renderer: Rc<RefCell<Renderer>>,
    color_scheme: Rc<StdCell<Option<ColorScheme>>>,
}

fn register_effects(
    terminal: &mut GhosttyTerminal<'static>,
    handler: EffectHandler,
    clipboard_writes: bool,
) -> Result<()> {
    let effects = terminal
        .register_effects(handler)?
        .with_on_pty_write()?
        .with_on_bell()?
        .with_on_title_changed()?
        .with_on_size()?
        .with_on_device_attributes()?
        .with_on_xtversion()?
        .with_on_color_scheme()?
        .with_on_desktop_notification()?
        .with_on_progress_report()?
        .with_on_program_status()?
        .with_on_semantic_prompt()?
        .with_on_pwd_changed()?
        .with_on_reset()?
        .with_on_render_hold()?;
    if clipboard_writes {
        effects.with_on_clipboard_write()?;
    }
    Ok(())
}

impl effect::OnPtyWrite for EffectHandler {
    fn on_pty_write<'t>(&mut self, _: &'t GhosttyTerminal<'_>, data: &'t [u8]) {
        self.events.send(TerminalBackendEvent::PtyWrite(
            String::from_utf8_lossy(data).into_owned(),
        ))
    }
}

impl effect::OnBell for EffectHandler {
    fn on_bell(&mut self, _: &GhosttyTerminal<'_>) {
        self.events.send(TerminalBackendEvent::Bell)
    }
}

impl effect::OnTitleChanged for EffectHandler {
    fn on_title_changed(&mut self, terminal: &GhosttyTerminal<'_>) {
        let title = match terminal.title() {
            Ok(title) => title,
            Err(error) => return log::error!("failed to read terminal title: {error}"),
        };
        self.events.send(if title.is_empty() {
            TerminalBackendEvent::ResetTitle
        } else {
            TerminalBackendEvent::Title(String::from_utf8_lossy(title).into_owned())
        })
    }
}

impl effect::OnSize for EffectHandler {
    fn on_size(&mut self, terminal: &GhosttyTerminal<'_>) -> Option<SizeReportSize> {
        Some(SizeReportSize {
            rows: terminal.rows().ok()?,
            columns: terminal.cols().ok()?,
            cell_width: terminal.width_px().ok()? / u32::from(terminal.cols().ok()?.max(1)),
            cell_height: terminal.height_px().ok()? / u32::from(terminal.rows().ok()?.max(1)),
        })
    }
}

impl effect::OnDeviceAttributes for EffectHandler {
    fn on_device_attributes(&mut self, _: &GhosttyTerminal<'_>) -> Option<DeviceAttributes> {
        Some(DeviceAttributes {
            primary: DEVICE_ATTRIBUTES,
            secondary: SecondaryDeviceAttributes {
                device_type: DeviceType::VT220,
                firmware_version: 1,
                rom_cartridge: 0,
            },
            tertiary: Default::default(),
        })
    }
}

impl effect::OnXtversion for EffectHandler {
    fn on_xtversion<'t>(&mut self, _: &'t GhosttyTerminal<'_>) -> Option<&'t [u8]> {
        Some(b"zed")
    }
}

impl effect::OnColorScheme for EffectHandler {
    fn on_color_scheme(&mut self, _: &GhosttyTerminal<'_>) -> Option<ColorScheme> {
        self.color_scheme.get()
    }
}

impl effect::OnDesktopNotification for EffectHandler {
    fn on_desktop_notification<'t>(
        &mut self,
        _: &'t GhosttyTerminal<'_>,
        notification: effect::DesktopNotification<'t>,
    ) {
        self.events.send(TerminalBackendEvent::DesktopNotification {
            title: display_text(notification.title()),
            body: display_text(notification.body()),
        })
    }
}

impl effect::OnProgressReport for EffectHandler {
    fn on_progress_report<'t>(
        &mut self,
        _: &'t GhosttyTerminal<'_>,
        report: effect::ProgressReport<'t>,
    ) {
        let state = match report.state() {
            Ok(GhosttyProgressState::Remove) => {
                return self.events.send(TerminalBackendEvent::Progress(None));
            }
            Ok(GhosttyProgressState::Set) => ProgressState::Normal,
            Ok(GhosttyProgressState::Indeterminate) => ProgressState::Indeterminate,
            Ok(GhosttyProgressState::Error) => ProgressState::Error,
            Ok(GhosttyProgressState::Pause) => ProgressState::Paused,
            _ => return,
        };
        self.events
            .send(TerminalBackendEvent::Progress(Some(TerminalProgress {
                state,
                percent: report.progress(),
            })))
    }
}

impl effect::OnProgramStatus for EffectHandler {
    fn on_program_status<'t>(
        &mut self,
        _: &'t GhosttyTerminal<'_>,
        report: effect::ProgramStatus<'t>,
    ) {
        let id = String::from_utf8_lossy(report.id()).into_owned();
        let state = match report.state() {
            Ok(ProgramStatusState::Idle) => ProgramState::Idle,
            Ok(ProgramStatusState::Working) => ProgramState::Working,
            Ok(ProgramStatusState::Done) => ProgramState::Done,
            Ok(ProgramStatusState::Blocked) => ProgramState::Blocked,
            Ok(ProgramStatusState::Error) => ProgramState::Error,
            Ok(ProgramStatusState::Clear) => {
                return self
                    .events
                    .send(TerminalBackendEvent::ProgramStatusClear(id));
            }
            _ => return,
        };
        self.events
            .send(TerminalBackendEvent::ProgramStatus(ProgramStatusReport {
                id,
                state,
                kind: match report.kind() {
                    Ok(effect::ProgramStatusKind::Permission) => {
                        Some(ProgramStatusKind::Permission)
                    }
                    Ok(effect::ProgramStatusKind::Question) => Some(ProgramStatusKind::Question),
                    Ok(effect::ProgramStatusKind::Auth) => Some(ProgramStatusKind::Auth),
                    _ => None,
                },
                progress: report.progress(),
                app: display_text(report.app()),
                title: display_text(report.title()),
                message: display_text(report.message()),
            }))
    }
}

impl effect::OnSemanticPrompt for EffectHandler {
    fn on_semantic_prompt<'t>(
        &mut self,
        _: &'t GhosttyTerminal<'_>,
        event: effect::SemanticPrompt<'t>,
    ) {
        match event.kind() {
            Ok(SemanticPromptKind::PromptStart) => {
                self.events.send(TerminalBackendEvent::PromptStart)
            }
            Ok(SemanticPromptKind::OutputStart) => {
                let command = event
                    .command()
                    .split(u8::is_ascii_whitespace)
                    .map(display_text)
                    .filter(|word| !word.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                self.events
                    .send(TerminalBackendEvent::CommandStart(command));
            }
            Ok(SemanticPromptKind::CommandEnd) => self
                .events
                .send(TerminalBackendEvent::CommandEnd(event.exit_code())),
            _ => {}
        }
    }
}

impl effect::OnPwdChanged for EffectHandler {
    fn on_pwd_changed(&mut self, terminal: &GhosttyTerminal<'_>) {
        let pwd = match terminal.pwd() {
            Ok(pwd) => pwd,
            Err(error) => return log::error!("failed to read working directory: {error}"),
        };
        if pwd.is_empty() {
            self.events
                .send(TerminalBackendEvent::WorkingDirectory(None));
        } else if let Some(report) = parse_working_directory_url(pwd) {
            self.events
                .send(TerminalBackendEvent::WorkingDirectory(Some(report)));
        } else {
            log::debug!(
                "ignoring working directory report {:?}",
                String::from_utf8_lossy(pwd)
            );
        }
    }
}

impl effect::OnReset for EffectHandler {
    fn on_reset(&mut self, _: &GhosttyTerminal<'_>) {
        // A reset clears the title without reporting the change. It clears the
        // working directory too, but the shell is still where it was, so its
        // last report stays in use.
        self.events.send(TerminalBackendEvent::ResetTitle)
    }
}

impl effect::OnClipboardWrite for EffectHandler {
    fn on_clipboard_write<'t>(
        &mut self,
        _: &'t GhosttyTerminal<'_>,
        write: effect::ClipboardWrite<'t>,
    ) -> effect::Replied {
        let text = write
            .contents()
            .find(|content| content.mime == b"text/plain")
            .map(|content| String::from_utf8_lossy(content.data).into_owned());
        match text {
            Some(text) => {
                self.events.send(match write.location() {
                    ClipboardLocation::Standard => TerminalBackendEvent::ClipboardStore(text),
                    ClipboardLocation::Selection | ClipboardLocation::Primary => {
                        TerminalBackendEvent::PrimaryStore(text)
                    }
                });
                write.reply(Ok(())).finish()
            }
            None => write.reply(Err(ClipboardWriteError::Unsupported)).finish(),
        }
    }
}

impl effect::OnRenderHold for EffectHandler {
    fn on_render_hold(&mut self, terminal: &GhosttyTerminal<'_>, held: bool) {
        let Ok(mut renderer) = self.renderer.try_borrow_mut() else {
            log::error!("render hold changed while the renderer was in use");
            return;
        };
        if !renderer.holds_allowed {
            return;
        }
        if held && renderer.shown_since_refresh {
            renderer.refresh(terminal);
        }
        renderer.held_since = held.then(Instant::now);
    }
}

fn grid_size(bounds: TerminalBounds) -> (u16, u16) {
    (
        bounds.num_columns().clamp(1, u16::MAX as usize) as u16,
        bounds.num_lines().clamp(1, u16::MAX as usize) as u16,
    )
}

fn window_size(bounds: TerminalBounds) -> WindowSize {
    let (num_cols, num_lines) = grid_size(bounds);
    WindowSize {
        num_lines,
        num_cols,
        cell_width: f32::from(bounds.cell_width()) as u16,
        cell_height: f32::from(bounds.line_height()) as u16,
    }
}

pub(super) fn resize(term: &mut Term, bounds: TerminalBounds) {
    let size = window_size(bounds);
    term.terminal
        .resize(
            size.num_cols,
            size.num_lines,
            u32::from(size.cell_width),
            u32::from(size.cell_height),
        )
        .expect("resize terminal");
}

/// Feeds bytes that arrive outside the PTY IO loop into a terminal.
///
/// libghostty keeps its parser state in the terminal, so a new parser first
/// aborts any escape sequence a previous one left unfinished.
pub(super) struct OutputParser {
    started: bool,
}

impl OutputParser {
    pub(super) fn new() -> Self {
        Self { started: false }
    }

    pub(super) fn advance(&mut self, term: &mut Term, bytes: &[u8]) {
        if std::mem::replace(&mut self.started, true) {
            term.terminal.vt_write(bytes);
        } else {
            write_from_ground(&mut term.terminal, bytes);
        }
    }
}

// --- PTY ---

impl From<&tty::Pty> for ProcessIdGetter {
    fn from(pty: &tty::Pty) -> Self {
        Self::new(pty.file().as_raw_fd(), pty.child().id())
    }
}

pub(super) fn current_child_signal_mask() -> io::Result<tty::SignalMask> {
    tty::SignalMask::current()
}

pub(super) fn pty_options(
    shell: Option<(String, Vec<String>)>,
    working_directory: Option<PathBuf>,
    env: impl IntoIterator<Item = (String, String)>,
    child_signal_mask: Option<tty::SignalMask>,
) -> tty::Options {
    tty::Options {
        shell: shell.map(|(program, args)| tty::Shell::new(program, args)),
        working_directory,
        drain_on_exit: true,
        env: env.into_iter().collect(),
        child_signal_mask,
    }
}

pub(super) fn open_pty(
    options: &tty::Options,
    bounds: TerminalBounds,
    window_id: u64,
) -> io::Result<tty::Pty> {
    tty::new(options, window_size(bounds), window_id)
}

enum Msg {
    Input(Cow<'static, [u8]>),
    Resize(WindowSize),
    Shutdown,
}

pub(super) struct PtySender {
    sender: Sender<Msg>,
    poller: Arc<Poller>,
}

impl PtySender {
    fn send(&self, msg: Msg) -> bool {
        self.sender.send(msg).is_ok() && self.poller.notify().is_ok()
    }

    pub(super) fn notify(&self, input: impl Into<Cow<'static, [u8]>>) {
        let input = input.into();
        if !input.is_empty() {
            self.send(Msg::Input(input));
        }
    }

    pub(super) fn resize(&self, bounds: TerminalBounds) {
        if !self.send(Msg::Resize(window_size(bounds))) {
            log::error!("failed to resize pty: IO loop is gone");
        }
    }

    pub(super) fn shutdown(&self) {
        if !self.send(Msg::Shutdown) {
            log::debug!("failed to shut down pty IO loop: already gone");
        }
    }
}

/// Lets programs hold back their updates until a frame is complete (mode 2026).
fn allow_render_holds(term: &mut Term) {
    term.renderer.borrow_mut().holds_allowed = true;
}

pub(super) fn spawn_event_loop(
    term: Arc<TermLock>,
    events_tx: UnboundedSender<PtyEvent>,
    pty: tty::Pty,
    drain_on_exit: bool,
) -> Result<PtySender> {
    let poller = Arc::new(Poller::new().context("failed to create pty poller")?);
    // Only this loop ends a hold that a program never ends itself, so
    // terminals without one show every update as it arrives.
    allow_render_holds(&mut term.lock());
    let (sender, receiver) = mpsc::channel();
    let io_loop = IoLoop {
        term,
        events: EventSink {
            sender: events_tx,
            generation: 0,
        },
        pty,
        poller: poller.clone(),
        receiver,
        drain_on_exit,
        pending_writes: Default::default(),
        compression_activity: None,
        compression_due: None,
    };
    std::thread::Builder::new()
        .name("terminal pty io".into())
        .spawn(move || io_loop.run())
        .context("failed to spawn pty IO thread")?;
    Ok(PtySender { sender, poller })
}

struct IoLoop {
    term: Arc<TermLock>,
    events: EventSink,
    pty: tty::Pty,
    poller: Arc<Poller>,
    receiver: Receiver<Msg>,
    drain_on_exit: bool,
    pending_writes: std::collections::VecDeque<(Cow<'static, [u8]>, usize)>,
    /// The terminal's compression activity when it was last checked.
    compression_activity: Option<CompressionActivity>,
    /// When to take the next compression step.
    compression_due: Option<Instant>,
}

impl IoLoop {
    fn run(mut self) {
        let mut interest = PollEvent::readable(0);
        // SAFETY: the pty outlives its registration; it is deregistered before being dropped.
        if let Err(error) = unsafe { self.pty.register(&self.poller, interest, PollMode::Level) } {
            log::error!("failed to register pty with poller: {error}");
            return;
        }

        let mut buffer = vec![0u8; READ_BUFFER_SIZE];
        let mut events = Events::with_capacity(POLL_EVENTS);
        'io: loop {
            let timeout = self.run_timers();
            events.clear();
            if let Err(error) = self.poller.wait(&mut events, timeout) {
                if error.kind() == ErrorKind::Interrupted {
                    continue;
                }
                log::error!("pty poll failed: {error}");
                break;
            }

            if !self.drain_messages() {
                break;
            }

            for event in events.iter() {
                match event.key {
                    PTY_CHILD_EVENT_TOKEN => {
                        if let Some(tty::ChildEvent::Exited(status)) = self.pty.next_child_event() {
                            if let Some(status) = status {
                                self.events.send(TerminalBackendEvent::ChildExit(status));
                            }
                            if self.drain_on_exit {
                                self.read(&mut buffer).ok();
                            }
                            self.events.send(TerminalBackendEvent::Exit);
                            self.events.send(TerminalBackendEvent::Wakeup);
                            break 'io;
                        }
                    }
                    PTY_READ_WRITE_TOKEN => {
                        if event.is_interrupt() {
                            continue;
                        }
                        if event.readable
                            && let Err(error) = self.read(&mut buffer)
                        {
                            // Linux reports EIO once the child side hangs up; the
                            // child-exit event follows.
                            #[cfg(target_os = "linux")]
                            if error.raw_os_error() == Some(libc::EIO) {
                                continue;
                            }
                            log::error!("failed to read from pty: {error}");
                            break 'io;
                        }
                        if event.writable
                            && let Err(error) = self.write()
                        {
                            log::error!("failed to write to pty: {error}");
                            break 'io;
                        }
                    }
                    _ => {}
                }
            }

            let needs_write = !self.pending_writes.is_empty();
            if needs_write != interest.writable {
                interest.writable = needs_write;
                if let Err(error) = self.pty.reregister(&self.poller, interest, PollMode::Level) {
                    log::error!("failed to update pty poll interest: {error}");
                    break;
                }
            }
        }
        self.pty.deregister(&self.poller).ok();
    }

    /// Ends an expired render hold and compresses scrollback once output pauses.
    /// Returns how long the poller may wait before this is due again.
    fn run_timers(&mut self) -> Option<Duration> {
        let mut term = self.term.lock();
        if expire_render_hold(&mut term) {
            self.events.send(TerminalBackendEvent::Wakeup);
        }

        let now = Instant::now();
        let activity = term
            .terminal
            .compression_activity()
            .expect("read compression activity");
        if self.compression_activity != Some(activity) {
            self.compression_activity = Some(activity);
            self.compression_due = Some(now + COMPRESSION_IDLE);
        } else if self.compression_due.is_some_and(|due| due <= now) {
            let result = term
                .terminal
                .compress(CompressionMode::Incremental)
                .expect("compress scrollback");
            self.compression_due = match result {
                CompressionResult::Pending => Some(now + COMPRESSION_STEP),
                // Later libghostty versions may add results.
                _ => None,
            };
        }

        let compression_wait = self
            .compression_due
            .map(|due| due.saturating_duration_since(now));
        let hold_wait = term.renderer.borrow().hold_time_left();
        compression_wait.into_iter().chain(hold_wait).min()
    }

    /// Returns false on shutdown.
    fn drain_messages(&mut self) -> bool {
        loop {
            match self.receiver.try_recv() {
                Ok(Msg::Input(input)) => self.pending_writes.push_back((input, 0)),
                Ok(Msg::Resize(size)) => self.pty.on_resize(size),
                Ok(Msg::Shutdown) | Err(TryRecvError::Disconnected) => return false,
                Err(TryRecvError::Empty) => return true,
            }
        }
    }

    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<()> {
        let mut parsed = 0;
        loop {
            match self.pty.reader().read(buffer) {
                Ok(0) => break,
                Ok(count) => {
                    self.term.lock().terminal.vt_write(&buffer[..count]);
                    parsed += count;
                    if parsed >= MAX_LOCKED_READ {
                        break;
                    }
                }
                Err(error) => match error.kind() {
                    ErrorKind::Interrupted => continue,
                    ErrorKind::WouldBlock => break,
                    _ => {
                        if parsed > 0 {
                            self.events.send(TerminalBackendEvent::Wakeup);
                        }
                        return Err(error);
                    }
                },
            }
        }
        if parsed > 0 {
            self.events.send(TerminalBackendEvent::Wakeup);
        }
        Ok(())
    }

    fn write(&mut self) -> std::io::Result<()> {
        while let Some((input, written)) = self.pending_writes.front_mut() {
            match self.pty.writer().write(&input[*written..]) {
                Ok(0) => break,
                Ok(count) => {
                    *written += count;
                    if *written == input.len() {
                        self.pending_writes.pop_front();
                    }
                }
                Err(error) => match error.kind() {
                    ErrorKind::Interrupted | ErrorKind::WouldBlock => break,
                    _ => return Err(error),
                },
            }
        }
        Ok(())
    }
}

// --- Coordinates ---

fn history_rows(term: &Term) -> usize {
    term.terminal
        .scrollback_rows()
        .expect("read scrollback rows")
}

fn screen_rows(term: &Term) -> usize {
    usize::from(term.terminal.rows().expect("read rows"))
}

fn screen_columns(term: &Term) -> usize {
    usize::from(term.terminal.cols().expect("read columns"))
}

/// Moves a point outside the grid onto its nearest cell.
fn clamp_point(term: &Term, point: Point) -> Point {
    Point::new(
        point
            .line
            .clamp(-(history_rows(term) as i32), screen_rows(term) as i32 - 1),
        point.column.min(screen_columns(term) - 1),
    )
}

/// Zed points count lines from the top of the active screen; scrollback is negative.
fn screen_point(term: &Term, point: Point) -> GhosttyPoint {
    let point = clamp_point(term, point);
    GhosttyPoint::Screen(PointCoordinate {
        x: point.column as u16,
        y: (point.line + history_rows(term) as i32) as u32,
    })
}

fn zed_point(term: &Term, coordinate: PointCoordinate) -> Point {
    Point::new(
        coordinate.y as i32 - history_rows(term) as i32,
        usize::from(coordinate.x),
    )
}

/// `None` when the cell is not on the active screen.
fn grid_ref_point(term: &Term, grid_ref: GridRef<'_>) -> Option<Point> {
    term.terminal
        .point_from_grid_ref(grid_ref, PointSpace::Screen)
        .expect("resolve grid point")
        .map(|coordinate| zed_point(term, coordinate))
}

fn grid_ref_at(term: &Term, point: Point) -> GridRef<'_> {
    term.terminal
        .grid_ref(screen_point(term, point))
        .expect("resolve grid point")
}

fn anchor_cell(term: &Term, point: Point) -> CellAnchor {
    CellAnchor {
        cell: term
            .terminal
            .track_grid_ref(screen_point(term, point))
            .expect("track cell"),
        screen: term.terminal.active_screen().expect("read active screen"),
    }
}

pub(super) fn display_offset(term: &Term) -> usize {
    viewport_offset(&term.terminal)
}

/// Rows between the bottom of the viewport and the bottom of the screen.
fn viewport_offset(terminal: &GhosttyTerminal<'_>) -> usize {
    let scrollbar = terminal.scrollbar().expect("read scrollbar");
    (scrollbar.total - scrollbar.offset - scrollbar.len) as usize
}

pub(super) fn history_size(term: &Term) -> usize {
    history_rows(term)
}

pub(super) fn cursor_line(term: &Term) -> i32 {
    i32::from(term.terminal.cursor_y().expect("read cursor row"))
}

pub(super) fn cursor_blinking(term: &Term) -> bool {
    term.cursor_blinking.get()
}

/// libghostty answers color queries itself, so Zed's fallback is never needed.
pub(super) fn palette_color(_term: &Term, _index: usize) -> Option<Rgb> {
    None
}

pub(super) fn total_lines(term: &Term) -> usize {
    term.terminal.total_rows().expect("read total rows")
}

pub(super) fn screen_lines(term: &Term) -> usize {
    screen_rows(term)
}

pub(super) fn used_lines(term: &Term) -> usize {
    if is_alt_screen(term) {
        return total_lines(term);
    }
    let cursor_line = cursor_line(term).max(0) as usize;
    let last_occupied_line = (cursor_line + 1..screen_rows(term))
        .rev()
        .find(|&line| row_is_used(term, line as u32))
        .unwrap_or(cursor_line);
    history_rows(term) + last_occupied_line + 1
}

/// Whether a row of the active screen shows anything: text, a style or a background color.
fn row_is_used(term: &Term, y: u32) -> bool {
    (0..screen_columns(term) as u16).any(|x| {
        let cell = term
            .terminal
            .grid_ref(GhosttyPoint::Active(PointCoordinate { x, y }))
            .and_then(|grid_ref| grid_ref.cell())
            .expect("read cell");
        let cell = CELL_LAYOUT.decode(packed_cell(cell));
        cell.codepoint != 0
            || cell.style_id != 0
            || matches!(
                cell.content,
                CellContentTag::BgColorPalette | CellContentTag::BgColorRgb
            )
    })
}

fn is_alt_screen(term: &Term) -> bool {
    term.terminal.active_screen().expect("read active screen") == Screen::Alternate
}

pub(super) fn scroll_display(term: &mut Term, scroll: Scroll) {
    let rows = screen_rows(term) as isize;
    // Zed's deltas count lines scrolled back into history; libghostty's count towards the bottom.
    let scroll = match scroll {
        Scroll::Delta(delta) => ScrollViewport::Delta(-(delta as isize)),
        Scroll::PageUp => ScrollViewport::Delta(-rows),
        Scroll::PageDown => ScrollViewport::Delta(rows),
        Scroll::Top => ScrollViewport::Top,
        Scroll::Bottom => ScrollViewport::Bottom,
    };
    term.terminal
        .scroll_viewport(scroll)
        .expect("scroll viewport");
}

pub(super) fn scroll_to_point(term: &mut Term, point: Point) {
    let GhosttyPoint::Screen(coordinate) = screen_point(term, point) else {
        unreachable!()
    };
    let top = display_top_row(term);
    let rows = screen_rows(term);
    let y = coordinate.y as usize;
    if y < top || y >= top + rows {
        let row = y.saturating_sub(rows / 2);
        term.terminal
            .scroll_viewport(ScrollViewport::Row(row))
            .expect("scroll viewport");
    }
}

fn display_top_row(term: &Term) -> usize {
    let scrollbar = term.terminal.scrollbar().expect("read scrollbar");
    scrollbar.offset as usize
}

/// Scrolls by `count` of the shell's prompts, back into history when negative.
pub(super) fn scroll_to_prompt(term: &mut Term, count: isize) {
    term.terminal
        .scroll_viewport(ScrollViewport::DeltaPrompt(count))
        .expect("scroll viewport");
}

// --- Command output ---

/// The output of the command at `point`, as the shell's prompt marks bound it.
fn command_output_at(term: &Term, point: Point) -> Option<Range> {
    let grid_ref = term
        .terminal
        .grid_ref(screen_point(term, point))
        .expect("resolve command output point");
    command_output_of(term, grid_ref)
}

fn command_output_of(term: &Term, grid_ref: GridRef<'_>) -> Option<Range> {
    let output = term
        .terminal
        .select_output(grid_ref)
        .expect("select command output")?;
    let start = grid_ref_point(term, output.start())?;
    // With no prompt above the cell, libghostty selects from the oldest row:
    // a login banner, or output whose prompt has left the scrollback.
    if start == Point::new(-(history_rows(term) as i32), 0) {
        return None;
    }
    Some(Range::new(start, grid_ref_point(term, output.end())?))
}

/// Remembers the command output at `point`, for selecting it after more output
/// has scrolled it. Returns whether there is any.
pub(super) fn anchor_command_output(term: &mut Term, point: Point) -> bool {
    term.command_output_anchor = None;
    if command_output_at(term, point).is_none() {
        return false;
    }
    term.command_output_anchor = Some(anchor_cell(term, point));
    true
}

/// The command output `anchor_command_output` remembered, where it is now.
pub(super) fn anchored_command_output(term: &mut Term) -> Option<Range> {
    let anchor = term.command_output_anchor.take()?;
    if anchor.screen != term.terminal.active_screen().expect("read active screen") {
        return None;
    }
    // `None` once the cell's row has left the scrollback.
    let grid_ref = anchor
        .cell
        .snapshot(&term.terminal)
        .expect("resolve command output anchor")?;
    command_output_of(term, grid_ref)
}

/// The output of the newest command above the cursor's prompt that printed any,
/// so prompts left by an empty command line or Ctrl-C are passed over.
pub(super) fn last_command_output(term: &Term) -> Option<Range> {
    let first_line = -(history_rows(term) as i32);
    let last_column = screen_columns(term).saturating_sub(1);
    // The first row of the prompt below the one being looked at; a command's
    // output ends on the row above it. Text above the oldest prompt, such as a
    // login banner, belongs to no command.
    let mut next_prompt_line = None;
    for line in (first_line..=cursor_line(term)).rev() {
        let mark = term
            .terminal
            .grid_ref(screen_point(term, Point::new(line, 0)))
            .and_then(|grid_ref| grid_ref.row()?.semantic_prompt())
            .expect("read row prompt mark");
        if mark != RowSemanticPrompt::Prompt {
            continue;
        }
        if let Some(next_prompt_line) = next_prompt_line
            && let Some(output) =
                command_output_at(term, Point::new(next_prompt_line - 1, last_column))
        {
            return Some(output);
        }
        next_prompt_line = Some(line);
    }
    None
}

// --- Selection ---

pub(super) fn set_selection(term: &mut Term, selection: Option<&Selection>) {
    term.selection = selection.map(|selection| TermSelection {
        start: term
            .terminal
            .track_grid_ref(screen_point(term, selection.start.point))
            .expect("track selection start"),
        selection: selection.clone(),
        screen: term.terminal.active_screen().expect("read active screen"),
    });
    install_selection(term);
}

pub(super) fn update_selection(term: &mut Term, point: Point, side: SelectionSide) -> bool {
    let Some(tracked) = term.selection.as_mut() else {
        return false;
    };
    tracked.selection.update(point, side);
    install_selection(term);
    true
}

fn install_selection(term: &mut Term) {
    let history = history_rows(term) as i32;
    let screen = term.terminal.active_screen().expect("read active screen");
    if term
        .selection
        .as_ref()
        .is_some_and(|tracked| tracked.screen != screen)
    {
        term.selection = None;
    }
    if let Some(tracked) = &mut term.selection {
        match tracked
            .start
            .point(PointSpace::Screen)
            .expect("resolve selection start")
        {
            Some(start) => {
                tracked.selection.start.point =
                    Point::new(start.y as i32 - history, usize::from(start.x))
            }
            // The start's row left the scrollback.
            None => term.selection = None,
        }
    }
    let selection = term
        .selection
        .as_ref()
        .and_then(|tracked| ghostty_selection(term, &tracked.selection));
    term.terminal
        .set_selection(selection)
        .expect("set selection");
}

/// The cells a selection covers, by alacritty's rules.
fn ghostty_selection<'t>(term: &'t Term, selection: &Selection) -> Option<GhosttySelection<'t>> {
    let clamp = |anchor: SelectionAnchor| SelectionAnchor {
        point: clamp_point(term, anchor.point),
        side: anchor.side,
    };
    let (mut start, mut end) = (clamp(selection.start), clamp(selection.end));
    if start.point > end.point {
        std::mem::swap(&mut start, &mut end);
    }
    let (first, last) = match selection.ty {
        SelectionType::Simple => simple_range(screen_columns(term), start, end)?,
        SelectionType::Semantic => {
            if start.point == end.point
                && let Some(bracket) = matching_bracket(term, start.point)
            {
                (start.point.min(bracket), start.point.max(bracket))
            } else {
                (word_start(term, start.point), word_end(term, end.point))
            }
        }
        SelectionType::Lines => (line_start(term, start.point), line_end(term, end.point)),
    };
    Some(GhosttySelection::new(
        &term.terminal,
        grid_ref_at(term, first),
        grid_ref_at(term, last),
        false,
    ))
}

/// Whether no cell's middle lies between a simple selection's ends.
fn is_empty_range(start: SelectionAnchor, end: SelectionAnchor) -> bool {
    (start.point == end.point && start.side == end.side)
        || (start.side == SelectionSide::Right
            && end.side == SelectionSide::Left
            && start.point.line == end.point.line
            && start.point.column + 1 == end.point.column)
}

/// A side says which half of a cell the pointer was on; a cell is selected
/// once the pointer crosses its middle.
fn simple_range(
    columns: usize,
    mut start: SelectionAnchor,
    mut end: SelectionAnchor,
) -> Option<(Point, Point)> {
    if is_empty_range(start, end) {
        return None;
    }
    if end.side == SelectionSide::Left && start.point != end.point {
        end.point = if end.point.column == 0 {
            Point::new(end.point.line - 1, columns - 1)
        } else {
            Point::new(end.point.line, end.point.column - 1)
        };
    }
    if start.side == SelectionSide::Right && start.point != end.point {
        start.point = if start.point.column + 1 == columns {
            Point::new(start.point.line + 1, 0)
        } else {
            Point::new(start.point.line, start.point.column + 1)
        };
    }
    (start.point <= end.point).then_some((start.point, end.point))
}

fn previous_point(term: &Term, point: Point) -> Option<Point> {
    if point.column > 0 {
        Some(Point::new(point.line, point.column - 1))
    } else {
        (point.line > -(history_rows(term) as i32))
            .then(|| Point::new(point.line - 1, screen_columns(term) - 1))
    }
}

fn next_point(term: &Term, point: Point) -> Option<Point> {
    if point.column + 1 < screen_columns(term) {
        Some(Point::new(point.line, point.column + 1))
    } else {
        (point.line + 1 < screen_rows(term) as i32).then(|| Point::new(point.line + 1, 0))
    }
}

fn step(term: &Term, point: Point, forward: bool) -> Option<Point> {
    if forward {
        next_point(term, point)
    } else {
        previous_point(term, point)
    }
}

/// Whether the line continues on the next one.
fn line_wraps(term: &Term, line: i32) -> bool {
    row_is_wrapped(term, (line + history_rows(term) as i32) as u32)
}

/// The character in a cell, or `None` for the spacer half of a wide character.
fn cell_char(term: &Term, point: Point) -> Option<char> {
    let cell = term
        .terminal
        .grid_ref(screen_point(term, point))
        .and_then(|grid_ref| grid_ref.cell())
        .expect("read cell");
    if matches!(
        cell.wide().expect("read cell width"),
        CellWide::SpacerTail | CellWide::SpacerHead
    ) {
        return None;
    }
    let character = cell.codepoint().expect("read cell codepoint");
    Some(if character == '\0' { ' ' } else { character })
}

/// The bracket that closes or opens the one at `point`.
fn matching_bracket(term: &Term, point: Point) -> Option<Point> {
    let bracket = cell_char(term, point)?;
    let (partner, forward) = BRACKET_PAIRS.iter().find_map(|&(open, close)| {
        if bracket == open {
            Some((close, true))
        } else if bracket == close {
            Some((open, false))
        } else {
            None
        }
    })?;
    let mut depth = 0;
    let mut current = point;
    while let Some(next) = step(term, current, forward)
        && (next.line - point.line).abs() <= MAX_BRACKET_SEARCH_LINES
    {
        current = next;
        let character = cell_char(term, current);
        if character == Some(bracket) {
            depth += 1;
        } else if character == Some(partner) {
            if depth == 0 {
                return Some(current);
            }
            depth -= 1;
        }
    }
    None
}

fn is_word_boundary(term: &Term, point: Point) -> bool {
    cell_char(term, point).is_some_and(|c| WORD_BOUNDARY_CHARS.contains(&c))
}

/// The first cell of the word around `point`, searching across wrapped lines.
fn word_start(term: &Term, point: Point) -> Point {
    let last_column = screen_columns(term) - 1;
    let mut current = point;
    while let Some(previous) = previous_point(term, current) {
        if previous.column == last_column && !line_wraps(term, previous.line) {
            break;
        }
        current = previous;
        if is_word_boundary(term, previous) {
            let mut after = next_point(term, previous);
            while let Some(point) = after
                && cell_char(term, point).is_none()
            {
                after = next_point(term, point);
            }
            return after.unwrap_or(previous);
        }
    }
    current
}

/// The last cell of the word around `point`, searching across wrapped lines.
fn word_end(term: &Term, point: Point) -> Point {
    let last_column = screen_columns(term) - 1;
    if point.column == last_column && !line_wraps(term, point.line) {
        return point;
    }
    let mut current = point;
    while let Some(next) = next_point(term, current) {
        current = next;
        if is_word_boundary(term, next) {
            return previous_point(term, next).unwrap_or(next);
        }
        if next.column == last_column && !line_wraps(term, next.line) {
            break;
        }
    }
    current
}

fn line_start(term: &Term, mut point: Point) -> Point {
    let top = -(history_rows(term) as i32);
    while point.line > top && line_wraps(term, point.line - 1) {
        point.line -= 1;
    }
    Point::new(point.line, 0)
}

fn line_end(term: &Term, mut point: Point) -> Point {
    while point.line + 1 < screen_rows(term) as i32 && line_wraps(term, point.line) {
        point.line += 1;
    }
    Point::new(point.line, screen_columns(term) - 1)
}

pub(super) fn selection_text(term: &Term) -> Option<String> {
    let selection = term.terminal.selection().expect("read selection")?;
    let mut text = format_text(term, selection, true);
    // Whole lines include their line break, as in alacritty.
    if term
        .selection
        .as_ref()
        .is_some_and(|tracked| tracked.selection.ty == SelectionType::Lines)
    {
        text.push('\n');
    }
    Some(text)
}

fn selection_range(term: &Term) -> Option<SelectionRange> {
    let selection = term.terminal.selection().expect("read selection")?;
    let (start, end) = (
        grid_ref_point(term, selection.start())?,
        grid_ref_point(term, selection.end())?,
    );
    Some(SelectionRange {
        start: start.min(end),
        end: start.max(end),
        is_block: selection.rectangle(),
    })
}

// --- Keyboard ---

/// Encodes a key press for the program: the legacy way, or with the kitty
/// keyboard protocol once the program enables it. Returns `None` when the key
/// only types its text, which arrives through text input instead.
///
/// Only key presses are reported, even when the program asks for releases.
pub(super) fn encode_key(
    term: &TermLock,
    keystroke: &Keystroke,
    mode: Modes,
    option_as_meta: bool,
) -> Option<Cow<'static, str>> {
    let mut term = term.lock();
    let flags = term
        .terminal
        .kitty_keyboard_flags()
        .expect("read kitty keyboard flags");
    if flags.is_empty() {
        return to_esc_str(keystroke, mode, option_as_meta);
    }

    let modifiers = keystroke.modifiers;
    let mut mods = KeyMods::empty();
    mods.set(KeyMods::SHIFT, modifiers.shift);
    mods.set(KeyMods::ALT, modifiers.alt);
    mods.set(KeyMods::CTRL, modifiers.control);
    mods.set(KeyMods::SUPER, modifiers.platform);
    // macOS reports tab and enter as text too; the encoder wants printable text only.
    let text = keystroke
        .key_char
        .as_deref()
        .filter(|text| !text.chars().any(char::is_control));
    let base_key = if keystroke.key == "space" {
        Some(' ')
    } else {
        single_char(&keystroke.key)
    };
    let binding_modifier = modifiers.control || modifiers.alt || modifiers.platform;
    if text.is_none() && !binding_modifier && base_key.is_some() {
        // A printable key without text is part of a dead key or compose sequence.
        return None;
    }
    let unshifted = text
        .and_then(single_char)
        .and_then(|typed| unshifted_char(typed, modifiers.shift))
        .or(base_key);
    let mut consumed = KeyMods::empty();
    if text.is_some() {
        consumed.set(KeyMods::SHIFT, modifiers.shift);
        // macOS types characters with Option unless it is used as Meta.
        consumed.set(
            KeyMods::ALT,
            cfg!(target_os = "macos") && modifiers.alt && !option_as_meta,
        );
    }
    let term = &mut *term;
    term.key_event
        .set_action(KeyAction::Press)
        .set_key(physical_key(&keystroke.key))
        .set_mods(mods)
        .set_consumed_mods(consumed)
        .set_utf8(text)
        .set_unshifted_codepoint(unshifted.unwrap_or('\0'));
    term.key_encoder
        .set_options_from_terminal(&term.terminal)
        .set_macos_option_as_alt(if option_as_meta {
            OptionAsAlt::True
        } else {
            OptionAsAlt::False
        });
    let mut encoded = Vec::new();
    term.key_encoder
        .encode_to_vec(&term.key_event, &mut encoded)
        .expect("encode key");
    if encoded.is_empty() {
        // Keys libghostty can't identify, such as some keypad keys.
        return to_esc_str(keystroke, mode, option_as_meta);
    }
    let types_text = text.is_some_and(|text| text.as_bytes() == encoded)
        && !(modifiers.control || modifiers.platform)
        && (!modifiers.alt || consumed.contains(KeyMods::ALT));
    if types_text {
        return None;
    }
    Some(Cow::Owned(
        String::from_utf8(encoded).expect("key encodings are UTF-8"),
    ))
}

/// The character the key types without shift or caps lock, when the typed
/// character tells. GPUI names the US key at the pressed position, so on
/// other layouts the typed character is the only source of the layout's own.
fn unshifted_char(typed: char, shift: bool) -> Option<char> {
    let lower = single_char(&typed.to_lowercase().to_string());
    match lower {
        Some(lower) if lower != typed => Some(lower),
        // Shift without a case change: the key's name is the best guess, though
        // GPUI names some shifted symbols, such as "!", by the symbol.
        _ if shift => None,
        _ => Some(typed),
    }
}

fn single_char(text: &str) -> Option<char> {
    let mut chars = text.chars();
    chars.next().filter(|_| chars.next().is_none())
}

/// The US-layout key for a GPUI key name. Keys without one are identified by
/// their character alone.
fn physical_key(key: &str) -> Key {
    // Letters, digits and function keys are numbered consecutively.
    let offset = |first: Key, offset: u32| {
        Key::try_from(first as i32 + offset as i32).expect("key numbering is consecutive")
    };
    match key {
        "space" => Key::Space,
        "enter" => Key::Enter,
        "tab" => Key::Tab,
        "backspace" => Key::Backspace,
        "escape" => Key::Escape,
        "insert" => Key::Insert,
        "delete" => Key::Delete,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" => Key::PageUp,
        "pagedown" => Key::PageDown,
        "up" => Key::ArrowUp,
        "down" => Key::ArrowDown,
        "left" => Key::ArrowLeft,
        "right" => Key::ArrowRight,
        "`" => Key::Backquote,
        "\\" => Key::Backslash,
        "[" => Key::BracketLeft,
        "]" => Key::BracketRight,
        "," => Key::Comma,
        "=" => Key::Equal,
        "-" => Key::Minus,
        "." => Key::Period,
        "'" => Key::Quote,
        ";" => Key::Semicolon,
        "/" => Key::Slash,
        _ => match single_char(key) {
            Some(letter @ 'a'..='z') => offset(Key::A, letter as u32 - 'a' as u32),
            Some(digit @ '0'..='9') => offset(Key::Digit0, digit as u32 - '0' as u32),
            _ => match key.strip_prefix('f').map(str::parse::<u32>) {
                Some(Ok(number @ 1..=24)) => offset(Key::F1, number - 1),
                _ => Key::Unidentified,
            },
        },
    }
}

// --- Vi mode ---

/// Vi mode's cursor, kept within view. `None` while vi mode is off.
fn vi_cursor(term: &Term) -> Option<Point> {
    let mut point = vi_cursor_cell(term)?;
    let first_visible = -(display_offset(term) as i32);
    let last_visible = first_visible + screen_rows(term) as i32 - 1;
    point.line = point.line.clamp(first_visible, last_visible);
    Some(point)
}

/// The cell vi mode's cursor was put on, wherever output has moved it.
fn vi_cursor_cell(term: &Term) -> Option<Point> {
    let anchor = term.vi_cursor.as_ref()?;
    let cell = (anchor.screen == term.terminal.active_screen().expect("read active screen"))
        .then(|| anchor.cell.point(PointSpace::Screen))
        .and_then(|point| point.expect("resolve vi cursor"));
    Some(match cell {
        Some(coordinate) => zed_point(term, coordinate),
        // The cell left the scrollback, or the program switched screens.
        None => Point::new(-(display_offset(term) as i32), 0),
    })
}

pub(super) fn toggle_vi_mode(term: &mut Term) {
    term.vi_cursor = if term.vi_cursor.is_some() {
        None
    } else {
        let display_offset = display_offset(term) as i32;
        let cursor = Point::new(
            cursor_line(term),
            usize::from(term.terminal.cursor_x().expect("read cursor column")),
        );
        let is_visible = cursor.line + display_offset < screen_rows(term) as i32;
        Some(anchor_cell(
            term,
            if is_visible {
                cursor
            } else {
                Point::new(-display_offset, 0)
            },
        ))
    };
    term.events.send(TerminalBackendEvent::CursorBlinkingChange);
}

pub(super) fn vi_motion(term: &mut Term, motion: ViMotion) {
    let Some(point) = vi_cursor(term) else {
        return;
    };
    let point = vi_motion_target(term, point, motion);
    scroll_into_view(term, point);
    move_vi_cursor(term, point);
}

pub(super) fn vi_goto_point(term: &mut Term, point: Point) {
    scroll_to_point(term, point);
    if term.vi_cursor.is_some() {
        move_vi_cursor(term, point);
    }
}

/// Moves the cursor and the end of the selection, if there is one.
fn move_vi_cursor(term: &mut Term, point: Point) {
    term.vi_cursor = Some(anchor_cell(term, point));
    // Brings the selection's start up to date with scrolled output.
    install_selection(term);
    let Some(tracked) = &mut term.selection else {
        return;
    };
    let selection = &mut tracked.selection;
    let (start, end) = if selection.start.point <= selection.end.point {
        (selection.start, selection.end)
    } else {
        (selection.end, selection.start)
    };
    if selection.ty == SelectionType::Simple && is_empty_range(start, end) {
        return;
    }
    extend_selection(term, point);
}

/// Moves the selection's end, keeping both its first cell and `point` selected.
fn extend_selection(term: &mut Term, point: Point) -> bool {
    let Some(tracked) = &mut term.selection else {
        return false;
    };
    let selection = &mut tracked.selection;
    let (start_side, end_side) = if selection.start.point > point {
        (SelectionSide::Right, SelectionSide::Left)
    } else {
        (SelectionSide::Left, SelectionSide::Right)
    };
    selection.start.side = start_side;
    selection.update(point, end_side);
    install_selection(term);
    true
}

pub(super) fn update_vi_cursor_for_scroll(term: &mut Term, scroll: Scroll) {
    let Some(point) = vi_cursor_cell(term) else {
        return;
    };
    let rows = screen_rows(term) as i32;
    let first_line = -(history_rows(term) as i32);
    let last_line = rows - 1;
    let scrolled = |lines: i32| {
        let line = (point.line - lines).clamp(first_line, last_line);
        Point::new(line, first_occupied_column(term, line).unwrap_or(0))
    };
    let point = match scroll {
        Scroll::Delta(delta) => scrolled(delta),
        Scroll::PageUp => scrolled(rows),
        Scroll::PageDown => scrolled(-rows),
        Scroll::Top => Point::new(first_line, 0),
        Scroll::Bottom => Point::new(last_line, 0),
    };
    term.vi_cursor = Some(anchor_cell(term, point));
}

pub(super) fn update_selection_to_vi_cursor(term: &mut Term) -> Option<Point> {
    let point = vi_cursor(term)?;
    // Brings the selection's start up to date with scrolled output.
    install_selection(term);
    extend_selection(term, point).then_some(point)
}

/// Scrolls just far enough to show `point`.
fn scroll_into_view(term: &mut Term, point: Point) {
    let first_visible = -(display_offset(term) as i32);
    let last_visible = first_visible + screen_rows(term) as i32 - 1;
    if point.line < first_visible {
        scroll_display(term, Scroll::Delta(first_visible - point.line));
    } else if point.line > last_visible {
        scroll_display(term, Scroll::Delta(last_visible - point.line));
    }
}

/// Where a motion leads, by alacritty's rules.
fn vi_motion_target(term: &Term, point: Point, motion: ViMotion) -> Point {
    let rows = screen_rows(term) as i32;
    let first_line = -(history_rows(term) as i32);
    let last_line = rows - 1;
    let first_visible = -(display_offset(term) as i32);
    let last_column = screen_columns(term) - 1;
    let start_of = |line| Point::new(line, first_occupied_column(term, line).unwrap_or(0));
    match motion {
        ViMotion::Up => Point::new((point.line - 1).max(first_line), point.column),
        ViMotion::Down => Point::new((point.line + 1).min(last_line), point.column),
        ViMotion::Left => {
            let point = wide_edge(term, point, false);
            if point.column > 0 {
                Point::new(point.line, point.column - 1)
            } else if point.line > first_line && line_wraps(term, point.line - 1) {
                Point::new(point.line - 1, last_column)
            } else {
                point
            }
        }
        ViMotion::Right => {
            let point = wide_edge(term, point, true);
            if point.column < last_column {
                Point::new(point.line, point.column + 1)
            } else if point.line < last_line && line_wraps(term, point.line) {
                Point::new(point.line + 1, 0)
            } else {
                point
            }
        }
        ViMotion::First => {
            let point = wide_edge(term, point, false);
            if point.column > 0 {
                Point::new(point.line, 0)
            } else {
                line_start(term, point)
            }
        }
        ViMotion::Last => {
            let point = wide_edge(term, point, true);
            let occupied = last_occupied_column(term, point.line).unwrap_or(0);
            if point.column < occupied {
                Point::new(point.line, occupied)
            } else if point.column == last_column && line_wraps(term, point.line) {
                let line = line_end(term, point).line;
                Point::new(
                    line,
                    last_occupied_column(term, line).unwrap_or(last_column),
                )
            } else {
                Point::new(point.line, last_column)
            }
        }
        ViMotion::FirstOccupied => first_occupied(term, wide_edge(term, point, false)),
        ViMotion::High => start_of(first_visible),
        ViMotion::Middle => start_of((first_visible + rows / 2 - 1).max(first_line)),
        ViMotion::Low => start_of(first_visible + rows - 1),
        ViMotion::WordLeft => word_edge(term, point, false),
        ViMotion::WordRight => next_word(term, point),
        ViMotion::WordRightEnd => word_edge(term, point, true),
        ViMotion::Bracket => matching_bracket(term, point).unwrap_or(point),
        ViMotion::ParagraphUp => Point::new(
            (first_line..point.line)
                .rev()
                .skip_while(|&line| first_occupied_column(term, line).is_none())
                .find(|&line| first_occupied_column(term, line).is_none())
                .unwrap_or(first_line),
            0,
        ),
        ViMotion::ParagraphDown => Point::new(
            (point.line..last_line)
                .skip_while(|&line| first_occupied_column(term, line).is_none())
                .find(|&line| first_occupied_column(term, line).is_none())
                .unwrap_or(last_line),
            0,
        ),
    }
}

fn cell_width(term: &Term, point: Point) -> CellWide {
    grid_ref_at(term, point)
        .cell()
        .and_then(|cell| cell.wide())
        .expect("read cell width")
}

/// The first or last cell of the character at `point`. The spacer that ends a
/// row when a wide character doesn't fit counts as part of that character.
fn wide_edge(term: &Term, point: Point, forward: bool) -> Point {
    match (cell_width(term, point), forward) {
        (CellWide::Wide, true) => Point::new(point.line, point.column + 1),
        (CellWide::SpacerHead, true) => match next_point(term, point) {
            Some(wide) => Point::new(wide.line, wide.column + 1),
            None => point,
        },
        (CellWide::Wide | CellWide::SpacerTail, false) => {
            let wide = if cell_width(term, point) == CellWide::SpacerTail {
                Point::new(point.line, point.column - 1)
            } else {
                point
            };
            previous_point(term, wide)
                .filter(|&previous| cell_width(term, previous) == CellWide::SpacerHead)
                .unwrap_or(wide)
        }
        _ => point,
    }
}

fn is_blank(term: &Term, point: Point) -> bool {
    cell_char(term, point) == Some(' ')
}

fn first_occupied_column(term: &Term, line: i32) -> Option<usize> {
    (0..screen_columns(term)).find(|&column| !is_blank(term, Point::new(line, column)))
}

fn last_occupied_column(term: &Term, line: i32) -> Option<usize> {
    (0..screen_columns(term)).rfind(|&column| !is_blank(term, Point::new(line, column)))
}

/// The row's first character, or when already there, the first of the whole
/// wrapped line.
fn first_occupied(term: &Term, point: Point) -> Point {
    let last_column = screen_columns(term) - 1;
    let in_row = first_occupied_column(term, point.line);
    if in_row != Some(point.column) && (in_row.is_some() || point.column != last_column) {
        return Point::new(point.line, in_row.unwrap_or(last_column));
    }
    let first_line = line_start(term, point).line;
    let last_line = line_end(term, point).line;
    (first_line..=last_line)
        .find_map(|line| Some(Point::new(line, first_occupied_column(term, line)?)))
        .unwrap_or(Point::new(last_line, last_column))
}

/// The start of the word before `point`, or going forward, the end of the one
/// after it. Only blanks separate words.
fn word_edge(term: &Term, point: Point, forward: bool) -> Point {
    let mut point = wide_edge(term, point, forward);
    for skip_blanks in [true, false] {
        while let Some(next) = step(term, point, forward)
            && is_blank(term, next) == skip_blanks
        {
            point = next;
        }
    }
    point
}

fn next_word(term: &Term, point: Point) -> Point {
    let mut point = wide_edge(term, point, true);
    for skip_blanks in [false, true] {
        while is_blank(term, point) == skip_blanks
            && let Some(next) = next_point(term, point)
        {
            point = next;
        }
    }
    point
}

// --- Content ---

fn modes(term: &Term) -> Modes {
    let mode = |mode| term.terminal.mode(mode).expect("read mode");
    let mut modes = Modes::empty();
    for (ghostty_mode, zed_mode) in [
        (Mode::DECCKM, Modes::APP_CURSOR),
        (Mode::KEYPAD_KEYS, Modes::APP_KEYPAD),
        (Mode::CURSOR_VISIBLE, Modes::SHOW_CURSOR),
        (Mode::WRAPAROUND, Modes::LINE_WRAP),
        (Mode::ORIGIN, Modes::ORIGIN),
        (Mode::INSERT, Modes::INSERT),
        (Mode::LINEFEED, Modes::LINE_FEED_NEW_LINE),
        (Mode::FOCUS_EVENT, Modes::FOCUS_IN_OUT),
        (Mode::ALT_SCROLL, Modes::ALTERNATE_SCROLL),
        (Mode::BRACKETED_PASTE, Modes::BRACKETED_PASTE),
        (Mode::SGR_MOUSE, Modes::SGR_MOUSE),
        (Mode::UTF8_MOUSE, Modes::UTF8_MOUSE),
        (Mode::NORMAL_MOUSE, Modes::MOUSE_REPORT_CLICK),
        (Mode::BUTTON_MOUSE, Modes::MOUSE_DRAG),
        (Mode::ANY_MOUSE, Modes::MOUSE_MOTION),
    ] {
        if mode(ghostty_mode) {
            modes.insert(zed_mode);
        }
    }
    if is_alt_screen(term) {
        modes.insert(Modes::ALT_SCREEN);
    }
    if term.vi_cursor.is_some() {
        modes.insert(Modes::VI);
    }
    modes
}

fn zed_color(color: StyleColor, default: NamedColor) -> Color {
    match color {
        StyleColor::None => Color::Named(default),
        StyleColor::Palette(index) => indexed_color(index.0),
        StyleColor::Rgb(rgb) => Color::Spec(Rgb {
            r: rgb.r,
            g: rgb.g,
            b: rgb.b,
        }),
    }
}

/// The first 16 palette entries are the theme's named ANSI colors.
fn indexed_color(index: u8) -> Color {
    const NAMED: [NamedColor; 16] = [
        NamedColor::Black,
        NamedColor::Red,
        NamedColor::Green,
        NamedColor::Yellow,
        NamedColor::Blue,
        NamedColor::Magenta,
        NamedColor::Cyan,
        NamedColor::White,
        NamedColor::BrightBlack,
        NamedColor::BrightRed,
        NamedColor::BrightGreen,
        NamedColor::BrightYellow,
        NamedColor::BrightBlue,
        NamedColor::BrightMagenta,
        NamedColor::BrightCyan,
        NamedColor::BrightWhite,
    ];
    match NAMED.get(usize::from(index)) {
        Some(named) => Color::Named(*named),
        None => Color::Indexed(index),
    }
}

/// Ends a render hold the program kept past the timeout. Returns whether it did.
fn expire_render_hold(term: &mut Term) -> bool {
    let mut renderer = term.renderer.borrow_mut();
    if renderer.held_since.is_none() || renderer.hold_time_left().is_some() {
        return false;
    }
    renderer.held_since = None;
    drop(renderer);
    // Lets the program's next hold start a new one.
    term.terminal
        .set_mode(Mode::SYNC_OUTPUT, false)
        .expect("end synchronized output");
    true
}

impl Renderer {
    fn new() -> Self {
        // A layout that can't be read fails here rather than inside a callback.
        LazyLock::force(&CELL_LAYOUT);
        Self {
            state: RenderState::new().expect("create render state"),
            rows: RowIterator::new().expect("create row iterator"),
            cells: CellIterator::new().expect("create cell iterator"),
            row_cells: Vec::new(),
            display_offset: 0,
            cursor: Cursor {
                shape: CursorShape::Block,
                point: Point::new(0, 0),
            },
            cursor_style: CursorShape::Block,
            cursor_blinking: false,
            held_since: None,
            holds_allowed: false,
            shown_since_refresh: true,
            images: ImageIterator::new().expect("create image iterator"),
            placements_generation: None,
            placements: Vec::new(),
            textures: HashMap::default(),
        }
    }

    /// The frame to show: the live screen, or during a render hold the last frame shown.
    fn display_frame(&mut self, terminal: &GhosttyTerminal<'_>) -> Frame {
        // An expired hold is ignored here and ended by `expire_render_hold`,
        // which also ends it in the terminal.
        if self.hold_time_left().is_none() {
            self.refresh(terminal);
        }
        self.shown_since_refresh = true;
        self.frame()
    }

    /// Time left before the current render hold is ignored; `None` without one or once it has expired.
    fn hold_time_left(&self) -> Option<Duration> {
        RENDER_HOLD_TIMEOUT.checked_sub(self.held_since?.elapsed())
    }

    /// Copies the visible screen's changed rows and the cursor out of the terminal.
    fn refresh(&mut self, terminal: &GhosttyTerminal<'_>) {
        self.shown_since_refresh = false;
        self.display_offset = viewport_offset(terminal);
        let Self {
            state,
            rows,
            cells,
            row_cells,
            ..
        } = self;
        let snapshot = state.update(terminal).expect("update render state");
        let all_dirty = snapshot.dirty().expect("read dirty state") == Dirty::Full;
        let cursor_state = snapshot.cursor().expect("read cursor");
        {
            let mut row_iteration = rows.update(&snapshot).expect("iterate rows");
            let mut viewport_row = 0;
            while let Some(row) = row_iteration.next() {
                let id = row.id().expect("read row id");
                let cached = !all_dirty
                    && !row.dirty().expect("read row dirty state")
                    && row_cells
                        .get(viewport_row)
                        .is_some_and(|(cached_id, _)| *cached_id == id);
                if !cached {
                    let row_data = (
                        id,
                        read_row(terminal, cells, &CELL_LAYOUT, row, viewport_row as u32),
                    );
                    match row_cells.get_mut(viewport_row) {
                        Some(slot) => *slot = row_data,
                        None => row_cells.push(row_data),
                    }
                }
                viewport_row += 1;
            }
            row_cells.truncate(viewport_row);
        }
        let placements_generation = snapshot
            .image_placements_generation()
            .expect("read image placements generation");
        if self.placements_generation != Some(placements_generation) {
            self.placements_generation = Some(placements_generation);
            self.placements =
                read_images(terminal, &snapshot, &mut self.images, &mut self.textures);
        }
        snapshot.clean().expect("mark render state clean");

        self.cursor_style = match cursor_state.visual_style {
            CursorStyle::Bar => CursorShape::Bar,
            CursorStyle::Underline => CursorShape::Underline,
            CursorStyle::BlockHollow => CursorShape::HollowBlock,
            _ => CursorShape::Block,
        };
        let shape = if cursor_state.visible {
            self.cursor_style
        } else {
            CursorShape::Hidden
        };
        let mut point = Point::new(
            i32::from(terminal.cursor_y().expect("read cursor row")),
            usize::from(terminal.cursor_x().expect("read cursor column")),
        );
        // A cursor on the right half of a wide character is drawn over all of it.
        if cursor_state
            .viewport
            .is_some_and(|viewport| viewport.at_wide_tail)
        {
            point.column -= 1;
        }
        self.cursor = Cursor { shape, point };
        self.cursor_blinking = cursor_state.blinking;
    }

    fn frame(&self) -> Frame {
        let display_offset = self.display_offset;
        let mut cells =
            Vec::with_capacity(self.row_cells.iter().map(|(_, cells)| cells.len()).sum());
        for (row, (_, row_cells)) in self.row_cells.iter().enumerate() {
            let line = row as i32 - display_offset as i32;
            cells.extend(
                row_cells
                    .iter()
                    .enumerate()
                    .map(|(column, cell)| IndexedCell {
                        point: Point::new(line, column),
                        cell: Cell { cell: cell.clone() },
                    }),
            );
        }
        let cursor_char = (self.cursor.point.line + display_offset as i32)
            .try_into()
            .ok()
            .and_then(|row: usize| self.row_cells.get(row))
            .and_then(|(_, row_cells)| row_cells.get(self.cursor.point.column))
            .map_or(' ', |cell| cell.character);
        Frame {
            cells,
            display_offset,
            cursor: self.cursor,
            cursor_style: self.cursor_style,
            cursor_char,
            cursor_blinking: self.cursor_blinking,
            images: self.placements.clone(),
        }
    }
}

/// Lists the images on screen, reusing the pixels of the ones already listed.
fn read_images(
    terminal: &GhosttyTerminal<'_>,
    snapshot: &Snapshot<'static, '_>,
    iterator: &mut ImageIterator<'static>,
    textures: &mut HashMap<(u32, u64), Arc<RenderImage>>,
) -> Vec<TerminalImage> {
    // Placements are measured in the pixels the terminal was given per cell.
    let cell_width = terminal.width_px().expect("read width") as f32
        / f32::from(terminal.cols().expect("read columns"));
    let cell_height = terminal.height_px().expect("read height") as f32
        / f32::from(terminal.rows().expect("read rows"));
    let graphics = terminal.kitty_graphics().expect("read kitty graphics");
    let mut shown = HashMap::default();
    let mut placements = Vec::new();
    let mut iteration = iterator.update(snapshot).expect("iterate images");
    while let Some(placement) = iteration.next() {
        // Later libghostty versions may add protocols.
        let Ok(ImageProtocol::Kitty) = placement.protocol() else {
            continue;
        };
        if placement.source_width().expect("read image source width") == 0
            || placement.source_height().expect("read image source height") == 0
        {
            continue;
        }
        let key = (
            placement.image_id().expect("read image id"),
            placement.image_generation().expect("read image generation"),
        );
        let texture = match shown.get(&key).or_else(|| textures.get(&key)) {
            Some(texture) => Arc::clone(texture),
            None => {
                // The pixels may still be on their way.
                let Some(texture) = graphics.image(key.0).and_then(|image| render_image(&image))
                else {
                    continue;
                };
                Arc::new(texture)
            }
        };
        shown.insert(key, Arc::clone(&texture));

        let read =
            |value: libghostty_vt::error::Result<u32>| value.expect("read image placement") as f32;
        let column = placement.viewport_col().expect("read image column") as f32;
        let row = placement.viewport_row().expect("read image row") as f32;
        let pixels = texture.size(0);
        placements.push((
            placement.z().expect("read image z-index"),
            TerminalImage {
                layer: match placement.layer().expect("read image layer") {
                    ImageLayer::BelowBackground => TerminalImageLayer::BelowBackground,
                    ImageLayer::BelowText => TerminalImageLayer::BelowText,
                    ImageLayer::AboveText => TerminalImageLayer::AboveText,
                },
                bounds: Bounds {
                    origin: point(
                        column + read(placement.cell_offset_x()) / cell_width,
                        row + read(placement.cell_offset_y()) / cell_height,
                    ),
                    size: size(
                        read(placement.pixel_width()) / cell_width,
                        read(placement.pixel_height()) / cell_height,
                    ),
                },
                source: Bounds {
                    origin: point(read(placement.source_x()), read(placement.source_y())),
                    size: size(
                        read(placement.source_width()),
                        read(placement.source_height()),
                    ),
                },
                image_size: size(pixels.width.0 as f32, pixels.height.0 as f32),
                image: texture,
            },
        ));
    }
    *textures = shown;
    placements.sort_by_key(|(z, image)| (image.layer, *z));
    placements.into_iter().map(|(_, image)| image).collect()
}

/// Converts an image's pixels to the BGRA that GPUI draws, or `None` while they are incomplete.
fn render_image(image: &KittyImage<'_>) -> Option<RenderImage> {
    let pixels = image.data().expect("read image pixels")?;
    let (width, height) = (
        image.width().expect("read image width"),
        image.height().expect("read image height"),
    );
    let mut bgra = Vec::with_capacity(width as usize * height as usize * 4);
    match image.format().expect("read image format") {
        KittyImageFormat::Rgba => {
            for pixel in pixels.chunks_exact(4) {
                bgra.extend_from_slice(&[pixel[2], pixel[1], pixel[0], pixel[3]]);
            }
        }
        KittyImageFormat::Rgb => {
            for pixel in pixels.chunks_exact(3) {
                bgra.extend_from_slice(&[pixel[2], pixel[1], pixel[0], u8::MAX]);
            }
        }
        KittyImageFormat::GrayAlpha => {
            for pixel in pixels.chunks_exact(2) {
                bgra.extend_from_slice(&[pixel[0], pixel[0], pixel[0], pixel[1]]);
            }
        }
        KittyImageFormat::Gray => {
            for &gray in pixels {
                bgra.extend_from_slice(&[gray, gray, gray, u8::MAX]);
            }
        }
        format => panic!("libghostty stores decoded pixels, not {format:?}"),
    }
    let buffer =
        image::RgbaImage::from_raw(width, height, bgra).expect("image pixels match the image size");
    Some(RenderImage::new(vec![image::Frame::new(buffer)]))
}

/// The parts of a libghostty style that Zed draws.
#[derive(Clone, Copy)]
struct CellStyle {
    fg: Color,
    bg: Color,
    flags: CellFlags,
}

impl CellStyle {
    fn new(style: Style) -> Self {
        let mut flags = CellFlags::default();
        flags.set(CellFlags::INVERSE, style.inverse);
        flags.set(CellFlags::DIM, style.faint);
        flags.set(CellFlags::UNDERLINE, style.underline != Underline::None);
        flags.set(CellFlags::UNDERCURL, style.underline == Underline::Curly);
        flags.set(CellFlags::STRIKEOUT, style.strikethrough);
        flags.set(CellFlags::BOLD, style.bold);
        flags.set(CellFlags::ITALIC, style.italic);
        Self {
            fg: zed_color(style.fg_color, NamedColor::Foreground),
            bg: zed_color(style.bg_color, NamedColor::Background),
            flags,
        }
    }
}

/// One field of a packed cell.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BitField {
    shift: u32,
    mask: u64,
}

impl BitField {
    fn from_manifest(field: &serde_json::Value, base: u64) -> Result<Self> {
        let lsb = field["lsb"].as_u64().context("field without lsb")?;
        let width = field["width"].as_u64().context("field without width")?;
        anyhow::ensure!(
            (1..64).contains(&width) && base + lsb + width <= 64,
            "field outside 64 bits: {field}"
        );
        Ok(Self {
            shift: (base + lsb) as u32,
            mask: (1 << width) - 1,
        })
    }

    fn read(self, packed: u64) -> u64 {
        (packed >> self.shift) & self.mask
    }
}

/// Where libghostty keeps each field of a packed cell, read from its type manifest.
///
/// Decoding the packed value directly replaces several FFI calls per cell.
/// Bit positions aren't part of libghostty's ABI, so they come from the
/// manifest of the linked build rather than being hardcoded.
struct CellLayout {
    content_tag: BitField,
    content_tags: [CellContentTag; 4],
    codepoint: BitField,
    palette_index: BitField,
    red: BitField,
    green: BitField,
    blue: BitField,
    style_id: BitField,
    wide: BitField,
    wides: [CellWide; 4],
    hyperlink: BitField,
}

/// Read once: the manifest is large and the same for every terminal.
static CELL_LAYOUT: LazyLock<CellLayout> =
    LazyLock::new(|| CellLayout::from_manifest().expect("read libghostty's cell layout"));

/// The fields of a packed cell that the cell itself holds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct DecodedCell {
    content: CellContentTag,
    codepoint: u32,
    wide: CellWide,
    /// Unique only within a page; 0 is the default style.
    style_id: u16,
    has_hyperlink: bool,
}

impl CellLayout {
    fn from_manifest() -> Result<Self> {
        // SAFETY: libghostty returns a NUL-terminated string that lives as long as the process.
        let json = unsafe { std::ffi::CStr::from_ptr(libghostty_vt::ffi::ghostty_type_json()) }
            .to_str()?;
        let manifest: serde_json::Value = serde_json::from_str(json)?;
        anyhow::ensure!(
            manifest["schema"] == 1,
            "unknown manifest schema {}",
            manifest["schema"]
        );
        let types = &manifest["types"];
        let cell = &types["GhosttyCell"];
        anyhow::ensure!(
            cell["kind"] == "packed" && cell["underlying"] == "u64",
            "cells are no longer packed into a u64"
        );
        let bits = &cell["bits"];
        let content = &bits["content"];
        let content_lsb = content["lsb"].as_u64().context("content without lsb")?;
        let arms = &content["arms"];
        let codepoint =
            BitField::from_manifest(&arms["CODEPOINT"]["bits"]["codepoint"], content_lsb)?;
        anyhow::ensure!(
            codepoint
                == BitField::from_manifest(
                    &arms["CODEPOINT_GRAPHEME"]["bits"]["codepoint"],
                    content_lsb
                )?,
            "grapheme cells keep their first codepoint elsewhere"
        );
        let rgb = &arms["BG_COLOR_RGB"]["bits"];

        let content_tag = BitField::from_manifest(&bits["content_tag"], 0)?;
        let content_tags = enum_table(
            &types["GhosttyCellContentTag"]["values"],
            content_tag,
            [
                ("CODEPOINT", CellContentTag::Codepoint),
                ("CODEPOINT_GRAPHEME", CellContentTag::CodepointGrapheme),
                ("BG_COLOR_PALETTE", CellContentTag::BgColorPalette),
                ("BG_COLOR_RGB", CellContentTag::BgColorRgb),
            ],
        )?;
        let wide = BitField::from_manifest(&bits["wide"], 0)?;
        let wides = enum_table(
            &types["GhosttyCellWide"]["values"],
            wide,
            [
                ("NARROW", CellWide::Narrow),
                ("WIDE", CellWide::Wide),
                ("SPACER_TAIL", CellWide::SpacerTail),
                ("SPACER_HEAD", CellWide::SpacerHead),
            ],
        )?;
        let style_id = BitField::from_manifest(&bits["style_id"], 0)?;
        anyhow::ensure!(
            style_id.mask <= u16::MAX as u64,
            "style ids no longer fit a u16"
        );
        let hyperlink = BitField::from_manifest(&bits["hyperlink"], 0)?;
        anyhow::ensure!(
            hyperlink.mask == 1,
            "the hyperlink flag is no longer one bit"
        );
        anyhow::ensure!(
            codepoint.mask <= u32::MAX as u64,
            "codepoints no longer fit a u32"
        );
        let palette_index =
            BitField::from_manifest(&arms["BG_COLOR_PALETTE"]["bits"]["index"], content_lsb)?;
        let red = BitField::from_manifest(&rgb["r"], content_lsb)?;
        let green = BitField::from_manifest(&rgb["g"], content_lsb)?;
        let blue = BitField::from_manifest(&rgb["b"], content_lsb)?;
        anyhow::ensure!(
            [palette_index, red, green, blue]
                .iter()
                .all(|field| field.mask <= u8::MAX as u64),
            "background colors no longer fit a byte"
        );
        Ok(Self {
            content_tag,
            content_tags,
            codepoint,
            palette_index,
            red,
            green,
            blue,
            style_id,
            wide,
            wides,
            hyperlink,
        })
    }

    fn decode(&self, packed: u64) -> DecodedCell {
        let content = self.content_tags[self.content_tag.read(packed) as usize];
        let codepoint = match content {
            CellContentTag::Codepoint | CellContentTag::CodepointGrapheme => {
                self.codepoint.read(packed) as u32
            }
            CellContentTag::BgColorPalette | CellContentTag::BgColorRgb => 0,
        };
        DecodedCell {
            content,
            codepoint,
            wide: self.wides[self.wide.read(packed) as usize],
            style_id: self.style_id.read(packed) as u16,
            has_hyperlink: self.hyperlink.read(packed) != 0,
        }
    }

    fn palette_index(&self, packed: u64) -> u8 {
        self.palette_index.read(packed) as u8
    }

    fn rgb(&self, packed: u64) -> Rgb {
        Rgb {
            r: self.red.read(packed) as u8,
            g: self.green.read(packed) as u8,
            b: self.blue.read(packed) as u8,
        }
    }
}

/// Maps every value a two-bit enum field can hold to its Rust variant.
fn enum_table<T: Copy>(
    values: &serde_json::Value,
    field: BitField,
    variants: [(&str, T); 4],
) -> Result<[T; 4]> {
    anyhow::ensure!(field.mask == 3, "enum field is no longer two bits wide");
    let mut table: [Option<T>; 4] = [None; 4];
    for (name, variant) in variants {
        let value = values[name]
            .as_u64()
            .with_context(|| format!("no enum value {name}"))?;
        let slot = table
            .get_mut(value as usize)
            .with_context(|| format!("enum value {name} = {value} out of range"))?;
        anyhow::ensure!(slot.is_none(), "two enum names share value {value}");
        *slot = Some(variant);
    }
    let [first, second, third, fourth] =
        table.map(|variant| variant.context("enum value without a variant"));
    Ok([first?, second?, third?, fourth?])
}

/// The packed value of a cell, which libghostty-rs keeps private.
fn packed_cell(cell: libghostty_vt::screen::Cell) -> u64 {
    // SAFETY: `Cell` wraps libghostty's packed `u64` by value, and `transmute`
    // fails to compile unless both have the same size.
    unsafe { std::mem::transmute::<libghostty_vt::screen::Cell, u64>(cell) }
}

/// Programs print this in the cells a kitty graphics image covers. It and its
/// combining marks say which part of the image goes there, and are not text.
const IMAGE_PLACEHOLDER: char = '\u{10EEEE}';

/// Copies one row out of libghostty's render state.
fn read_row(
    terminal: &GhosttyTerminal<'_>,
    cells: &mut CellIterator<'static>,
    layout: &CellLayout,
    row: &RowIteration<'static, '_>,
    viewport_row: u32,
) -> Vec<CellData> {
    let raw_cells = row.cells_raw().expect("read cells");
    let mut output = Vec::with_capacity(raw_cells.len());
    let mut graphemes = Vec::new();
    // Style ids are only unique within a page, and a row never spans pages.
    let mut styles: Vec<(u16, CellStyle)> = Vec::new();
    // Neighboring cells mostly carry the same link, and then share its text.
    let mut uri_buffer = Vec::new();
    let mut link: Option<Hyperlink> = None;
    // Moved only to the few cells whose raw value isn't enough, since each move is an FFI call.
    let mut cell = cells.update(row).expect("iterate cells");
    for (raw, column) in raw_cells.zip(0..) {
        let packed = packed_cell(raw);
        let DecodedCell {
            content,
            codepoint,
            wide,
            style_id,
            has_hyperlink,
        } = layout.decode(packed);
        let has_styling = style_id != 0;
        let mut data = CellData::default();
        let mut zerowidth = None;
        match content {
            CellContentTag::Codepoint => match codepoint {
                0 => {}
                codepoint => {
                    data.character = char::from_u32(codepoint).expect("cells hold valid codepoints")
                }
            },
            CellContentTag::CodepointGrapheme => {
                cell.select(column).expect("select cell");
                graphemes.resize(cell.graphemes_len().expect("read graphemes") as usize, ' ');
                cell.graphemes_buf(&mut graphemes).expect("read graphemes");
                if let Some((&first, rest)) = graphemes.split_first() {
                    data.character = first;
                    if !rest.is_empty() {
                        zerowidth = Some(Box::from(rest));
                    }
                }
            }
            CellContentTag::BgColorPalette => {
                data.bg = indexed_color(layout.palette_index(packed));
            }
            CellContentTag::BgColorRgb => {
                data.bg = Color::Spec(layout.rgb(packed));
            }
        }
        if data.character == IMAGE_PLACEHOLDER {
            data.character = ' ';
            zerowidth = None;
        }
        data.flags
            .set(CellFlags::WIDE_CHAR_SPACER, wide == CellWide::SpacerTail);

        // Most cells use the default style, which needs no lookup.
        if has_styling {
            let style = match styles.iter().find(|(cached, _)| *cached == style_id) {
                Some((_, style)) => *style,
                None => {
                    cell.select(column).expect("select cell");
                    let style = CellStyle::new(cell.style().expect("read cell style"));
                    styles.push((style_id, style));
                    style
                }
            };
            data.fg = style.fg;
            if matches!(
                content,
                CellContentTag::Codepoint | CellContentTag::CodepointGrapheme
            ) {
                data.bg = style.bg;
            }
            data.flags.0 |= style.flags.0;
        }

        let hyperlink = if has_hyperlink {
            let grid_ref = terminal
                .grid_ref(GhosttyPoint::Viewport(PointCoordinate {
                    x: column,
                    y: viewport_row,
                }))
                .expect("resolve visible cell");
            let uri = hyperlink_uri(&grid_ref, &mut uri_buffer);
            if uri.as_deref() != link.as_ref().map(Hyperlink::uri) {
                link = uri.map(|uri| Hyperlink::new(None::<String>, uri.into_owned()));
            }
            link.clone()
        } else {
            None
        };
        if zerowidth.is_some() || hyperlink.is_some() {
            data.extra = Some(Arc::new(CellExtra {
                zerowidth,
                hyperlink,
            }));
        }

        output.push(data);
    }
    output
}

pub(super) fn make_content(term: &Term, last_content: &Content) -> Content {
    let Frame {
        cells,
        display_offset,
        mut cursor,
        cursor_style,
        mut cursor_char,
        cursor_blinking,
        images,
    } = term.renderer.borrow_mut().display_frame(&term.terminal);
    if cursor_blinking != term.cursor_blinking.replace(cursor_blinking) {
        term.events.send(TerminalBackendEvent::CursorBlinkingChange);
    }
    if let Some(mut point) = vi_cursor(term) {
        if cell_width(term, point) == CellWide::SpacerTail {
            point.column -= 1;
        }
        cursor = Cursor {
            shape: cursor_style,
            point,
        };
        cursor_char = cell_char(term, point).unwrap_or(' ');
    }
    let columns = screen_columns(term);
    let screen_lines = screen_rows(term);
    let total_lines = total_lines(term);
    let history = history_rows(term);

    let bottom_line = screen_lines as i32 - 1 - display_offset as i32;
    let bottom_row_occupied = cursor.point.line >= bottom_line
        || cells
            .iter()
            .rev()
            .take_while(|cell| cell.point.line >= bottom_line)
            .any(|cell| cell.character() != ' ');

    let (last_hovered_word, grid_lines_change) = adjusted_last_hovered_word(
        columns,
        screen_lines,
        total_lines,
        display_offset,
        last_content,
    );

    Content {
        cells,
        mode: modes(term),
        total_lines,
        display_offset,
        columns,
        screen_lines,
        selection_text: Default::default(),
        selection: selection_range(term),
        cursor,
        cursor_char,
        terminal_bounds: last_content.terminal_bounds,
        last_hovered_word,
        grid_lines_change,
        scrolled_to_top: display_offset == history,
        scrolled_to_bottom: display_offset == 0,
        bottom_row_occupied,
        images,
    }
}

pub(super) fn renderable_cells(term: &Term) -> RenderableCells<'static> {
    RenderableCells {
        cells: Box::new(
            term.renderer
                .borrow_mut()
                .display_frame(&term.terminal)
                .cells
                .into_iter(),
        ),
    }
}

/// All text in the terminal, scrollback included.
pub(super) fn content_text(term: &Term) -> String {
    match term.terminal.select_all().expect("select all") {
        Some(all) => format_text(term, all, true),
        None => String::new(),
    }
}

/// The selected text without trailing blanks, a line per row unless wrapped
/// lines are joined.
fn format_text(term: &Term, selection: GhosttySelection<'_>, join_wrapped: bool) -> String {
    let mut formatter = Formatter::new(&term.terminal).expect("create formatter");
    let bytes = formatter
        .set_selection(Some(selection))
        .and_then(|formatter| formatter.set_unwrap(join_wrapped))
        .and_then(|formatter| formatter.set_trim(true))
        .and_then(|formatter| formatter.format_alloc(None))
        .expect("format text");
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(super) fn full_content_range(term: &Term) -> Range {
    Range::new(
        Point::new(-(history_rows(term) as i32), 0),
        Point::new(
            screen_rows(term) as i32 - 1,
            screen_columns(term).saturating_sub(1),
        ),
    )
}

pub(super) fn last_non_empty_lines(term: &Term, line_count: usize) -> Vec<String> {
    let text = content_text(term);
    let mut lines = text
        .lines()
        .rev()
        .map(str::trim_end)
        .filter(|line| !line.is_empty())
        .take(line_count)
        .map(str::to_string)
        .collect::<Vec<_>>();
    lines.reverse();
    lines
}

/// Clears everything but the cursor's line and moves that line to the top of the screen.
pub(super) fn clear_saved_screen(term: &mut Term) {
    let cursor_row = term.terminal.cursor_y().expect("read cursor row");
    let column = term.terminal.cursor_x().expect("read cursor column");
    let mut sequence = String::from("\x1b[3J");
    if cursor_row > 0 {
        sequence.push_str(&format!("\x1b[{cursor_row}S\x1b[3J"));
    }
    if screen_rows(term) > 1 {
        sequence.push_str("\x1b[2;1H\x1b[J");
    }
    sequence.push_str(&format!("\x1b[1;{}H", column + 1));
    write_from_ground(&mut term.terminal, sequence.as_bytes());
}

/// libghostty allocates history as it grows, so there is no unused space to free.
pub(super) fn shrink_to_used(_term: &mut Term) {}

/// Appends a stringified task summary to the terminal, after its output.
///
/// SAFETY: kept `unsafe` to match the alacritty backend; writing through the
/// parser keeps libghostty's state consistent.
pub(super) unsafe fn append_text_to_term(term: &mut Term, text_lines: &[&str]) {
    let mut text = String::from("\r\n");
    for line in text_lines {
        // The parser would act on control characters, which alacritty drops.
        text.extend(line.chars().filter(|character| !character.is_control()));
        text.push_str("\r\n");
    }
    // The task's output may have ended inside an escape sequence.
    write_from_ground(&mut term.terminal, text.as_bytes());
}

// --- Search and hyperlinks ---

impl Search {
    /// Ignores case unless the pattern has an uppercase letter.
    pub fn new(regex: &str) -> Option<Self> {
        let has_uppercase = regex.chars().any(char::is_uppercase);
        Some(Self {
            search: SearchData::Regex(
                regex::RegexBuilder::new(regex)
                    .case_insensitive(!has_uppercase)
                    .build()
                    .ok()?,
            ),
        })
    }

    /// libghostty matches literal text, ignoring the case of ASCII letters.
    pub fn literal(text: &str) -> Option<Self> {
        Some(Self {
            search: SearchData::Literal(text.to_owned()),
        })
    }
}

/// Matches on the active screen, scrollback included, from oldest to newest.
pub(super) fn search_matches(term: &mut Term, searcher: Search) -> Vec<Range> {
    match searcher.search {
        SearchData::Literal(needle) => literal_matches(term, &needle),
        SearchData::Regex(regex) => regex_matches(term, &regex),
    }
}

fn literal_matches(term: &mut Term, needle: &str) -> Vec<Range> {
    let mut search = GhosttySearch::new(&term.terminal).expect("create search");
    search
        .set_needle(&mut term.terminal, needle.as_bytes())
        .expect("set search needle");
    let term = &*term;
    let terminal = &term.terminal;
    search.run(terminal).expect("run search");
    let point = |grid_ref| grid_ref_point(term, grid_ref).expect("match is on the active screen");
    let mut storage = MatchBuffer::new();
    search
        .matches(terminal, &mut storage)
        .expect("read search matches")
        .rev()
        .map(|found| Range::new(point(found.start()), point(found.end())))
        .collect()
}

/// Matches within each line, joined where it wraps.
fn regex_matches(term: &Term, regex: &regex::Regex) -> Vec<Range> {
    let columns = screen_columns(term);
    let last_row = total_lines(term) - 1;
    let history = history_rows(term) as i32;
    let every_row = GhosttySelection::new(
        &term.terminal,
        grid_ref_at(term, Point::new(-history, 0)),
        grid_ref_at(term, Point::new(screen_rows(term) as i32 - 1, columns - 1)),
        false,
    );
    // The formatter's own joining drops some blanks and wrapped blank rows,
    // which would put matches on the wrong cells.
    let text = format_text(term, every_row, false);
    let mut text_rows = text.split('\n');
    let mut matches = Vec::new();
    let mut line = String::new();
    let mut row = 0;
    while row <= last_row {
        let start = Point::new(row as i32 - history, 0);
        line.clear();
        // Rows below the last text are missing from the formatted text.
        line.push_str(text_rows.next().unwrap_or_default());
        let mut rows = 1;
        while row < last_row && row_is_wrapped(term, row as u32) {
            row += 1;
            let width = rows * columns;
            line.extend(std::iter::repeat_n(' ', width.saturating_sub(line.len())));
            line.push_str(text_rows.next().unwrap_or_default());
            rows += 1;
        }
        row += 1;
        if line.is_ascii() {
            // One byte per cell, so the cells need not be read, which is slow.
            let point = |offset: usize| {
                Point::new(start.line + (offset / columns) as i32, offset % columns)
            };
            matches.extend(
                regex
                    .find_iter(line.trim_end_matches(' '))
                    .filter(|found| !found.is_empty())
                    .map(|found| Range::new(point(found.start()), point(found.end() - 1))),
            );
        } else if rows > 1 || regex.is_match(&line) {
            // Joined rows are padded by the byte, so only a single row's text
            // can rule the line out.
            let line = line_text(term, start);
            matches.extend(
                regex
                    .find_iter(line.text.trim_end_matches(' '))
                    .filter(|found| !found.is_empty())
                    .map(|found| line.range(found.range())),
            );
        }
    }
    matches
}

const URL_REGEX: &str = r#"(ipfs:|ipns:|magnet:|mailto:|gemini://|gopher://|https://|http://|news:|file://|git://|ssh:|ftp://|zed://)[^\u{0000}-\u{001F}\u{007F}-\u{009F}<>"\s{-}\^⟨⟩`']+"#;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct HyperlinkMatch {
    pub(crate) text: String,
    pub(crate) is_url: bool,
    pub(crate) range: Range,
}

pub(crate) struct RegexSearches {
    url_regex: regex::Regex,
    path_hyperlink_regexes: Vec<regex::Regex>,
    path_hyperlink_timeout: Duration,
}

impl Default for RegexSearches {
    fn default() -> Self {
        Self::new(Vec::<String>::new(), Duration::ZERO)
    }
}

impl RegexSearches {
    pub(crate) fn new(
        path_hyperlink_regexes: impl IntoIterator<Item: AsRef<str>>,
        path_hyperlink_timeout: Duration,
    ) -> Self {
        Self {
            url_regex: regex::Regex::new(URL_REGEX).expect("URL regex is valid"),
            path_hyperlink_regexes: path_hyperlink_regexes
                .into_iter()
                .filter_map(|regex| {
                    regex::Regex::new(regex.as_ref())
                        .inspect_err(|error| {
                            log::warn!(
                                "Ignoring path hyperlink regex specified in \
                                 `terminal.path_hyperlink_regexes`:\n\n\t{}\n\nError: {error}",
                                regex.as_ref(),
                            )
                        })
                        .ok()
                })
                .collect(),
            path_hyperlink_timeout,
        }
    }
}

/// The text of a wrapped line, with the grid position of each character.
struct LineText {
    text: String,
    /// Byte offset of each character in `text`, with its first and last cell.
    chars: Vec<(usize, Point, Point)>,
}

impl LineText {
    fn char_index_at(&self, point: Point) -> Option<usize> {
        self.chars
            .iter()
            .position(|(_, start, end)| *start <= point && point <= *end)
    }

    /// Grid range of the characters in `bytes`, which must be non-empty. A
    /// combining mark counts as the character it is on.
    fn range(&self, bytes: StdRange<usize>) -> Range {
        let index_at = |offset| self.chars.partition_point(|(byte, _, _)| *byte <= offset) - 1;
        let first = index_at(bytes.start);
        let last = index_at(bytes.end - 1);
        Range::new(self.chars[first].1, self.chars[last].2)
    }
}

fn row_is_wrapped(term: &Term, y: u32) -> bool {
    term.terminal
        .grid_ref(GhosttyPoint::Screen(PointCoordinate { x: 0, y }))
        .and_then(|grid_ref| grid_ref.row()?.is_wrapped())
        .expect("read row")
}

/// The wrapped line containing `point`, read cell by cell.
fn line_text(term: &Term, point: Point) -> LineText {
    let GhosttyPoint::Screen(coordinate) = screen_point(term, point) else {
        unreachable!()
    };
    let last_row = (history_rows(term) + screen_rows(term) - 1) as u32;
    let mut first = coordinate.y;
    while first > 0 && row_is_wrapped(term, first - 1) {
        first -= 1;
    }
    let mut last = coordinate.y;
    while last < last_row && row_is_wrapped(term, last) {
        last += 1;
    }

    let columns = screen_columns(term) as u16;
    let mut line = LineText {
        text: String::new(),
        chars: Vec::new(),
    };
    let mut graphemes = vec!['\0'; 16];
    for y in first..=last {
        for x in 0..columns {
            let grid_ref = term
                .terminal
                .grid_ref(GhosttyPoint::Screen(PointCoordinate { x, y }))
                .expect("resolve cell");
            let cell = grid_ref.cell().expect("read cell");
            let wide = cell.wide().expect("read cell width");
            if matches!(wide, CellWide::SpacerTail | CellWide::SpacerHead) {
                continue;
            }
            let start = zed_point(term, PointCoordinate { x, y });
            let mut end = start;
            if wide == CellWide::Wide {
                end.column += 1;
            }
            line.chars.push((line.text.len(), start, end));
            let len = match grid_ref.graphemes(&mut graphemes) {
                Err(libghostty_vt::Error::OutOfSpace { required }) => {
                    graphemes.resize(required, '\0');
                    grid_ref.graphemes(&mut graphemes)
                }
                result => result,
            }
            .expect("read graphemes");
            match graphemes[..len].first() {
                None | Some('\t') => line.text.push(' '),
                Some(_) => line.text.extend(&graphemes[..len]),
            }
        }
    }
    line
}

/// The URI of the cell's OSC 8 link, read into `buffer`; `None` without a link.
fn hyperlink_uri<'a>(grid_ref: &GridRef<'_>, buffer: &'a mut Vec<u8>) -> Option<Cow<'a, str>> {
    let len = match grid_ref.hyperlink_uri(buffer) {
        Err(libghostty_vt::Error::OutOfSpace { required }) => {
            buffer.resize(required, 0);
            grid_ref.hyperlink_uri(buffer)
        }
        result => result,
    }
    .expect("read hyperlink");
    (len > 0).then(|| String::from_utf8_lossy(&buffer[..len]))
}

/// The OSC 8 link at `point`, spanning the neighboring cells that carry the same link.
fn osc8_hyperlink(term: &Term, point: Point) -> Option<(String, Range)> {
    let mut buffer = Vec::new();
    let mut uri_at = |point| {
        let grid_ref = term.terminal.grid_ref(screen_point(term, point)).ok()?;
        hyperlink_uri(&grid_ref, &mut buffer).map(Cow::into_owned)
    };
    let uri = uri_at(point)?;
    let line = line_text(term, point);
    let index = line.char_index_at(point)?;
    let mut same_link =
        |&(_, start, _): &(usize, Point, Point)| uri_at(start).as_ref() == Some(&uri);
    let first = line.chars[..index]
        .iter()
        .rposition(|char| !same_link(char))
        .map_or(0, |position| position + 1);
    let last = line.chars[index..]
        .iter()
        .position(|char| !same_link(char))
        .map_or(line.chars.len(), |position| index + position)
        - 1;
    Some((uri, Range::new(line.chars[first].1, line.chars[last].2)))
}

/// Drops trailing punctuation that usually ends the sentence rather than the URL.
fn trim_url_punctuation(url: &str) -> &str {
    let (open, mut close) = url.chars().fold((0, 0), |(open, close), c| match c {
        '(' => (open + 1, close),
        ')' => (open, close + 1),
        _ => (open, close),
    });
    let mut url = url;
    while let Some(last) = url.chars().last() {
        let trim = match last {
            '.' | ',' | ':' | ';' | '(' => true,
            ')' if close > open => {
                close -= 1;
                true
            }
            _ => false,
        };
        if !trim {
            break;
        }
        url = &url[..url.len() - last.len_utf8()];
    }
    url
}

/// Byte offset just past the first unbalanced `(`, if any.
fn first_unbalanced_open_paren(s: &str) -> Option<usize> {
    let mut balance: i32 = 0;
    let mut first_unmatched = None;
    for (i, c) in s.char_indices() {
        match c {
            '(' => {
                if balance == 0 {
                    first_unmatched = Some(i + c.len_utf8());
                }
                balance += 1;
            }
            ')' => {
                balance -= 1;
                if balance <= 0 {
                    balance = 0;
                    first_unmatched = None;
                }
            }
            _ => {}
        }
    }
    first_unmatched.filter(|_| balance > 0)
}

fn url_match(line: &LineText, hovered: usize, regex: &regex::Regex) -> Option<(String, Range)> {
    let found = regex
        .find_iter(&line.text)
        .find(|found| found.range().contains(&hovered))?;
    let url = trim_url_punctuation(found.as_str());
    if url.is_empty() || found.start() + url.len() <= hovered {
        return None;
    }
    Some((
        url.to_string(),
        line.range(found.start()..found.start() + url.len()),
    ))
}

fn path_match(
    line: &LineText,
    hovered: usize,
    regexes: &[regex::Regex],
    timeout: Duration,
) -> Option<(String, Range)> {
    if regexes.is_empty() || timeout.is_zero() {
        return None;
    }
    let started = Instant::now();
    let text = line.text.trim_ascii_end();
    if text.len() <= hovered {
        return None;
    }
    for regex in regexes {
        let mut path_found = false;
        for captures in regex.captures_iter(text) {
            path_found = true;
            let whole = captures
                .get(0)
                .expect("capture 0 is the whole match")
                .range();
            let parse = |name: &str| {
                captures
                    .name(name)
                    .and_then(|capture| capture.as_str().parse::<u32>().ok())
            };
            let (mut path_range, position) = match captures.name("path") {
                Some(path) => (
                    path.range(),
                    parse("line").map(|line| (line, parse("column"))),
                ),
                None => (whole.clone(), None),
            };
            let mut link_range = captures.name("link").map_or(whole, |link| link.range());
            if let Some(trim) = first_unbalanced_open_paren(&text[path_range.clone()]) {
                path_range.start += trim;
                link_range.start = link_range.start.max(path_range.start);
            }
            if link_range.is_empty() || !link_range.contains(&hovered) {
                continue;
            }
            let mut path = text[path_range].to_string();
            if let Some((line_number, column)) = position {
                path += &format!(":{line_number}");
                if let Some(column) = column {
                    path += &format!(":{column}");
                }
            }
            return Some((path, line.range(link_range)));
        }
        if path_found {
            return None;
        }
        if started.elapsed() > timeout {
            log::warn!(
                "Timed out processing path hyperlink regexes after {}ms",
                started.elapsed().as_millis()
            );
            return None;
        }
    }
    None
}

/// Treats `file://` links as paths, so line numbers at their end are handled like a path's.
fn normalize_hyperlink_match(
    text: String,
    is_url: bool,
    range: Range,
    path_style: PathStyle,
) -> HyperlinkMatch {
    if !is_url || !text.starts_with("file://") {
        return HyperlinkMatch {
            text,
            is_url,
            range,
        };
    }
    let path = url::Url::parse(&text)
        .ok()
        .and_then(|url| url.to_file_path_ext(path_style).ok())
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|| text.strip_prefix("file://").unwrap_or(&text).to_string());
    HyperlinkMatch {
        text: path,
        is_url: false,
        range,
    }
}

/// Finds the OSC 8 link, URL or path under `point`.
pub(super) fn find_from_terminal_point(
    term: &Term,
    point: Point,
    regex_searches: &mut RegexSearches,
    path_style: PathStyle,
) -> Option<HyperlinkMatch> {
    if let Some((uri, range)) = osc8_hyperlink(term, point) {
        return Some(normalize_hyperlink_match(uri, true, range, path_style));
    }
    let line = line_text(term, point);
    let hovered = line.chars[line.char_index_at(point)?].0;
    if let Some((url, range)) = url_match(&line, hovered, &regex_searches.url_regex) {
        return Some(normalize_hyperlink_match(url, true, range, path_style));
    }
    let (path, range) = path_match(
        &line,
        hovered,
        &regex_searches.path_hyperlink_regexes,
        regex_searches.path_hyperlink_timeout,
    )?;
    Some(normalize_hyperlink_match(path, false, range, path_style))
}

// --- Zed type impls ---

impl Hyperlink {
    pub fn new<T: ToString>(id: Option<T>, uri: String) -> Self {
        Self {
            data: HyperlinkData::Owned {
                id: id.map(|id| Arc::from(id.to_string())),
                uri: Arc::from(uri),
            },
        }
    }

    pub fn id(&self) -> Option<&str> {
        match &self.data {
            HyperlinkData::Backend(never) => match *never {},
            HyperlinkData::Owned { id, .. } => id.as_deref(),
        }
    }

    pub fn uri(&self) -> &str {
        match &self.data {
            HyperlinkData::Backend(never) => match *never {},
            HyperlinkData::Owned { uri, .. } => uri,
        }
    }
}

impl Cell {
    #[inline]
    pub fn character(&self) -> char {
        self.cell.character
    }

    #[cfg(test)]
    pub(crate) fn set_character(&mut self, character: char) {
        self.cell.character = character;
    }

    #[inline]
    pub fn foreground(&self) -> Color {
        self.cell.fg
    }

    #[inline]
    pub fn background(&self) -> Color {
        self.cell.bg
    }

    #[inline]
    pub fn zerowidth(&self) -> Option<&[char]> {
        self.cell.extra.as_ref()?.zerowidth.as_deref()
    }

    #[inline]
    pub fn hyperlink(&self) -> Option<Hyperlink> {
        self.cell.extra.as_ref()?.hyperlink.clone()
    }

    #[inline]
    pub fn is_inverse(&self) -> bool {
        self.cell.flags.has(CellFlags::INVERSE)
    }

    #[inline]
    pub fn is_wide_char_spacer(&self) -> bool {
        self.cell.flags.has(CellFlags::WIDE_CHAR_SPACER)
    }

    #[inline]
    pub fn is_dim(&self) -> bool {
        self.cell.flags.has(CellFlags::DIM)
    }

    #[inline]
    pub fn has_underline(&self) -> bool {
        self.cell.flags.has(CellFlags::UNDERLINE)
    }

    #[inline]
    pub fn has_undercurl(&self) -> bool {
        self.cell.flags.has(CellFlags::UNDERCURL)
    }

    #[inline]
    pub fn has_strikeout(&self) -> bool {
        self.cell.flags.has(CellFlags::STRIKEOUT)
    }

    #[inline]
    pub fn is_bold(&self) -> bool {
        self.cell.flags.has(CellFlags::BOLD)
    }

    #[inline]
    pub fn is_italic(&self) -> bool {
        self.cell.flags.has(CellFlags::ITALIC)
    }

    #[inline]
    pub fn has_visible_style_modifier(&self) -> bool {
        self.has_underline() || self.is_inverse() || self.has_strikeout()
    }
}

impl Iterator for RenderableCells<'_> {
    type Item = IndexedCell;

    fn next(&mut self) -> Option<Self::Item> {
        self.cells.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.cells.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use futures::channel::mpsc::{UnboundedReceiver, unbounded};
    use gpui::{bounds, point, px, size};

    use super::*;

    /// Ten columns and three rows of cells 10 pixels square.
    fn test_bounds() -> TerminalBounds {
        TerminalBounds::new(
            px(10.),
            px(10.),
            bounds(point(px(0.), px(0.)), size(px(100.), px(30.))),
        )
    }

    fn test_term(
        cursor_shape: SettingsCursorShape,
    ) -> (Arc<TermLock>, UnboundedReceiver<PtyEvent>) {
        let (events_tx, events_rx) = unbounded();
        let term = new_term(
            &pty_term_config(100, cursor_shape),
            test_bounds(),
            events_tx,
            AlternateScroll::On,
            0,
        );
        allow_render_holds(&mut term.lock());
        (term, events_rx)
    }

    fn line_text(frame: &Frame, line: i32) -> String {
        frame
            .cells
            .iter()
            .filter(|cell| cell.point.line == line)
            .map(|cell| cell.character())
            .collect::<String>()
            .trim_end()
            .to_string()
    }

    fn live_frame(term: &Term) -> Frame {
        term.renderer.borrow_mut().display_frame(&term.terminal)
    }

    fn select(term: &mut Term, ty: SelectionType, start: Point, end: Point) {
        let mut selection = Selection::new(ty, start, SelectionSide::Left);
        selection.update(end, SelectionSide::Right);
        set_selection(term, Some(&selection));
    }

    #[test]
    fn cell_layout_decodes_like_libghostty() {
        use libghostty_vt::screen::cell as cell_key;

        const COLUMNS: u16 = 40;
        let mut terminal = GhosttyTerminal::new(COLUMNS, 8).unwrap();
        terminal.vt_write(
            format!(
                "plain \x1b[1;31mbold red\x1b[0m \x1b[38;5;123;4mpalette\x1b[0m \
                 \x1b[38;2;1;2;3;3mrgb\x1b[0m\
                 \x1b[2;1H\x1b[44m\x1b[K\x1b[0m\
                 \x1b[3;1H\x1b[48;5;200m\x1b[K\x1b[0m\
                 \x1b[4;1H\x1b[48;2;10;200;30m\x1b[K\x1b[0m\
                 \x1b[5;1He\u{301} a\u{308}\u{323} \u{1f469}\u{200d}\u{1f4bb} 中文 \
                 \x1b]8;;https://example.com/x\x1b\\link\x1b]8;;\x1b\\\
                 \x1b[6;{COLUMNS}H中"
            )
            .as_bytes(),
        );
        let layout = CellLayout::from_manifest().unwrap();
        let mut state = RenderState::new().unwrap();
        let snapshot = state.update(&terminal).unwrap();
        let mut rows = RowIterator::new().unwrap();
        let mut iteration = rows.update(&snapshot).unwrap();
        let mut contents = Vec::new();
        let mut wides = Vec::new();
        let mut style_pairs = Vec::new();
        let mut styled = 0;
        let mut linked = 0;
        while let Some(row) = iteration.next() {
            for raw in row.cells_raw().unwrap() {
                let (content, codepoint, wide, has_styling, style_id, has_hyperlink) = raw
                    .get_multi((
                        cell_key::ContentTag,
                        cell_key::Codepoint,
                        cell_key::Wide,
                        cell_key::HasStyling,
                        cell_key::StyleId,
                        cell_key::HasHyperlink,
                    ))
                    .unwrap();
                let packed = packed_cell(raw);
                let decoded = layout.decode(packed);
                assert_eq!(
                    decoded,
                    DecodedCell {
                        content,
                        codepoint: u32::from(codepoint),
                        wide,
                        style_id: decoded.style_id,
                        has_hyperlink,
                    },
                    "{packed:#018x}"
                );
                assert_eq!(decoded.style_id != 0, has_styling, "{packed:#018x}");
                // libghostty-rs's style ids are opaque, so check that both group cells alike.
                match style_pairs
                    .iter()
                    .find(|(decoded_id, id)| *decoded_id == decoded.style_id || *id == style_id)
                {
                    Some(pair) => assert_eq!(*pair, (decoded.style_id, style_id), "{packed:#018x}"),
                    None => style_pairs.push((decoded.style_id, style_id)),
                }
                match content {
                    CellContentTag::BgColorPalette => assert_eq!(
                        layout.palette_index(packed),
                        raw.bg_color_palette().unwrap().0
                    ),
                    CellContentTag::BgColorRgb => {
                        let expected = raw.bg_color_rgb().unwrap();
                        let decoded = layout.rgb(packed);
                        assert_eq!(
                            (decoded.r, decoded.g, decoded.b),
                            (expected.r, expected.g, expected.b)
                        );
                    }
                    CellContentTag::Codepoint | CellContentTag::CodepointGrapheme => {}
                }
                if !contents.contains(&content) {
                    contents.push(content);
                }
                if !wides.contains(&wide) {
                    wides.push(wide);
                }
                styled += has_styling as usize;
                linked += has_hyperlink as usize;
            }
        }
        assert_eq!(contents.len(), 4, "content tags seen: {contents:?}");
        assert_eq!(wides.len(), 4, "widths seen: {wides:?}");
        assert!(style_pairs.len() > 2, "styles seen: {style_pairs:?}");
        assert!(styled > 0 && linked > 0);
    }

    #[test]
    fn starts_with_the_configured_cursor_shape() {
        let (term, _events) = test_term(SettingsCursorShape::Bar);
        assert_eq!(live_frame(&term.lock()).cursor.shape, CursorShape::Bar);
    }

    #[test]
    fn keeps_the_programs_cursor_style_when_the_default_changes() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        term.lock().terminal.vt_write(b"\x1b[6 q");
        apply_config(&term, &pty_term_config(100, SettingsCursorShape::Hollow));
        assert_eq!(live_frame(&term.lock()).cursor.shape, CursorShape::Bar);
    }

    #[test]
    fn encodes_keys_with_the_kitty_protocol_once_enabled() {
        let (term, mut events) = test_term(SettingsCursorShape::Block);
        fn encode(term: &TermLock, keystroke: &'static str, text: Option<&str>) -> Option<String> {
            let mut keystroke = Keystroke::parse(keystroke).unwrap();
            keystroke.key_char = text.map(str::to_owned);
            let mode = modes(&term.lock());
            encode_key(term, &keystroke, mode, false).map(Cow::into_owned)
        }
        assert_eq!(encode(&term, "shift-enter", None), Some("\x0a".into()));

        term.lock().terminal.vt_write(b"\x1b[>1u\x1b[?u");
        let Ok(PtyEvent::Event(TerminalBackendEvent::PtyWrite(reply), _)) = events.try_recv()
        else {
            panic!("expected a kitty keyboard reply");
        };
        assert_eq!(reply, "\x1b[?1u");
        assert_eq!(
            encode(&term, "shift-enter", None),
            Some("\x1b[13;2u".into())
        );
        assert_eq!(encode(&term, "ctrl-i", None), Some("\x1b[105;5u".into()));
        assert_eq!(encode(&term, "tab", Some("\t")), Some("\t".into()));
        assert_eq!(encode(&term, "escape", None), Some("\x1b[27u".into()));
        assert_eq!(encode(&term, "f5", None), Some("\x1b[15~".into()));
        assert_eq!(encode(&term, "ctrl-space", None), Some("\x1b[32;5u".into()));
        assert_eq!(
            encode(&term, "alt-space", Some(" ")),
            Some("\x1b[32;3u".into())
        );
        // Typed text arrives through text input, also with shift or caps lock.
        assert_eq!(encode(&term, "a", Some("a")), None);
        assert_eq!(encode(&term, "shift-a", Some("A")), None);
        assert_eq!(encode(&term, "shift-a", Some("a")), None);
        assert_eq!(encode(&term, "!", Some("!")), None);
        // Dead keys and compose sequences type their text later.
        assert_eq!(encode(&term, "'", None), None);
        // On an Icelandic layout GPUI names the æ key after the US ";" key.
        assert_eq!(encode(&term, ";", Some("æ")), None);
        assert_eq!(
            encode(&term, "alt-;", Some("æ")),
            Some("\x1b[230;3u".into())
        );
    }

    #[test]
    fn shows_the_frame_from_the_start_of_a_render_hold() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"before\x1b[?2026h\rafter ");
        assert_eq!(line_text(&live_frame(&term), 0), "before");
        term.terminal.vt_write(b"\x1b[?2026l");
        assert_eq!(line_text(&live_frame(&term), 0), "after");
    }

    #[test]
    fn shows_updates_at_once_without_an_io_loop() {
        let (events_tx, _events) = unbounded();
        let term = new_term(
            &display_only_term_config(100, SettingsCursorShape::Block),
            test_bounds(),
            events_tx,
            AlternateScroll::On,
            0,
        );
        let mut term = term.lock();
        term.terminal.vt_write(b"before");
        live_frame(&term);
        term.terminal.vt_write(b"\x1b[?2026h\rafter ");
        assert_eq!(line_text(&live_frame(&term), 0), "after");
    }

    #[test]
    fn shows_the_live_screen_once_a_render_hold_expires() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"before\x1b[?2026h\rafter ");
        assert_eq!(line_text(&live_frame(&term), 0), "before");
        assert!(!expire_render_hold(&mut term));

        term.renderer.borrow_mut().held_since = Instant::now().checked_sub(RENDER_HOLD_TIMEOUT);
        assert!(term.renderer.borrow().held_since.is_some());
        assert_eq!(line_text(&live_frame(&term), 0), "after");
        // Drawing leaves ending the hold to the IO loop, which also ends it in the terminal.
        assert!(expire_render_hold(&mut term));
        assert!(!expire_render_hold(&mut term));

        term.terminal.vt_write(b"\x1b[?2026h\ragain ");
        assert_eq!(line_text(&live_frame(&term), 0), "after");
    }

    #[test]
    fn appends_text_after_an_unfinished_escape_sequence() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"ok\x1b]0;x");
        unsafe { append_text_to_term(&mut term, &["a\x1b[2Jb\rc"]) };
        let frame = live_frame(&term);
        assert_eq!(line_text(&frame, 0), "ok");
        // Control characters are dropped rather than acted on.
        assert_eq!(line_text(&frame, 1), "a[2Jbc");
    }

    #[test]
    fn counts_rows_with_only_a_background_as_used() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"text");
        assert_eq!(used_lines(&term), 1);
        term.terminal.vt_write(b"\x1b[3;1H\x1b[41m\x1b[K\x1b[H");
        assert_eq!(used_lines(&term), 3);
    }

    #[test]
    fn draws_images_in_place_of_their_placeholder_cells() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        // A 2x2 RGBA image shown where a placeholder cell names it by its color.
        term.terminal.vt_write(
            "\x1b_Ga=T,U=1,f=32,s=2,v=2,i=7,c=1,r=1;/wAA/wD/AP8AAP///////w==\x1b\\\
             \x1b[38;5;7m\u{10EEEE}\u{305}\u{305}\x1b[39mx"
                .as_bytes(),
        );
        let frame = live_frame(&term);
        assert_eq!(line_text(&frame, 0), " x");
        let placeholder = frame
            .cells
            .iter()
            .find(|cell| cell.point == Point::new(0, 0))
            .expect("first cell");
        assert_eq!(placeholder.zerowidth(), None);
        let [image] = frame.images.as_slice() else {
            panic!("expected one image, got {}", frame.images.len());
        };
        assert_eq!(image.bounds.origin, point(0., 0.));
    }

    #[test]
    fn shows_kitty_graphics_images() {
        let (term, mut events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        // A 2x2 RGBA image, placed at the cursor on the second row.
        term.terminal
            .vt_write(b"\r\n\x1b_Ga=T,f=32,s=2,v=2,i=7;/wAA/wD/AP8AAP///////w==\x1b\\");
        let Ok(PtyEvent::Event(TerminalBackendEvent::PtyWrite(reply), _)) = events.try_recv()
        else {
            panic!("expected a kitty graphics reply");
        };
        assert_eq!(reply, "\x1b_Gi=7;OK\x1b\\");

        let images = live_frame(&term).images;
        let [image] = images.as_slice() else {
            panic!("expected one image, got {}", images.len());
        };
        assert_eq!(image.layer, TerminalImageLayer::AboveText);
        // Cells are 10 pixels square, so the image covers a fifth of one.
        assert_eq!(image.bounds.origin, point(0., 1.));
        assert_eq!(image.bounds.size, size(0.2, 0.2));
        assert_eq!(image.source.size, size(2., 2.));
        assert_eq!(
            &image.image.as_bytes(0).unwrap()[..8],
            [0, 0, 255, 255, 0, 255, 0, 255]
        );

        // Images scroll with the text.
        term.terminal.vt_write(b"\x1b[3;1H\n");
        assert_eq!(live_frame(&term).images[0].bounds.origin, point(0., 0.));
    }

    #[test]
    fn shows_png_images() {
        let (term, mut events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        // A 2x1 image with a palette of red and blue.
        term.terminal.vt_write(
            b"\x1b_Ga=T,f=100,i=8;\
              iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAMAAADD/I+4AAAABlBMVEX/AAAAAP9sof2OAAAA\
              C0lEQVR42mNgYAQAAAQAAizeSK0AAAAASUVORK5CYII=\x1b\\",
        );
        let Ok(PtyEvent::Event(TerminalBackendEvent::PtyWrite(reply), _)) = events.try_recv()
        else {
            panic!("expected a kitty graphics reply");
        };
        assert_eq!(reply, "\x1b_Gi=8;OK\x1b\\");

        let images = live_frame(&term).images;
        let [image] = images.as_slice() else {
            panic!("expected one image, got {}", images.len());
        };
        assert_eq!(image.source.size, size(2., 1.));
        assert_eq!(
            image.image.as_bytes(0).unwrap(),
            [0, 0, 255, 255, 255, 0, 0, 255]
        );
    }

    #[test]
    fn shows_frames_a_program_draws_back_to_back() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal
            .vt_write(b"\x1b[?2026hone\x1b[?2026l\x1b[?2026h\rtwo\x1b[?2026l\x1b[?2026h\r");
        live_frame(&term);
        // The next hold starts after a shown frame, so it shows the frame finished before it.
        term.terminal
            .vt_write(b"three\x1b[?2026l\x1b[?2026h\rfour\x1b[?2026l\x1b[?2026h\r");
        assert_eq!(line_text(&live_frame(&term), 0), "three");
    }

    #[test]
    fn simple_selection_edges_wrap_to_neighboring_lines() {
        let anchor = |line, column, side| SelectionAnchor {
            point: Point::new(line, column),
            side,
        };
        // Ending on the left half of the first column ends on the line above.
        assert_eq!(
            simple_range(
                10,
                anchor(0, 2, SelectionSide::Left),
                anchor(1, 0, SelectionSide::Left)
            ),
            Some((Point::new(0, 2), Point::new(0, 9)))
        );
        // Starting on the right half of the last column starts on the line below.
        assert_eq!(
            simple_range(
                10,
                anchor(0, 9, SelectionSide::Right),
                anchor(1, 3, SelectionSide::Right)
            ),
            Some((Point::new(1, 0), Point::new(1, 3)))
        );
        assert_eq!(
            simple_range(
                10,
                anchor(0, 2, SelectionSide::Right),
                anchor(0, 3, SelectionSide::Left)
            ),
            None
        );
    }

    #[test]
    fn semantic_and_line_selections_cover_blank_cells() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"foo bar");
        select(
            &mut term,
            SelectionType::Semantic,
            Point::new(0, 1),
            Point::new(0, 1),
        );
        assert_eq!(selection_text(&term).as_deref(), Some("foo"));

        // A blank cell is a word boundary of its own.
        select(
            &mut term,
            SelectionType::Semantic,
            Point::new(0, 8),
            Point::new(0, 8),
        );
        assert_eq!(
            selection_range(&term).map(|range| (range.start, range.end)),
            Some((Point::new(0, 8), Point::new(0, 8)))
        );

        select(
            &mut term,
            SelectionType::Lines,
            Point::new(2, 0),
            Point::new(2, 0),
        );
        assert_eq!(
            selection_range(&term).map(|range| (range.start, range.end)),
            Some((Point::new(2, 0), Point::new(2, 9)))
        );

        select(
            &mut term,
            SelectionType::Lines,
            Point::new(0, 3),
            Point::new(0, 3),
        );
        assert_eq!(selection_text(&term).as_deref(), Some("foo bar\n"));
    }

    #[test]
    fn selection_start_follows_scrolled_output() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"one\r\ntwo\r\nthree");
        select(
            &mut term,
            SelectionType::Simple,
            Point::new(1, 0),
            Point::new(1, 2),
        );
        term.terminal.vt_write(b"\r\nfour");
        assert!(update_selection(
            &mut term,
            Point::new(0, 2),
            SelectionSide::Right
        ));
        assert_eq!(selection_text(&term).as_deref(), Some("two"));
    }

    #[test]
    fn switching_screens_clears_the_selection() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"one");
        select(
            &mut term,
            SelectionType::Simple,
            Point::new(0, 0),
            Point::new(0, 2),
        );
        term.terminal.vt_write(b"\x1b[?1049h");
        update_selection(&mut term, Point::new(0, 1), SelectionSide::Right);
        assert_eq!(selection_text(&term), None);
    }

    #[test]
    fn keeps_the_configured_number_of_history_lines() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        apply_config(&term, &pty_term_config(50_000, SettingsCursorShape::Block));
        let mut term = term.lock();
        // Enough lines to fill several of libghostty's pages.
        for line in 0..40_000 {
            term.terminal.vt_write(format!("{line}\r\n").as_bytes());
        }
        assert_eq!(history_size(&term), 39_998);
    }

    #[test]
    fn compressing_scrollback_keeps_its_text_and_settles() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        apply_config(&term, &pty_term_config(10_000, SettingsCursorShape::Block));
        let mut term = term.lock();
        for line in 0..5_000 {
            term.terminal
                .vt_write(format!("line {line}\r\n").as_bytes());
        }
        let text = content_text(&term);
        let activity = term.terminal.compression_activity().unwrap();
        while term
            .terminal
            .compress(CompressionMode::Incremental)
            .unwrap()
            == CompressionResult::Pending
        {}
        // The IO loop schedules compression when this changes, so compressing must not change it.
        assert_eq!(term.terminal.compression_activity().unwrap(), activity);
        assert_eq!(content_text(&term), text);
    }

    fn backend_events(events: &mut UnboundedReceiver<PtyEvent>) -> Vec<String> {
        std::iter::from_fn(|| events.try_recv().ok())
            .map(|PtyEvent::Event(event, _)| format!("{event:?}"))
            .collect()
    }

    #[test]
    fn reports_notifications_progress_and_program_status() {
        let (term, mut events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        // A right-to-left override in the body must not reach the UI.
        term.terminal
            .vt_write("\x1b]777;notify;Build;done \u{202E}ok\x1b\\".as_bytes());
        term.terminal
            .vt_write(b"\x1b]9;4;1;42\x1b\\\x1b]9;4;0\x1b\\");
        // "QXBwbHk/" is "Apply?".
        term.terminal.vt_write(
            b"\x1b]7501;state=blocked:kind=permission:app=terraform:id=us/db:msg=QXBwbHk/\x1b\\",
        );
        term.terminal.vt_write(b"\x1b]7501;state=clear\x1b\\");
        term.terminal.vt_write(b"\x1b]133;A\x1b\\");
        assert_eq!(
            backend_events(&mut events),
            [
                "DesktopNotification(Build, done ok)",
                "Progress(Some(TerminalProgress { state: Normal, percent: Some(42) }))",
                "Progress(None)",
                "ProgramStatus(ProgramStatusReport { id: \"us/db\", state: Blocked, kind: Some(Permission), \
                 progress: None, app: \"terraform\", title: \"\", message: \"Apply?\" })",
                "ProgramStatusClear(\"\")",
                "PromptStart",
            ]
        );
    }

    #[test]
    fn a_full_reset_clears_the_title_and_keeps_the_working_directory() {
        let (term, mut events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal
            .vt_write(b"\x1b]2;build\x1b\\\x1b]7;file://localhost/tmp\x1b\\");
        backend_events(&mut events);
        term.terminal.vt_write(b"\x1bc");
        assert_eq!(
            backend_events(&mut events),
            ["Progress(None)", "ProgramStatusClear(\"\")", "ResetTitle"]
        );
    }

    #[test]
    fn clearing_keeps_only_the_cursors_line() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal
            .vt_write(b"old\r\n$ command\r\nbelow\x1b[2;4H");
        clear_saved_screen(&mut term);
        let frame = live_frame(&term);
        assert_eq!(line_text(&frame, 0), "$ command");
        for line in 1..screen_rows(&term) as i32 {
            assert_eq!(line_text(&frame, line), "", "line {line}");
        }
        assert_eq!(history_rows(&term), 0);
        assert_eq!(frame.cursor.point, Point::new(0, 3));
    }

    #[test]
    fn clearing_a_single_row_screen_keeps_its_line() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        let columns = term.terminal.cols().unwrap();
        term.terminal.resize(columns, 1, 1, 1).unwrap();
        term.terminal.vt_write(b"old\r\n$ command");
        clear_saved_screen(&mut term);
        assert_eq!(line_text(&live_frame(&term), 0), "$ command");
    }

    #[test]
    fn parses_working_directory_reports() {
        let report = |host: &str, path: &str| {
            Some(WorkingDirectoryReport {
                host: host.to_owned(),
                path: PathBuf::from(path),
            })
        };
        let cases: [(&[u8], Option<WorkingDirectoryReport>); 9] = [
            (b"file://risi/home/me", report("risi", "/home/me")),
            (b"file://risi/a%20b/%C3%A6", report("risi", "/a b/æ")),
            (b"file://h%C3%B6st/tmp", report("höst", "/tmp")),
            (b"file://risi/", report("risi", "/")),
            (
                b"kitty-shell-cwd://My Mac/a%20b",
                report("My Mac", "/a%20b"),
            ),
            (b"file:///tmp", None),
            (b"file://risi", None),
            (b"/tmp", None),
            (b"http://risi/tmp", None),
        ];
        for (url, expected) in cases {
            assert_eq!(
                parse_working_directory_url(url),
                expected,
                "{}",
                String::from_utf8_lossy(url)
            );
        }
        assert_eq!(
            parse_working_directory_url(b"file://risi/%FF")
                .map(|report| report.path.into_os_string().into_vec()),
            Some(b"/\xFF".to_vec())
        );
    }

    #[test]
    fn reports_working_directories() {
        let (term, mut events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"\x1b]7;file://risi/tmp/a%20b\x07");
        term.terminal.vt_write(b"\x1b]7;/tmp\x07");
        term.terminal.vt_write(b"\x1b]7;\x07");
        assert_eq!(
            backend_events(&mut events),
            [
                "WorkingDirectory(Some(WorkingDirectoryReport { host: \"risi\", path: \"/tmp/a b\" }))",
                "WorkingDirectory(None)",
            ]
        );
    }

    #[test]
    fn reports_commands_from_prompt_marks() {
        let (term, mut events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"\x1b]133;A\x07$ \x1b]133;B\x07");
        term.terminal
            .vt_write(b"\x1b]133;C;cmdline_url=cargo%20test%0A--all\x07");
        term.terminal.vt_write(b"\x1b]133;D;101\x07\x1b]133;D\x07");
        term.terminal
            .vt_write(b"\x1b]133;C;cmdline_url=a%09b%20%20c\x07\x1b]133;C;cmdline_url=%0A%20\x07");
        assert_eq!(
            backend_events(&mut events),
            [
                "PromptStart",
                "CommandStart(\"cargo test --all\")",
                "CommandEnd(Some(101))",
                "CommandEnd(None)",
                "CommandStart(\"a b c\")",
                "CommandStart(\"\")",
            ]
        );
    }

    /// Runs `ls`, which prints two lines, as a shell with prompt marks would.
    fn write_ls_command(term: &mut Term) {
        term.terminal.vt_write(
            b"\x1b]133;A\x07$ \x1b]133;B\x07ls\r\n\x1b]133;C\x07a\r\nb\r\n\x1b]133;D;0\x07\
              \x1b]133;A\x07$ \x1b]133;B\x07",
        );
    }

    /// Runs `true`, which prints nothing, at the prompt `write_ls_command` left.
    fn write_true_command(term: &mut Term) {
        term.terminal
            .vt_write(b"true\r\n\x1b]133;C\x07\x1b]133;D;0\x07\x1b]133;A\x07$ \x1b]133;B\x07");
    }

    #[test]
    fn finds_command_output_by_prompt_marks() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        assert_eq!(last_command_output(&term), None);

        write_ls_command(&mut term);
        // On the 3-row screen "$ ls" is in history at line -1; "a" and "b" are lines 0 and 1.
        let output = Range::new(Point::new(0, 0), Point::new(1, 0));
        assert_eq!(last_command_output(&term), Some(output));
        assert_eq!(command_output_at(&term, Point::new(1, 0)), Some(output));
        set_selection(&mut term, Some(&Selection::simple_range(output)));
        assert_eq!(selection_text(&term).as_deref(), Some("a\nb"));
        assert_eq!(command_output_at(&term, Point::new(-1, 0)), None);
        assert_eq!(command_output_at(&term, Point::new(-1, 3)), None);

        // Lines: "$ ls" -2, "a" -1, "b" 0, "$ true" 1, "$ " 2.
        write_true_command(&mut term);
        let output = Range::new(Point::new(-1, 0), Point::new(0, 0));
        assert_eq!(last_command_output(&term), Some(output));
    }

    #[test]
    fn last_command_output_passes_over_prompts_without_output() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        write_ls_command(&mut term);
        // An empty command line, and Ctrl-C at the prompt: no command runs.
        term.terminal
            .vt_write(b"\r\n\x1b]133;A\x07$ \x1b]133;B\x07^C\r\n\x1b]133;A\x07$ \x1b]133;B\x07");
        // Lines: "$ ls" -3, "a" -2, "b" -1, "$ " 0, "$ ^C" 1, "$ " 2.
        let output = Range::new(Point::new(-2, 0), Point::new(-1, 0));
        assert_eq!(last_command_output(&term), Some(output));
    }

    #[test]
    fn finds_no_command_output_above_the_first_prompt() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal
            .vt_write(b"Welcome\r\n\x1b]133;A\x07$ \x1b]133;B\x07");
        assert_eq!(last_command_output(&term), None);
        assert_eq!(command_output_at(&term, Point::new(0, 0)), None);
        assert!(!anchor_command_output(&mut term, Point::new(0, 0)));
    }

    #[test]
    fn anchored_command_output_follows_scrolled_output() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        write_ls_command(&mut term);
        // "a" and "b" are lines 0 and 1.
        assert!(anchor_command_output(&mut term, Point::new(1, 0)));
        write_true_command(&mut term);
        // "a" and "b" are lines -1 and 0.
        assert_eq!(
            anchored_command_output(&mut term),
            Some(Range::new(Point::new(-1, 0), Point::new(0, 0)))
        );
        // The anchor is used once.
        assert_eq!(anchored_command_output(&mut term), None);

        assert!(!anchor_command_output(&mut term, Point::new(1, 0)));
        assert_eq!(anchored_command_output(&mut term), None);
    }

    #[test]
    fn finds_no_command_output_without_prompt_marks() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"$ ls\r\na\r\nb\r\n$ ");
        assert_eq!(last_command_output(&term), None);
        assert_eq!(command_output_at(&term, Point::new(0, 0)), None);
    }

    #[test]
    fn scrolls_to_prompts() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        write_ls_command(&mut term);
        write_true_command(&mut term);
        // Lines: "$ ls" -2, "a" -1, "b" 0, "$ true" 1, "$ " 2.
        scroll_to_prompt(&mut term, -1);
        assert_eq!(display_offset(&term), 2);
        scroll_to_prompt(&mut term, -1);
        assert_eq!(display_offset(&term), 2);
        scroll_to_prompt(&mut term, 1);
        assert_eq!(display_offset(&term), 0);
    }

    #[test]
    fn reports_the_theme_color_scheme() {
        let (term, mut events) = test_term(SettingsCursorShape::Block);
        let dark = theme::ThemeRegistry::new(Box::new(()))
            .get(theme::DEFAULT_DARK_THEME)
            .unwrap();
        let mut light = (*dark).clone();
        light.appearance = Appearance::Light;
        let light = Arc::new(light);
        let mut term = term.lock();
        set_theme(&mut term, &dark);
        term.terminal.vt_write(b"\x1b[?996n");
        // Changes are reported only once a program asks for them with mode 2031.
        set_theme(&mut term, &light);
        term.terminal.vt_write(b"\x1b[?2031h");
        set_theme(&mut term, &dark);
        assert_eq!(
            backend_events(&mut events),
            ["PtyWrite(\u{1b}[?997;1n)", "PtyWrite(\u{1b}[?997;1n)",]
        );
    }

    #[test]
    fn regex_search_finds_what_the_cells_show() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(
            "\r\n\r\nerror: one\r\n    indented error 22  \r\n\r\n\
             123456789漢 error\r\nab        cd\r\ncafe\u{301} Error\r\n\
             a\tb\r\nlast error\r\n\r\n"
                .as_bytes(),
        );
        for pattern in [
            "error",
            "Error",
            "r+",
            "^.",
            ".$",
            "[^ ]+",
            "漢",
            "é|e\u{301}",
            "b +c",
            "x*",
            r"\d+",
        ] {
            let search = Search::new(pattern).expect("valid regex");
            let SearchData::Regex(regex) = &search.search else {
                unreachable!()
            };
            let mut expected = Vec::new();
            let mut line = -(history_rows(&term) as i32);
            while line < screen_rows(&term) as i32 {
                let cells = super::line_text(&term, Point::new(line, 0));
                expected.extend(
                    regex
                        .find_iter(cells.text.trim_end_matches(' '))
                        .filter(|found| !found.is_empty())
                        .map(|found| cells.range(found.range())),
                );
                line = line_end(&term, Point::new(line, 0)).line + 1;
            }
            assert_eq!(expected.is_empty(), pattern == "x*", "{pattern}");
            assert_eq!(search_matches(&mut term, search), expected, "{pattern}");
        }
        assert!(Search::new("(").is_none());
    }

    #[test]
    fn vi_motions_match_alacritty() {
        use alacritty_terminal::{
            event::VoidListener,
            index::{Column, Line, Point as AlacPoint},
            term::{Config, Term as AlacTerm, test::TermSize},
            vi_mode::{ViModeCursor, ViMotion as AlacMotion},
            vte::ansi::Processor,
        };

        const COLUMNS: usize = 12;
        const ROWS: usize = 7;
        let output = "first (line [of] it)\r\n\r\n\r\n  indented {text that\r\nwraps} far beyond the row\r\n\
             漢字 wide 漢字漢字漢字\r\n12345678901漢 x\r\n<a>  b   \r\n\r\nend) of it\r\n   $";

        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal
            .resize(COLUMNS as u16, ROWS as u16, 1, 1)
            .unwrap();
        term.terminal.vt_write(output.as_bytes());
        let mut reference = AlacTerm::new(
            Config::default(),
            &TermSize::new(COLUMNS, ROWS),
            VoidListener,
        );
        Processor::<vte::ansi::StdSyncHandler>::new().advance(&mut reference, output.as_bytes());
        let history = history_rows(&term) as i32;
        assert!(history > 0);

        toggle_vi_mode(&mut term);
        for (motion, alacritty_motion) in [
            (ViMotion::Up, AlacMotion::Up),
            (ViMotion::Down, AlacMotion::Down),
            (ViMotion::Left, AlacMotion::Left),
            (ViMotion::Right, AlacMotion::Right),
            (ViMotion::First, AlacMotion::First),
            (ViMotion::Last, AlacMotion::Last),
            (ViMotion::FirstOccupied, AlacMotion::FirstOccupied),
            (ViMotion::High, AlacMotion::High),
            (ViMotion::Middle, AlacMotion::Middle),
            (ViMotion::Low, AlacMotion::Low),
            (ViMotion::WordLeft, AlacMotion::WordLeft),
            (ViMotion::WordRight, AlacMotion::WordRight),
            (ViMotion::WordRightEnd, AlacMotion::WordRightEnd),
            (ViMotion::Bracket, AlacMotion::Bracket),
            (ViMotion::ParagraphUp, AlacMotion::ParagraphUp),
            (ViMotion::ParagraphDown, AlacMotion::ParagraphDown),
        ] {
            for line in -history..ROWS as i32 {
                for column in 0..COLUMNS {
                    let start = AlacPoint::new(Line(line), Column(column));
                    reference.scroll_to_point(start);
                    let expected =
                        ViModeCursor::new(start).motion(&mut reference, alacritty_motion);

                    scroll_into_view(&mut term, Point::new(line, column));
                    term.vi_cursor = Some(anchor_cell(&term, Point::new(line, column)));
                    vi_motion(&mut term, motion);
                    let expected = Point::new(expected.point.line.0, expected.point.column.0);
                    assert_eq!(
                        vi_cursor(&term),
                        Some(expected),
                        "{motion:?} from {line}, {column}"
                    );
                    assert_eq!(
                        display_offset(&term),
                        reference.grid().display_offset(),
                        "scroll after {motion:?} from {line}, {column}"
                    );
                }
            }
        }
    }

    #[test]
    fn vi_mode_shows_its_own_cursor() {
        let (term, _events) = test_term(SettingsCursorShape::Bar);
        let mut term = term.lock();
        term.terminal.vt_write("one\r\n漢 $\x1b[?25l".as_bytes());
        let content = |term: &Term| make_content(term, &Content::default());
        assert_eq!(content(&term).cursor.shape, CursorShape::Hidden);

        toggle_vi_mode(&mut term);
        let shown = content(&term);
        assert!(shown.mode.contains(Modes::VI));
        assert_eq!(shown.cursor.shape, CursorShape::Bar);
        assert_eq!(shown.cursor.point, Point::new(1, 4));

        vi_goto_point(&mut term, Point::new(1, 1));
        let shown = content(&term);
        assert_eq!(shown.cursor.point, Point::new(1, 0));
        assert_eq!(shown.cursor_char, '漢');

        toggle_vi_mode(&mut term);
        let hidden = content(&term);
        assert!(!hidden.mode.contains(Modes::VI));
        assert_eq!(hidden.cursor.shape, CursorShape::Hidden);
    }

    #[test]
    fn the_vi_cursor_follows_scrolled_output() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"one\r\ntwo\r\nthree");
        toggle_vi_mode(&mut term);
        vi_goto_point(&mut term, Point::new(1, 2));
        term.terminal.vt_write(b"\r\nfour\r\nfive");
        assert_eq!(vi_cursor(&term), Some(Point::new(0, 2)), "stays in view");
        scroll_display(&mut term, Scroll::Delta(1));
        assert_eq!(vi_cursor(&term), Some(Point::new(-1, 2)));
        scroll_display(&mut term, Scroll::Bottom);

        // Another screen has none of its cells.
        term.terminal.vt_write(b"\x1b[?1049h");
        assert_eq!(vi_cursor(&term), Some(Point::new(0, 0)));
        vi_motion(&mut term, ViMotion::Down);
        assert_eq!(vi_cursor(&term), Some(Point::new(1, 0)));
    }

    #[test]
    fn vi_motions_extend_the_selection() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"one two\r\nsix ten");
        toggle_vi_mode(&mut term);
        vi_goto_point(&mut term, Point::new(0, 4));
        let start = Selection::new(
            SelectionType::Simple,
            Point::new(0, 4),
            SelectionSide::Right,
        );
        set_selection(&mut term, Some(&start));
        vi_motion(&mut term, ViMotion::Right);
        assert_eq!(
            selection_text(&term),
            None,
            "empty until a cell is included"
        );

        update_selection(&mut term, Point::new(0, 4), SelectionSide::Left);
        vi_motion(&mut term, ViMotion::Right);
        assert_eq!(selection_text(&term).as_deref(), Some("two"));
        vi_motion(&mut term, ViMotion::First);
        assert_eq!(selection_text(&term).as_deref(), Some("one t"));
        vi_motion(&mut term, ViMotion::Down);
        assert_eq!(selection_text(&term).as_deref(), Some("two\ns"));
    }

    #[test]
    fn scrolling_back_in_vi_mode_keeps_the_selections_first_cell() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal
            .vt_write(b"abcdef\r\nabcdef\r\nabcdef\r\nabcdef\r\nabcdef");
        toggle_vi_mode(&mut term);
        vi_goto_point(&mut term, Point::new(0, 2));
        let start = Selection::new(
            SelectionType::Simple,
            Point::new(0, 2),
            SelectionSide::Right,
        );
        set_selection(&mut term, Some(&start));
        // Sent ahead of each motion.
        update_selection(&mut term, Point::new(0, 2), SelectionSide::Left);
        vi_motion(&mut term, ViMotion::Right);
        assert_eq!(selection_text(&term).as_deref(), Some("cd"));

        scroll_display(&mut term, Scroll::Top);
        update_vi_cursor_for_scroll(&mut term, Scroll::Top);
        assert_eq!(
            update_selection_to_vi_cursor(&mut term),
            Some(Point::new(-2, 0))
        );
        assert_eq!(
            selection_text(&term).as_deref(),
            Some("abcdef\nabcdef\nabc")
        );
    }

    #[test]
    fn regex_search_stays_aligned_with_the_rows() {
        let found = |columns: u16, rows: u16, output: &str, resized: Option<u16>, pattern: &str| {
            let (term, _events) = test_term(SettingsCursorShape::Block);
            let mut term = term.lock();
            term.terminal.resize(columns, rows, 1, 1).unwrap();
            term.terminal.vt_write(output.as_bytes());
            if let Some(columns) = resized {
                term.terminal.resize(columns, rows, 1, 1).unwrap();
            }
            search_matches(&mut term, Search::new(pattern).unwrap())
                .into_iter()
                .map(|range| {
                    let text: String = (range.start().column..=range.end().column)
                        .filter_map(|column| {
                            cell_char(&term, Point::new(range.start().line, column))
                        })
                        .collect();
                    (range.start(), range.end(), text)
                })
                .collect::<Vec<_>>()
        };
        let hit = |line, first, last, text: &str| {
            vec![(
                Point::new(line, first),
                Point::new(line, last),
                text.to_owned(),
            )]
        };

        // A match on a combining mark alone, in the last column.
        assert_eq!(
            found(4, 3, "cafe\u{301}", None, r"\u{301}"),
            hit(0, 3, 3, "e")
        );
        // A blank row that wraps: before a wide character, erased, reflowed.
        assert_eq!(
            found(10, 4, "\x1b[10G漢\r\nerr", None, "err"),
            hit(2, 0, 2, "err")
        );
        assert_eq!(
            found(
                10,
                4,
                "0123456789ab\x1b[1;10H\x1b[1K\x1b[3;1Herr",
                None,
                "err"
            ),
            hit(2, 0, 2, "err")
        );
        assert_eq!(
            found(30, 5, "a\x1b[25Gb\r\nerr", Some(10), "err"),
            hit(3, 0, 2, "err")
        );
        // A wrapped row with a trailing blank, then a rewritten row.
        assert_eq!(
            found(10, 2, "\r\n012345678 x\r\n\x1b[H\x1b[2Jan err", None, "err"),
            hit(0, 3, 5, "err")
        );
        // A continued row whose start was erased, below a short row.
        assert_eq!(
            found(
                10,
                4,
                "0123456789ab err\x1b[2;2H\x1b[1J\x1b[1;1Hhi",
                None,
                "err"
            ),
            hit(1, 3, 5, "err")
        );
    }

    #[test]
    fn double_clicking_a_bracket_selects_to_its_partner() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal.vt_write(b"f(a(b)\r\nc) d)");
        let mut select_at = |point| {
            select(&mut term, SelectionType::Semantic, point, point);
            selection_text(&term)
        };
        assert_eq!(select_at(Point::new(0, 1)).as_deref(), Some("(a(b)\nc)"));
        assert_eq!(select_at(Point::new(1, 1)).as_deref(), Some("(a(b)\nc)"));
        assert_eq!(select_at(Point::new(0, 3)).as_deref(), Some("(b)"));
        assert_eq!(select_at(Point::new(0, 4)).as_deref(), Some("b"));
    }

    #[test]
    fn clipboard_writes_name_their_target() {
        let (term, mut events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        for target in ["", "c", "p", "s"] {
            term.terminal
                .vt_write(format!("\x1b]52;{target};aGk=\x1b\\").as_bytes());
        }
        assert_eq!(
            backend_events(&mut events),
            [
                "ClipboardStore(hi)",
                "ClipboardStore(hi)",
                "PrimaryStore(hi)",
                "PrimaryStore(hi)"
            ]
        );
    }

    #[test]
    fn search_finds_text_in_compressed_scrollback() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        apply_config(&term, &pty_term_config(10_000, SettingsCursorShape::Block));
        let mut term = term.lock();
        for line in 0..5_000 {
            term.terminal
                .vt_write(format!("line {line}\r\n").as_bytes());
        }
        let needle = || Search::literal("line 1234").expect("literal search");
        let before = search_matches(&mut term, needle());
        assert_eq!(before.len(), 1);
        while term
            .terminal
            .compress(CompressionMode::Incremental)
            .unwrap()
            == CompressionResult::Pending
        {}
        assert_eq!(search_matches(&mut term, needle()), before);
    }

    #[test]
    fn search_finds_literal_text_in_scrollback_from_oldest_to_newest() {
        let (term, _events) = test_term(SettingsCursorShape::Block);
        let mut term = term.lock();
        term.terminal
            .vt_write(b"Foo one\r\nf.o\r\nfoo two\r\nbaz\r\nqux");
        let found = |term: &mut Term, needle| {
            search_matches(term, Search::literal(needle).expect("literal search"))
        };
        assert_eq!(
            found(&mut term, "foo"),
            vec![
                Range::new(Point::new(-2, 0), Point::new(-2, 2)),
                Range::new(Point::new(0, 0), Point::new(0, 2)),
            ]
        );
        assert_eq!(
            found(&mut term, "f.o"),
            vec![Range::new(Point::new(-1, 0), Point::new(-1, 2))]
        );
    }
}
