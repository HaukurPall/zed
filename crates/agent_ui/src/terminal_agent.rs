//! Terminal threads that resume the conversation last shown in each terminal.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, Result};
use collections::HashMap;
use db::kvp::KeyValueStore;
use fs::{Fs, RemoveOptions};
use futures::{StreamExt as _, channel::oneshot};
use fuzzy::{StringMatch, StringMatchCandidate};
use gpui::{
    App, AppContext as _, Context, DismissEvent, Entity, EventEmitter, FocusHandle, Focusable,
    Global, Subscription, Task, WeakEntity, Window, rems,
};
use picker::{Picker, PickerDelegate};
use project::Project;
use serde::{Deserialize, Serialize};
use ui::{HighlightedLabel, ListItem, ListItemSpacing, prelude::*};
use util::{ResultExt as _, paths::PathExt as _, shell::ShellKind};
use uuid::Uuid;
use workspace::{DismissDecision, ModalView, Workspace, WorkspaceId};

use crate::TerminalId;

#[cfg(unix)]
pub(crate) mod subagents;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubagentCounts {
    pub active: usize,
    pub waiting_for_approval: usize,
}

// Keep the original data readable by older builds.
const LEGACY_STATE_KEY: &str = "agent_panel__claude_code_threads";
const STATE_KEY: &str = "agent_panel__terminal_agents";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TerminalAgent {
    ClaudeCode,
    Codex,
}

impl TerminalAgent {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::Codex => "Codex",
        }
    }

    // A separate "codex fork" terminal drops any additional writable folders.
    pub fn can_fork_in_terminal(self, project: &Project, cx: &App) -> bool {
        self == Self::ClaudeCode
            || project
                .visible_worktrees(cx)
                .filter(|tree| tree.read(cx).root_dir().is_some())
                .nth(1)
                .is_none()
    }

    pub(crate) fn icon(self) -> IconName {
        match self {
            Self::ClaudeCode => IconName::AiClaude,
            Self::Codex => IconName::AiOpenAi,
        }
    }
}

// The original store used bare UUIDs and booleans for Claude Code.
#[derive(Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum Session {
    ClaudeCode(Uuid),
    Codex {
        thread_id: Option<String>,
        root_id: Option<Uuid>,
        #[serde(rename = "named")]
        has_history: bool,
        // A sidebar fork can happen before the terminal is restored.
        home: Option<PathBuf>,
    },
}

impl Session {
    fn agent(&self) -> TerminalAgent {
        match self {
            Self::ClaudeCode(_) => TerminalAgent::ClaudeCode,
            Self::Codex { .. } => TerminalAgent::Codex,
        }
    }
}

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
#[serde(untagged)]
enum LastCreated {
    Agent(TerminalAgent),
    Legacy(bool),
    #[default]
    Shell,
}

impl LastCreated {
    fn agent(self) -> Option<TerminalAgent> {
        match self {
            Self::Agent(agent) => Some(agent),
            Self::Legacy(true) => Some(TerminalAgent::ClaudeCode),
            Self::Legacy(false) | Self::Shell => None,
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct State {
    sessions: HashMap<String, Session>,
    // Claude Code only saves a fork with its first message.
    fork_sources: HashMap<String, Uuid>,
    last_created_by_workspace: HashMap<i64, LastCreated>,
    last_created: LastCreated,
}

#[derive(Default)]
struct TerminalAgentThreads {
    state: State,
    pending_write: Option<Task<()>>,
}

impl Global for TerminalAgentThreads {}

pub(crate) fn init(cx: &mut App) {
    let store = KeyValueStore::global(cx);
    let state = store
        .read_kvp(STATE_KEY)
        .log_err()
        .flatten()
        .or_else(|| store.read_kvp(LEGACY_STATE_KEY).log_err().flatten())
        .and_then(|json| serde_json::from_str::<State>(&json).log_err())
        .unwrap_or_default();
    cx.set_global(TerminalAgentThreads {
        state,
        pending_write: None,
    });
}

fn update_state(cx: &mut App, update: impl FnOnce(&mut State)) {
    let threads = cx.default_global::<TerminalAgentThreads>();
    update(&mut threads.state);
    let Some(json) = serde_json::to_string(&threads.state).log_err() else {
        return;
    };
    let previous_write = threads.pending_write.take();
    let kvp = KeyValueStore::global(cx);
    let write = cx.background_spawn(async move {
        // Writes land in the order the state changed.
        if let Some(previous_write) = previous_write {
            previous_write.await;
        }
        kvp.write_kvp(STATE_KEY.to_string(), json).await.log_err();
    });
    cx.default_global::<TerminalAgentThreads>().pending_write = Some(write);
}

fn session(terminal_id: TerminalId, cx: &App) -> Option<&Session> {
    cx.try_global::<TerminalAgentThreads>()?
        .state
        .sessions
        .get(&terminal_id.to_key_string())
}

pub(crate) fn codex_root(terminal_id: TerminalId, cx: &App) -> Option<Uuid> {
    match session(terminal_id, cx)? {
        Session::Codex { root_id, .. } => *root_id,
        Session::ClaudeCode(_) => None,
    }
}

pub fn agent(terminal_id: TerminalId, cx: &App) -> Option<TerminalAgent> {
    session(terminal_id, cx).map(Session::agent)
}

#[cfg(test)]
pub(crate) fn session_id(terminal_id: TerminalId, cx: &App) -> Option<Uuid> {
    match session(terminal_id, cx)? {
        Session::ClaudeCode(id) => Some(*id),
        Session::Codex { .. } => None,
    }
}

pub fn terminal_thread_icon(terminal_id: TerminalId, cx: &App) -> IconName {
    agent(terminal_id, cx).map_or(IconName::Terminal, TerminalAgent::icon)
}

/// What Claude Code puts in front of its terminal title while it waits for
/// input.
const IDLE_TITLE_SYMBOL: &str = "✳";

/// Whether the thread's icon should be shown rather than `symbol`, which its
/// terminal title starts with: Claude Code's idle symbol says no more than
/// its logo.
pub fn icon_stands_for_title_symbol(terminal_id: TerminalId, symbol: &str, cx: &App) -> bool {
    symbol == IDLE_TITLE_SYMBOL && agent(terminal_id, cx) == Some(TerminalAgent::ClaudeCode)
}

pub(crate) fn register(
    terminal_id: TerminalId,
    agent: TerminalAgent,
    fork_source: Option<Uuid>,
    cx: &mut App,
) {
    update_state(cx, |state| {
        let key = terminal_id.to_key_string();
        if let Some(fork_source) = fork_source {
            state.fork_sources.insert(key.clone(), fork_source);
        }
        let session = match agent {
            TerminalAgent::ClaudeCode => Session::ClaudeCode(Uuid::new_v4()),
            TerminalAgent::Codex => Session::Codex {
                thread_id: None,
                root_id: None,
                has_history: false,
                home: None,
            },
        };
        state.sessions.insert(key, session);
    });
}

pub(crate) fn forget(terminal_id: TerminalId, cx: &mut App) {
    let Some(agent) = agent(terminal_id, cx) else {
        return;
    };
    update_state(cx, |state| {
        let key = terminal_id.to_key_string();
        state.sessions.remove(&key);
        state.fork_sources.remove(&key);
    });
    if agent != TerminalAgent::ClaudeCode {
        return;
    }
    let fs = <dyn Fs>::global(cx);
    cx.background_spawn(async move {
        for file in [
            hook_settings_file(terminal_id),
            session_report_file(terminal_id),
        ] {
            let options = RemoveOptions {
                ignore_if_not_exists: true,
                ..Default::default()
            };
            fs.remove_file(&file, options).await.log_err();
        }
    })
    .detach();
}

pub(crate) fn last_created_in_workspace(
    workspace_id: WorkspaceId,
    cx: &App,
) -> Option<TerminalAgent> {
    cx.try_global::<TerminalAgentThreads>()?
        .state
        .last_created_by_workspace
        .get(&i64::from(workspace_id))?
        .agent()
}

pub(crate) fn last_created_anywhere(cx: &App) -> Option<TerminalAgent> {
    cx.try_global::<TerminalAgentThreads>()?
        .state
        .last_created
        .agent()
}

pub(crate) fn set_last_created(
    workspace_id: Option<WorkspaceId>,
    agent: Option<TerminalAgent>,
    cx: &mut App,
) {
    if last_created_anywhere(cx) == agent
        && workspace_id.is_none_or(|id| last_created_in_workspace(id, cx) == agent)
    {
        return;
    }
    update_state(cx, |state| {
        state.last_created = agent.map_or(LastCreated::Shell, LastCreated::Agent);
        if let Some(id) = workspace_id {
            state
                .last_created_by_workspace
                .insert(id.into(), state.last_created);
        }
    });
}

/// The project's folders, starting with the one the active file is in.
pub(crate) fn folders(project: &Project, cx: &App) -> Vec<PathBuf> {
    let active_folder = project.active_project_directory(cx);
    let mut folders: Vec<PathBuf> = project
        .visible_worktrees(cx)
        .filter_map(|worktree| worktree.read(cx).root_dir())
        .map(|folder| folder.to_path_buf())
        .collect();
    if let Some(active_index) = active_folder.and_then(|active_folder| {
        folders
            .iter()
            .position(|folder| folder.as_path() == active_folder.as_ref())
    }) {
        let active_folder = folders.remove(active_index);
        folders.insert(0, active_folder);
    }
    folders
}

/// Asks which of `folders` to use. `None` when the picker is dismissed.
pub(crate) fn pick_folder(
    agent: TerminalAgent,
    folders: Vec<PathBuf>,
    workspace: WeakEntity<Workspace>,
    window: &mut Window,
    cx: &mut App,
) -> Task<Option<PathBuf>> {
    window.spawn(cx, async move |cx| {
        let (picked_tx, picked_rx) = oneshot::channel();
        workspace
            .update_in(cx, |workspace, window, cx| {
                workspace.toggle_modal(window, cx, |window, cx| {
                    FolderPicker::new(agent, folders, picked_tx, window, cx)
                })
            })
            .log_err()?;
        picked_rx.await.ok()
    })
}

pub(crate) struct FolderPicker {
    picker: Entity<Picker<FolderPickerDelegate>>,
    _subscription: Subscription,
}

impl FolderPicker {
    fn new(
        agent: TerminalAgent,
        folders: Vec<PathBuf>,
        picked: oneshot::Sender<PathBuf>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let delegate = FolderPickerDelegate {
            agent,
            labels: folders
                .iter()
                .map(|folder| folder.compact().to_string_lossy().into_owned())
                .collect(),
            folders,
            matches: Vec::new(),
            selected_index: 0,
            picked: Some(picked),
        };
        let picker = cx.new(|cx| {
            Picker::uniform_list(delegate, window, cx)
                .initial_width(rems(34.))
                // Its answer is only waited for once.
                .reopenable(false, cx)
        });
        let _subscription = cx.subscribe(&picker, |_, _, _, cx| cx.emit(DismissEvent));
        Self {
            picker,
            _subscription,
        }
    }
}

impl ModalView for FolderPicker {
    fn on_before_dismiss(
        &mut self,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> DismissDecision {
        // Whoever waits for the folder learns of the dismissal now: the
        // picker itself can outlive it.
        self.picker
            .update(cx, |picker, _| picker.delegate.picked = None);
        DismissDecision::Dismiss(true)
    }
}
impl EventEmitter<DismissEvent> for FolderPicker {}

impl Focusable for FolderPicker {
    fn focus_handle(&self, cx: &App) -> FocusHandle {
        self.picker.focus_handle(cx)
    }
}

impl Render for FolderPicker {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        v_flex()
            .child(self.picker.clone())
            .on_mouse_down_out(cx.listener(|this, _, window, cx| {
                this.picker.update(cx, |picker, cx| {
                    picker.cancel(&Default::default(), window, cx);
                })
            }))
    }
}

struct FolderPickerDelegate {
    agent: TerminalAgent,
    folders: Vec<PathBuf>,
    /// What each of `folders` is listed and matched as.
    labels: Vec<String>,
    matches: Vec<StringMatch>,
    selected_index: usize,
    picked: Option<oneshot::Sender<PathBuf>>,
}

impl PickerDelegate for FolderPickerDelegate {
    type ListItem = ListItem;

    fn name() -> &'static str {
        "terminal agent folder picker"
    }

    fn placeholder_text(&self, _window: &mut Window, _cx: &mut App) -> Arc<str> {
        match self.agent {
            TerminalAgent::ClaudeCode => format!("Start {} in…", self.agent.label()).into(),
            TerminalAgent::Codex => "Start Codex in… (all workspace folders writable)".into(),
        }
    }

    fn match_count(&self) -> usize {
        self.matches.len()
    }

    fn selected_index(&self) -> usize {
        self.selected_index
    }

    fn set_selected_index(
        &mut self,
        index: usize,
        _window: &mut Window,
        _cx: &mut Context<Picker<Self>>,
    ) {
        self.selected_index = index;
    }

    fn update_matches(
        &mut self,
        query: String,
        window: &mut Window,
        cx: &mut Context<Picker<Self>>,
    ) -> Task<()> {
        let candidates: Vec<StringMatchCandidate> = self
            .labels
            .iter()
            .enumerate()
            .map(|(index, label)| StringMatchCandidate::new(index, label))
            .collect();
        cx.spawn_in(window, async move |picker, cx| {
            let matches = if query.is_empty() {
                candidates
                    .into_iter()
                    .map(|candidate| StringMatch {
                        candidate_id: candidate.id,
                        string: candidate.string,
                        positions: Vec::new(),
                        score: 0.0,
                    })
                    .collect()
            } else {
                fuzzy::match_strings(
                    &candidates,
                    &query,
                    true,
                    true,
                    candidates.len(),
                    &Default::default(),
                    cx.background_executor().clone(),
                )
                .await
            };
            picker
                .update(cx, |picker, _| {
                    picker.delegate.matches = matches;
                    picker.delegate.selected_index = 0;
                })
                .log_err();
        })
    }

    fn confirm(&mut self, _secondary: bool, _window: &mut Window, cx: &mut Context<Picker<Self>>) {
        let Some(folder) = self
            .matches
            .get(self.selected_index)
            .and_then(|folder_match| self.folders.get(folder_match.candidate_id))
        else {
            return;
        };
        if let Some(picked) = self.picked.take() {
            // The receiver is only gone when nothing waits for the folder.
            picked.send(folder.clone()).ok();
        }
        cx.emit(DismissEvent);
    }

    fn dismissed(&mut self, _window: &mut Window, cx: &mut Context<Picker<Self>>) {
        cx.emit(DismissEvent);
    }

    fn render_match(
        &self,
        index: usize,
        selected: bool,
        _window: &mut Window,
        _cx: &mut Context<Picker<Self>>,
    ) -> Option<Self::ListItem> {
        let folder_match = self.matches.get(index)?;
        Some(
            ListItem::new(("terminal-agent-folder", index))
                .inset(true)
                .spacing(ListItemSpacing::Sparse)
                .toggle_state(selected)
                .child(HighlightedLabel::new(
                    folder_match.string.clone(),
                    folder_match.positions.clone(),
                )),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Conversation {
    New,
    Saved(Uuid),
    CopyOf(Uuid),
}

enum Program {
    ClaudeCode {
        session_id: Uuid,
        settings_file: PathBuf,
    },
    Codex,
}

pub(crate) struct Launch {
    program: Program,
    conversation: Conversation,
    additional_directories: Vec<PathBuf>,
}

impl Launch {
    #[cfg(test)]
    pub(crate) fn claude_code(
        session_id: Uuid,
        conversation: Conversation,
        additional_directories: &[&str],
        settings_file: impl Into<PathBuf>,
    ) -> Self {
        Self {
            program: Program::ClaudeCode {
                session_id,
                settings_file: settings_file.into(),
            },
            conversation,
            additional_directories: additional_directories.iter().map(PathBuf::from).collect(),
        }
    }

    pub(crate) fn command(&self, shell_kind: ShellKind) -> Result<String> {
        let separator = shell_kind.sequential_and_commands_separator();
        // A leading space keeps the launch out of fish's history.
        let mut command = match &self.program {
            Program::ClaudeCode {
                session_id,
                settings_file,
            } => {
                let session = match self.conversation {
                    Conversation::New => format!("--session-id {session_id}"),
                    Conversation::Saved(id) => format!("--resume {id}"),
                    Conversation::CopyOf(source) => {
                        format!("--resume {source} --fork-session --session-id {session_id}")
                    }
                };
                let mut command = format!(
                    " claude {session} --settings {}",
                    quote(settings_file, shell_kind)?
                );
                if !self.additional_directories.is_empty() {
                    command.push_str(" --add-dir");
                }
                for directory in &self.additional_directories {
                    command.push(' ');
                    command.push_str(&quote(directory, shell_kind)?);
                }
                command
            }
            Program::Codex => {
                // Keep the daemon's status JSON out of the terminal, but show errors.
                let redirect = match shell_kind {
                    ShellKind::Fish | ShellKind::Posix => " >/dev/null",
                    _ => "",
                };
                let mut command =
                    format!(" codex app-server daemon start{redirect} {separator} codex");
                if self.conversation == Conversation::New && !self.additional_directories.is_empty()
                {
                    // --remote rejects --add-dir. Use daemon discovery and the user's
                    // terminal_title here, since -c overrides disable discovery.
                    for directory in &self.additional_directories {
                        command.push_str(" --add-dir ");
                        command.push_str(&quote(directory, shell_kind)?);
                    }
                } else {
                    let title = shell_kind
                        .try_quote(r#"tui.terminal_title=["app-name","thread-id","thread-name"]"#)
                        .context("Cannot quote the Codex title setting for this shell")?;
                    command.push_str(&format!(" --remote unix:// -c {title}"));
                    // OSC 7501 doesn't signal a question while the agent keeps working.
                    if terminal::SUPPORTS_PROGRAM_STATUS {
                        let alerts = shell_kind
                            .try_quote(r#"tui.notifications=["async-question"]"#)
                            .context(
                                "Cannot quote the Codex notification setting for this shell",
                            )?;
                        command.push_str(&format!(" -c {alerts} -c tui.notification_method=bel"));
                    }
                    match self.conversation {
                        Conversation::New => {}
                        Conversation::Saved(id) => command.push_str(&format!(" resume {id}")),
                        Conversation::CopyOf(id) => command.push_str(&format!(" fork {id}")),
                    }
                }
                command
            }
        };
        // Leave a shell open on failure so the error can be read.
        if separator == "&&" {
            command.push_str(" && exit");
        }
        Ok(command)
    }
}

pub(crate) fn launch(
    terminal_id: TerminalId,
    working_directory: Option<&Path>,
    project: &Project,
    cx: &App,
) -> Option<Task<Result<Launch>>> {
    let thread_session = ThreadSession::new(terminal_id, cx)?;
    let mut additional_directories = folders(project, cx);
    if thread_session.session.agent() == TerminalAgent::Codex
        && (additional_directories.len() < 2
            || !additional_directories
                .iter()
                .any(|folder| Some(folder.as_path()) == working_directory))
    {
        additional_directories.clear();
    }
    additional_directories.retain(|folder| Some(folder.as_path()) != working_directory);
    let fs = project.fs().clone();
    Some(cx.background_spawn(async move {
        let (program, conversation) = thread_session.current(fs.clone()).await?;
        if let Program::ClaudeCode { settings_file, .. } = &program {
            fs.create_dir(&thread_files_directory()).await?;
            fs.atomic_write(
                settings_file.clone(),
                hook_settings(&session_report_file(terminal_id))?,
            )
            .await?;
        }
        Ok(Launch {
            program,
            conversation,
            additional_directories,
        })
    }))
}

pub(crate) fn fork_source(
    terminal_id: TerminalId,
    project: &Project,
    cx: &App,
) -> Option<Task<Result<Option<Uuid>>>> {
    let thread_session = ThreadSession::new(terminal_id, cx)?;
    let fs = project.fs().clone();
    Some(cx.background_spawn(async move {
        let (_, conversation) = thread_session.current(fs).await?;
        Ok(match conversation {
            Conversation::New => None,
            Conversation::Saved(id) | Conversation::CopyOf(id) => Some(id),
        })
    }))
}

struct ThreadSession {
    terminal_id: TerminalId,
    session: Session,
    fork_source: Option<Uuid>,
}

impl ThreadSession {
    fn new(terminal_id: TerminalId, cx: &App) -> Option<Self> {
        let state = &cx.try_global::<TerminalAgentThreads>()?.state;
        let key = terminal_id.to_key_string();
        Some(Self {
            terminal_id,
            session: state.sessions.get(&key)?.clone(),
            fork_source: state.fork_sources.get(&key).copied(),
        })
    }

    async fn current(&self, fs: Arc<dyn Fs>) -> Result<(Program, Conversation)> {
        match &self.session {
            Session::ClaudeCode(first_id) => {
                let session_id = reported_session_id(fs.as_ref(), self.terminal_id)
                    .await?
                    .unwrap_or(*first_id);
                let conversation = if has_transcript(fs, session_id).await? {
                    Conversation::Saved(session_id)
                } else if let Some(source) = self.fork_source
                    && session_id == *first_id
                {
                    Conversation::CopyOf(source)
                } else {
                    Conversation::New
                };
                Ok((
                    Program::ClaudeCode {
                        session_id,
                        settings_file: hook_settings_file(self.terminal_id),
                    },
                    conversation,
                ))
            }
            Session::Codex {
                thread_id,
                root_id,
                has_history,
                home,
            } => {
                let conversation = if let Some(id) = root_id {
                    Conversation::Saved(*id)
                } else if let Some(prefix) = thread_id {
                    let home = home
                        .clone()
                        .unwrap_or_else(|| paths::home_dir().join(".codex"));
                    let found = codex_conversation(&home.join("state_5.sqlite"), prefix).await?;
                    anyhow::ensure!(
                        !*has_history || found != Conversation::New,
                        "No saved Codex thread matching {prefix} in {}",
                        home.display()
                    );
                    found
                } else if *has_history {
                    anyhow::bail!(
                        "Codex did not report a thread ID. Run codex resume and use /title app-name thread-id thread-name to restore tracking."
                    );
                } else if let Some(source) = self.fork_source {
                    Conversation::CopyOf(source)
                } else {
                    Conversation::New
                };
                Ok((Program::Codex, conversation))
            }
        }
    }
}

// The Codex title follows /new, /resume and /fork. Version 0.179 shortens
// thread-id to 29 characters plus "...", even with space to spare.
fn valid_codex_id(id: &str) -> bool {
    matches!(id.len(), 29 | 36)
        && id.bytes().enumerate().all(|(index, byte)| {
            if matches!(index, 8 | 13 | 18 | 23) {
                byte == b'-'
            } else {
                byte.is_ascii_hexdigit()
            }
        })
}

pub(crate) fn codex_title(title: &str) -> Option<(&str, Option<&str>)> {
    let suffix = title.strip_prefix("codex | ")?;
    let (id, name) = match suffix.split_once(" | ") {
        Some((id, name)) => (id, Some(name)),
        None => (suffix, None),
    };
    let prefix = match id.len() {
        32 => id.strip_suffix("...")?,
        36 => id,
        _ => return None,
    };
    valid_codex_id(prefix).then_some((prefix, name))
}

pub(crate) fn record_codex_title(
    terminal_id: TerminalId,
    title: &str,
    home: Option<PathBuf>,
    cx: &mut App,
) {
    let Some((prefix, name)) = codex_title(title) else {
        return;
    };
    let Some(Session::Codex {
        thread_id,
        root_id,
        has_history,
        home: previous_home,
    }) = session(terminal_id, cx)
    else {
        return;
    };
    let home = home.or_else(|| std::env::var_os("CODEX_HOME").map(PathBuf::from));
    let changed = thread_id.as_deref() != Some(prefix) || *previous_home != home;
    if changed || (name.is_some() && !has_history) {
        let root_id = if changed { None } else { *root_id };
        let has_history = name.is_some() || (thread_id.is_none() && *has_history);
        update_state(cx, |state| {
            let key = terminal_id.to_key_string();
            state.fork_sources.remove(&key);
            state.sessions.insert(
                key,
                Session::Codex {
                    thread_id: Some(prefix.to_owned()),
                    root_id,
                    has_history,
                    home,
                },
            );
        });
    }
}

// New chats can report their title before Codex saves them. Retry on program
// status changes until the first successful lookup, never on terminal output.
pub(crate) fn resolve_codex_session(
    terminal_id: TerminalId,
    active: bool,
    cx: &mut App,
) -> Option<Task<Result<()>>> {
    let Session::Codex {
        thread_id,
        home,
        root_id: None,
        has_history,
    } = session(terminal_id, cx)?
    else {
        return None;
    };
    let prefix = thread_id.clone();
    let home = home.clone();
    if active && !has_history {
        update_state(cx, |state| {
            if let Some(Session::Codex { has_history, .. }) =
                state.sessions.get_mut(&terminal_id.to_key_string())
            {
                *has_history = true;
            }
        });
    }
    let prefix = prefix?;
    let database = home
        .clone()
        .unwrap_or_else(|| paths::home_dir().join(".codex"))
        .join("state_5.sqlite");
    let lookup = cx.background_spawn(async move {
        let result = codex_conversation(&database, &prefix).await?;
        anyhow::Ok((prefix, result))
    });
    Some(cx.spawn(async move |cx| {
        let (prefix, result) = lookup.await?;
        if let Conversation::Saved(id) = result {
            cx.update(|cx| {
                // A slow lookup may finish after /new, /resume or closing the row.
                if matches!(session(terminal_id, cx),
                    Some(Session::Codex { thread_id: Some(current), home: current_home, root_id: None, .. })
                        if current == &prefix && *current_home == home)
                {
                    update_state(cx, |state| {
                        if let Some(Session::Codex { root_id, .. }) = state.sessions.get_mut(&terminal_id.to_key_string()) {
                            *root_id = Some(id);
                        }
                    });
                }
            });
        }
        Ok(())
    }))
}

// A selected subagent changes the title too. Follow its spawn edges back
// to the top-level thread. An ordinary fork has no such edge.
async fn codex_conversation(database: &Path, prefix: &str) -> Result<Conversation> {
    anyhow::ensure!(valid_codex_id(prefix), "Invalid Codex thread identifier");
    let query = format!(
        "WITH RECURSIVE matches(id) AS (
            SELECT id FROM threads WHERE id GLOB '{prefix}*' LIMIT 2
         ), lineage(source, id) AS (
            SELECT id, id FROM matches
            UNION
            SELECT lineage.source, edge.parent_thread_id
            FROM lineage JOIN thread_spawn_edges AS edge ON edge.child_thread_id = lineage.id
         )
         SELECT id FROM lineage
         WHERE NOT EXISTS (SELECT 1 FROM thread_spawn_edges WHERE child_thread_id = lineage.id)"
    );
    let output = util::command::new_command("sqlite3")
        .args(["-noinit", "-readonly"])
        .arg(database)
        .arg(query)
        .output()
        .await
        .context("Looking up Codex thread with sqlite3")?;
    anyhow::ensure!(
        output.status.success(),
        "Could not read Codex thread metadata: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    let result = std::str::from_utf8(&output.stdout)?;
    let mut ids = result.lines();
    let Some(id) = ids.next() else {
        // A fresh chat may have a title ID before it has a saved row.
        return Ok(Conversation::New);
    };
    anyhow::ensure!(
        ids.next().is_none(),
        "Ambiguous Codex thread identifier {prefix}"
    );
    Ok(Conversation::Saved(Uuid::parse_str(id)?))
}

fn quote(path: &Path, shell_kind: ShellKind) -> Result<String> {
    let path = path
        .to_str()
        .with_context(|| format!("{path:?} is not valid UTF-8"))?;
    let quoted = shell_kind
        .try_quote(path)
        .with_context(|| format!("{path:?} cannot be quoted for the shell"))?;
    Ok(quoted.into_owned())
}

fn thread_files_directory() -> PathBuf {
    paths::data_dir().join("claude_code_threads")
}

/// The settings file a thread's Claude Code is started with.
pub(crate) fn hook_settings_file(terminal_id: TerminalId) -> PathBuf {
    thread_files_directory().join(format!("{}.settings.json", terminal_id.to_key_string()))
}

/// Where a thread's Claude Code reports the session it is in.
pub(crate) fn session_report_file(terminal_id: TerminalId) -> PathBuf {
    thread_files_directory().join(format!("{}.session.json", terminal_id.to_key_string()))
}

/// Hooks have no terminal to write to; Claude Code writes `terminalSequence` to
/// its own.
const RING_BELL_COMMAND: &str = r#"printf '%s' '{"terminalSequence":"\u0007"}'"#;

/// The notifications that ring the terminal's bell. Types are left out rather
/// than listed, so that one Claude Code adds rings until it is added here.
///
/// - `idle_prompt` comes a minute after a turn has ended, which the `Stop` hook
///   has rung for.
/// - `permission_prompt`, also sent for multiple-choice questions, and the
///   `elicitation_` dialogs of MCP servers come once the user has not typed for
///   six seconds. Claude Code reports itself as blocked as soon as it shows one.
/// - The other `elicitation_` types follow from what the user just did.
const RINGING_NOTIFICATIONS: &str = "^(?!idle_prompt$|permission_prompt$|elicitation_)";

/// Settings that make Claude Code report its session, and mark the thread once
/// for each thing that may need the user. A second mark for the same thing
/// would come back after the user has looked at the thread and moved on.
///
/// Claude Code's status reports (OSC 7501) already mark the thread when Claude
/// Code is done, blocked or stopped by an error, so the hooks only ring for
/// what those miss. Without the reports, what is left out here goes unnoticed:
/// Claude Code only sends them to a terminal that supports them, as the ghostty
/// backend does, and not with `CLAUDE_CODE_DISABLE_TERMINAL_TITLE` set. What it
/// reports, and when, is as of version 2.1.351.
fn hook_settings(session_report_file: &Path) -> Result<String> {
    // Claude Code runs hook commands with `sh -c`; Windows is untested.
    let report = quote(session_report_file, ShellKind::Posix)?;
    let unfinished_report = quote(
        &session_report_file.with_extension("json.part"),
        ShellKind::Posix,
    )?;
    // Prints nothing: Claude Code would add it to the conversation.
    //
    // Background sessions run these hooks too, and have `CLAUDE_JOB_DIR` set.
    // They are skipped: the copy `/fork` makes starts as "fork", just like the
    // session `/branch` moves to, but the thread stays where it is. This also
    // skips a session the user sends to the background and attaches to again.
    let report_session = format!(
        "[ -n \"$CLAUDE_JOB_DIR\" ] || \
         {{ cat > {unfinished_report} && mv {unfinished_report} {report}; }}"
    );
    Ok(serde_json::json!({
        // Claude Code's own alerts can't be turned off one by one. The
        // `Notification` hook runs without them, and rings for the rest.
        "preferredNotifChannel": "notifications_disabled",
        "hooks": {
            "SessionStart": [{
                // Not "compact", which stays in the same session.
                "matcher": "startup|resume|clear|fork",
                "hooks": [{ "type": "command", "command": report_session }],
            }],
            // Claude Code reports itself as done only once its background work
            // has ended too, which can be long after the turn.
            //
            // A turn that an API error ends runs `StopFailure` instead. That
            // has no hook: the error is reported right away, also while
            // background work is running.
            "Stop": [{
                "hooks": [{ "type": "command", "command": RING_BELL_COMMAND }],
            }],
            "Notification": [{
                "matcher": RINGING_NOTIFICATIONS,
                "hooks": [{ "type": "command", "command": RING_BELL_COMMAND }],
            }],
        },
    })
    .to_string())
}

/// What Claude Code passes to a `SessionStart` hook, as far as it is used.
#[derive(Deserialize)]
struct SessionReport {
    session_id: Uuid,
}

/// The session the thread's Claude Code was in last, once it has reported one.
async fn reported_session_id(fs: &dyn Fs, terminal_id: TerminalId) -> Result<Option<Uuid>> {
    let session_report_file = session_report_file(terminal_id);
    if !fs.is_file(&session_report_file).await {
        return Ok(None);
    }
    let report = fs.load(&session_report_file).await?;
    let report: SessionReport = serde_json::from_str(&report)
        .with_context(|| format!("reading Claude Code's session from {session_report_file:?}"))?;
    Ok(Some(report.session_id))
}

pub(crate) fn transcripts_directory() -> PathBuf {
    std::env::var_os("CLAUDE_CONFIG_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| paths::home_dir().join(".claude"))
        .join("projects")
}

/// Whether Claude Code has saved a conversation under `session_id`. It saves
/// each one as `<session id>.jsonl` in a directory named after the folder the
/// session started in, and only once the conversation has a message.
async fn has_transcript(fs: Arc<dyn Fs>, session_id: Uuid) -> Result<bool> {
    let transcripts_directory = transcripts_directory();
    if !fs.is_dir(&transcripts_directory).await {
        return Ok(false);
    }
    let transcript_name = format!("{session_id}.jsonl");
    let mut project_directories = fs.read_dir(&transcripts_directory).await?;
    while let Some(project_directory) = project_directories.next().await {
        if fs.is_file(&project_directory?.join(&transcript_name)).await {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs::FakeFs;
    use gpui::TestAppContext;
    use serde_json::json;

    fn test_launch(conversation: Conversation, additional_directories: &[&str]) -> Launch {
        Launch::claude_code(
            Uuid::from_u128(0x0f3c2a10_9d4b_4e6f_8a71_5b2c3d4e5f60),
            conversation,
            additional_directories,
            "/zed/thread.settings.json",
        )
    }

    #[gpui::test]
    async fn test_read_original_claude_code_state(cx: &mut TestAppContext) {
        let id = Uuid::new_v4();
        let terminal = TerminalId::new();
        let original = json!({
            "sessions": {(terminal.to_key_string()): id},
            "last_created": true,
            "last_created_by_workspace": {"3": false, "4": true}
        })
        .to_string();
        let store = cx.update(|cx| {
            cx.set_global(db::AppDatabase::test_new());
            KeyValueStore::global(cx)
        });
        store
            .write_kvp(LEGACY_STATE_KEY.to_owned(), original.clone())
            .await
            .unwrap();
        cx.update(|cx| {
            init(cx);
            assert_eq!(session_id(terminal, cx), Some(id));
            assert_eq!(last_created_anywhere(cx), Some(TerminalAgent::ClaudeCode));
            assert_eq!(
                last_created_in_workspace(WorkspaceId::from_i64(3), cx),
                None
            );
            assert_eq!(
                last_created_in_workspace(WorkspaceId::from_i64(4), cx),
                Some(TerminalAgent::ClaudeCode)
            );
            set_last_created(None, Some(TerminalAgent::Codex), cx);
        });
        cx.run_until_parked();
        cx.update(|cx| {
            init(cx);
            assert_eq!(session_id(terminal, cx), Some(id));
            assert_eq!(last_created_anywhere(cx), Some(TerminalAgent::Codex));
        });
        assert_eq!(store.read_kvp(LEGACY_STATE_KEY).unwrap(), Some(original));
    }

    #[test]
    fn test_codex_commands() {
        let saved = Uuid::new_v4();
        let notifications = if terminal::SUPPORTS_PROGRAM_STATUS {
            r#" -c 'tui.notifications=["async-question"]' -c tui.notification_method=bel"#
        } else {
            ""
        };
        for (conversation, action) in [
            (Conversation::New, String::new()),
            (Conversation::Saved(saved), format!(" resume {saved}")),
            (Conversation::CopyOf(saved), format!(" fork {saved}")),
        ] {
            let command = Launch {
                program: Program::Codex,
                conversation,
                additional_directories: if conversation == Conversation::New {
                    Vec::new()
                } else {
                    vec!["/unrelated".into()]
                },
            }
            .command(ShellKind::Fish)
            .unwrap();
            assert_eq!(
                command,
                format!(
                    " codex app-server daemon start >/dev/null && codex --remote unix:// \
                     -c 'tui.terminal_title=[\"app-name\",\"thread-id\",\"thread-name\"]'{notifications}{action} && exit"
                )
            );
        }
    }

    #[test]
    fn test_codex_multi_folder_command() {
        let launch = Launch {
            program: Program::Codex,
            conversation: Conversation::New,
            additional_directories: vec![
                "/work/one".into(),
                "/work/my notes".into(),
                "/work/it's".into(),
            ],
        };
        assert_eq!(
            launch.command(ShellKind::Fish).unwrap(),
            " codex app-server daemon start >/dev/null && codex --add-dir /work/one \
             --add-dir '/work/my notes' --add-dir \"/work/it's\" && exit"
        );
    }

    #[test]
    fn test_codex_title() {
        let id = "01a298af-78b8-7170-9f26-91627ffbd08a";
        let prefix = "01a298af-78b8-7170-9f26-91627";
        assert_eq!(codex_title(&format!("codex | {id}")), Some((id, None)));
        assert_eq!(
            codex_title(&format!("codex | {prefix}... | first | second")),
            Some((prefix, Some("first | second")))
        );
        for other in [
            "codex",
            "codex | 123...",
            "codex | 01a298af-78b8-7170-9f26-91627",
            "codex | 01a298af-78b8-7170-9f26-91627ffbd08a...",
            "codex | 01a298af-78b8-7170-9f26-9162*...",
            "shell | notes",
        ] {
            assert_eq!(codex_title(other), None);
        }
    }

    #[gpui::test]
    async fn test_codex_lookup(cx: &mut TestAppContext) {
        cx.executor().allow_parking();
        let temp = tempfile::tempdir().unwrap();
        let database = temp.path().join("state_5.sqlite");
        let prefix = "01a298af-78b8-7170-9f26-91627";
        let parent = Uuid::new_v4();
        let child = Uuid::new_v4();
        let nested = format!("{prefix}ffbd08a");
        let populate = async |sql: String| {
            let output = util::command::new_command("sqlite3")
                .arg("-noinit")
                .arg(&database)
                .arg(sql)
                .output()
                .await
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        };
        assert!(codex_conversation(&database, prefix).await.is_err());
        assert!(!database.exists());
        populate(format!(
            "CREATE TABLE threads(id TEXT PRIMARY KEY);
             CREATE TABLE thread_spawn_edges(parent_thread_id TEXT, child_thread_id TEXT);
             INSERT INTO threads VALUES ('{parent}'), ('{child}'), ('{nested}');
             INSERT INTO thread_spawn_edges VALUES ('{parent}','{child}'), ('{child}','{nested}');"
        ))
        .await;
        assert_eq!(
            codex_conversation(&database, &parent.to_string())
                .await
                .unwrap(),
            Conversation::Saved(parent)
        );
        let fs = FakeFs::new(cx.executor());
        let home = Some(temp.path().to_owned());
        let mut session = ThreadSession {
            terminal_id: TerminalId::new(),
            session: Session::Codex {
                thread_id: Some(prefix.into()),
                root_id: None,
                has_history: true,
                home: home.clone(),
            },
            fork_source: None,
        };
        let (program, conversation) = session.current(fs.clone()).await.unwrap();
        assert!(matches!(program, Program::Codex));
        assert_eq!(conversation, Conversation::Saved(parent));
        let terminal = TerminalId::new();
        let title = format!("codex | {prefix}...");
        let stale = cx.update(|cx| {
            cx.set_global(db::AppDatabase::test_new());
            init(cx);
            register(terminal, TerminalAgent::Codex, None, cx);
            record_codex_title(terminal, &title, home.clone(), cx);
            #[cfg(unix)]
            assert!(subagents::target(terminal, cx).is_none());
            let task = resolve_codex_session(terminal, false, cx).unwrap();
            record_codex_title(terminal, &format!("codex | {child}"), home.clone(), cx);
            task
        });
        stale.await.unwrap();
        let current = cx.update(|cx| {
            assert!(matches!(
                super::session(terminal, cx),
                Some(Session::Codex { root_id: None, .. })
            ));
            record_codex_title(terminal, &title, home.clone(), cx);
            resolve_codex_session(terminal, true, cx).unwrap()
        });
        current.await.unwrap();
        cx.run_until_parked();
        let cached = cx.update(|cx| {
            init(cx);
            assert!(resolve_codex_session(terminal, true, cx).is_none());
            #[cfg(unix)]
            assert_eq!(
                subagents::target(terminal, cx),
                Some((
                    temp.path()
                        .join("app-server-control/app-server-control.sock"),
                    parent
                ))
            );
            ThreadSession::new(terminal, cx).unwrap()
        });
        let missing = Uuid::new_v4().to_string();
        session.session = Session::Codex {
            thread_id: Some(missing.clone()),
            home: home.clone(),
            root_id: None,
            has_history: true,
        };
        assert!(session.current(fs.clone()).await.is_err());
        session.session = Session::Codex {
            thread_id: Some(missing),
            home,
            root_id: None,
            has_history: false,
        };
        assert_eq!(
            session.current(fs.clone()).await.unwrap().1,
            Conversation::New
        );
        populate(format!("INSERT INTO threads VALUES ('{prefix}0000000')")).await;
        assert!(codex_conversation(&database, prefix).await.is_err());
        assert_eq!(
            cached.current(fs).await.unwrap().1,
            Conversation::Saved(parent)
        );
        assert!(codex_conversation(&database, "*").await.is_err());
    }

    #[test]
    fn test_command_starts_the_session_with_its_conversation() {
        assert_eq!(
            test_launch(Conversation::New, &[])
                .command(ShellKind::Fish)
                .unwrap(),
            " claude --session-id 0f3c2a10-9d4b-4e6f-8a71-5b2c3d4e5f60 \
             --settings /zed/thread.settings.json && exit"
        );
        assert_eq!(
            test_launch(
                Conversation::Saved(Uuid::from_u128(0x0f3c2a10_9d4b_4e6f_8a71_5b2c3d4e5f60)),
                &[]
            )
            .command(ShellKind::Posix)
            .unwrap(),
            " claude --resume 0f3c2a10-9d4b-4e6f-8a71-5b2c3d4e5f60 \
             --settings /zed/thread.settings.json && exit"
        );
        let fork_source = Uuid::from_u128(0x7d1e5c84_2b3a_4c5d_9e6f_1a2b3c4d5e6f);
        assert_eq!(
            test_launch(Conversation::CopyOf(fork_source), &[])
                .command(ShellKind::Posix)
                .unwrap(),
            " claude --resume 7d1e5c84-2b3a-4c5d-9e6f-1a2b3c4d5e6f --fork-session \
             --session-id 0f3c2a10-9d4b-4e6f-8a71-5b2c3d4e5f60 \
             --settings /zed/thread.settings.json && exit"
        );
    }

    #[test]
    fn test_command_leaves_a_shell_without_and_open() {
        assert_eq!(
            test_launch(
                Conversation::Saved(Uuid::from_u128(0x0f3c2a10_9d4b_4e6f_8a71_5b2c3d4e5f60)),
                &[]
            )
            .command(ShellKind::Nushell)
            .unwrap(),
            " claude --resume 0f3c2a10-9d4b-4e6f-8a71-5b2c3d4e5f60 \
             --settings /zed/thread.settings.json"
        );
    }

    #[test]
    fn test_command_quotes_additional_directories() {
        assert_eq!(
            test_launch(
                Conversation::Saved(Uuid::from_u128(0x0f3c2a10_9d4b_4e6f_8a71_5b2c3d4e5f60)),
                &["/work/api", "/work/my notes", "/work/it's"]
            )
            .command(ShellKind::Fish)
            .unwrap(),
            " claude --resume 0f3c2a10-9d4b-4e6f-8a71-5b2c3d4e5f60 \
             --settings /zed/thread.settings.json \
             --add-dir /work/api '/work/my notes' \"/work/it's\" && exit"
        );
    }

    #[test]
    fn test_hook_settings() {
        let settings = hook_settings(Path::new("/zed/my thread.session.json")).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&settings).unwrap(),
            json!({
                "preferredNotifChannel": "notifications_disabled",
                "hooks": {
                    "SessionStart": [{
                        "matcher": "startup|resume|clear|fork",
                        "hooks": [{
                            "type": "command",
                            "command": "[ -n \"$CLAUDE_JOB_DIR\" ] || \
                                        { cat > '/zed/my thread.session.json.part' \
                                        && mv '/zed/my thread.session.json.part' \
                                        '/zed/my thread.session.json'; }",
                        }],
                    }],
                    "Stop": [{
                        "hooks": [{
                            "type": "command",
                            "command": RING_BELL_COMMAND,
                        }],
                    }],
                    "Notification": [{
                        "matcher": "^(?!idle_prompt$|permission_prompt$|elicitation_)",
                        "hooks": [{
                            "type": "command",
                            "command": RING_BELL_COMMAND,
                        }],
                    }],
                },
            })
        );
    }

    #[cfg(unix)]
    #[gpui::test]
    async fn test_ring_bell_command(cx: &mut TestAppContext) {
        cx.executor().allow_parking();
        let output = util::command::new_command("sh")
            .arg("-c")
            .arg(RING_BELL_COMMAND)
            .output()
            .await
            .unwrap();
        assert!(output.status.success());
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap(),
            json!({ "terminalSequence": "\u{7}" })
        );
    }

    /// Runs the `SessionStart` hook with `input` as Claude Code does.
    /// `job_directory` is only set in background sessions.
    #[cfg(unix)]
    async fn run_session_start_hook(
        session_report_file: &Path,
        input: serde_json::Value,
        job_directory: Option<&Path>,
    ) {
        let input_directory = tempfile::tempdir().unwrap();
        let input_file = input_directory.path().join("input.json");
        std::fs::write(&input_file, input.to_string()).unwrap();

        let settings: serde_json::Value =
            serde_json::from_str(&hook_settings(session_report_file).unwrap()).unwrap();
        let hook_command = settings["hooks"]["SessionStart"][0]["hooks"][0]["command"]
            .as_str()
            .unwrap();
        let mut command = util::command::new_command("sh");
        command.arg("-c").arg(format!(
            "{{ {hook_command}; }} < {}",
            quote(&input_file, ShellKind::Posix).unwrap()
        ));
        match job_directory {
            Some(job_directory) => command.env("CLAUDE_JOB_DIR", job_directory),
            None => command.env_remove("CLAUDE_JOB_DIR"),
        };
        let output = command.output().await.unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.stdout.is_empty(),
            "Claude Code adds what the hook prints to the conversation"
        );
    }

    #[cfg(unix)]
    #[gpui::test]
    async fn test_hook_saves_what_claude_code_passes_it(cx: &mut TestAppContext) {
        cx.executor().allow_parking();
        let directory = tempfile::tempdir().unwrap();
        let thread_directory = directory.path().join("it's a thread");
        std::fs::create_dir(&thread_directory).unwrap();
        let session_report_file = thread_directory.join("thread.session.json");

        let session_id = Uuid::new_v4();
        run_session_start_hook(
            &session_report_file,
            json!({ "session_id": session_id, "source": "clear" }),
            None,
        )
        .await;
        let report: SessionReport =
            serde_json::from_str(&std::fs::read_to_string(&session_report_file).unwrap()).unwrap();
        assert_eq!(report.session_id, session_id);
        assert_eq!(
            std::fs::read_dir(&thread_directory).unwrap().count(),
            1,
            "the unfinished report is renamed, not left behind"
        );
    }

    #[cfg(unix)]
    #[gpui::test]
    async fn test_background_sessions_are_not_followed(cx: &mut TestAppContext) {
        cx.executor().allow_parking();
        let directory = tempfile::tempdir().unwrap();
        let session_report_file = directory.path().join("thread.session.json");
        std::fs::write(&session_report_file, "the thread's session").unwrap();

        run_session_start_hook(
            &session_report_file,
            json!({ "session_id": Uuid::new_v4(), "source": "fork" }),
            Some(Path::new("/claude/jobs/1635a3db")),
        )
        .await;
        assert_eq!(
            std::fs::read_to_string(&session_report_file).unwrap(),
            "the thread's session"
        );
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[gpui::test]
    async fn test_reported_session_id(cx: &mut TestAppContext) {
        let terminal_id = TerminalId::new();
        let fs: Arc<dyn Fs> = FakeFs::new(cx.executor());
        assert_eq!(
            reported_session_id(fs.as_ref(), terminal_id).await.unwrap(),
            None,
            "Claude Code has not reported a session"
        );

        let session_id = Uuid::new_v4();
        let report = json!({
            "session_id": session_id,
            "transcript_path": "/claude/projects/-work-api/session.jsonl",
            "cwd": "/work/api",
            "hook_event_name": "SessionStart",
            "source": "clear",
        });
        fs.atomic_write(session_report_file(terminal_id), report.to_string())
            .await
            .unwrap();
        assert_eq!(
            reported_session_id(fs.as_ref(), terminal_id).await.unwrap(),
            Some(session_id)
        );

        fs.atomic_write(session_report_file(terminal_id), "{}".to_string())
            .await
            .unwrap();
        assert!(
            reported_session_id(fs.as_ref(), terminal_id).await.is_err(),
            "a report without a session id"
        );
    }

    #[gpui::test]
    async fn test_forgetting_a_thread_removes_its_files(cx: &mut TestAppContext) {
        let terminal_id = TerminalId::new();
        let other_terminal_id = TerminalId::new();
        let fs: Arc<dyn Fs> = FakeFs::new(cx.executor());
        for file in [
            hook_settings_file(terminal_id),
            session_report_file(terminal_id),
            session_report_file(other_terminal_id),
        ] {
            fs.atomic_write(file, "{}".to_string()).await.unwrap();
        }
        cx.update(|cx| {
            cx.set_global(db::AppDatabase::test_new());
            <dyn Fs>::set_global(fs.clone(), cx);
            init(cx);
            register(terminal_id, TerminalAgent::ClaudeCode, None, cx);
            register(other_terminal_id, TerminalAgent::ClaudeCode, None, cx);
            forget(terminal_id, cx);
        });
        cx.run_until_parked();

        assert!(!fs.is_file(&hook_settings_file(terminal_id)).await);
        assert!(!fs.is_file(&session_report_file(terminal_id)).await);
        assert!(fs.is_file(&session_report_file(other_terminal_id)).await);
    }

    #[gpui::test]
    fn test_icon_stands_for_the_idle_title_symbol(cx: &mut TestAppContext) {
        let claude_code_terminal_id = TerminalId::new();
        let shell_terminal_id = TerminalId::new();
        cx.update(|cx| {
            cx.set_global(db::AppDatabase::test_new());
            init(cx);
            register(claude_code_terminal_id, TerminalAgent::ClaudeCode, None, cx);

            assert!(icon_stands_for_title_symbol(
                claude_code_terminal_id,
                "✳",
                cx
            ));
            assert!(
                !icon_stands_for_title_symbol(claude_code_terminal_id, "◐", cx),
                "Claude Code is working"
            );
            assert!(
                !icon_stands_for_title_symbol(shell_terminal_id, "✳", cx),
                "the title of another program"
            );
        });
    }

    #[gpui::test]
    async fn test_codex_missing_title_after_activity_requires_manual_resume(
        cx: &mut TestAppContext,
    ) {
        let terminal = TerminalId::new();
        let fs = FakeFs::new(cx.executor());
        let session = cx.update(|cx| {
            cx.set_global(db::AppDatabase::test_new());
            init(cx);
            register(terminal, TerminalAgent::Codex, None, cx);
            assert!(resolve_codex_session(terminal, true, cx).is_none());
            ThreadSession::new(terminal, cx).unwrap()
        });
        assert!(session.current(fs).await.is_err());
        cx.update(|cx| {
            for expected in [true, false] {
                record_codex_title(terminal, &format!("codex | {}", Uuid::new_v4()), None, cx);
                assert!(matches!(super::session(terminal, cx),
                    Some(Session::Codex { has_history, .. }) if *has_history == expected));
            }
        });
    }

    #[gpui::test]
    async fn test_codex_changes_session_and_survives_restart(cx: &mut TestAppContext) {
        let terminal = TerminalId::new();
        let workspace = WorkspaceId::from_i64(19);
        let prefix = "01a298af-78b8-7170-9f26-91627";
        cx.update(|cx| {
            cx.set_global(db::AppDatabase::test_new());
            init(cx);
            register(terminal, TerminalAgent::Codex, Some(Uuid::new_v4()), cx);
            set_last_created(Some(workspace), Some(TerminalAgent::Codex), cx);
            record_codex_title(
                terminal,
                "codex | 01a298af-d369-7613-8bae-6187d... | First",
                Some("/custom/codex".into()),
                cx,
            );
            record_codex_title(
                terminal,
                &format!("codex | {prefix}... | Second"),
                Some("/custom/codex".into()),
                cx,
            );
            record_codex_title(terminal, "fish", None, cx);
        });
        cx.run_until_parked();
        cx.update(|cx| {
            init(cx);
            assert_eq!(
                last_created_in_workspace(workspace, cx),
                Some(TerminalAgent::Codex)
            );
            assert_eq!(last_created_anywhere(cx), Some(TerminalAgent::Codex));
            let stored = ThreadSession::new(terminal, cx).unwrap();
            assert!(
                matches!(stored.session, Session::Codex { thread_id: Some(id), has_history: true, home: Some(home), .. } if id == prefix && home == Path::new("/custom/codex"))
            );
            assert!(stored.fork_source.is_none());
            forget(terminal, cx);
            assert!(agent(terminal, cx).is_none());
        });
        cx.run_until_parked();
    }

    #[gpui::test]
    async fn test_state_survives_a_restart(cx: &mut TestAppContext) {
        let kept = TerminalId::new();
        let closed = TerminalId::new();
        let fork_source = Uuid::new_v4();
        let workspace = WorkspaceId::from_i64(1);
        let other_workspace = WorkspaceId::from_i64(2);
        let new_workspace = WorkspaceId::from_i64(3);
        let fs = FakeFs::new(cx.executor());
        cx.update(|cx| {
            cx.set_global(db::AppDatabase::test_new());
            <dyn Fs>::set_global(fs, cx);
            init(cx);
            register(kept, TerminalAgent::ClaudeCode, Some(fork_source), cx);
            register(closed, TerminalAgent::ClaudeCode, Some(fork_source), cx);
            forget(closed, cx);
            set_last_created(Some(other_workspace), None, cx);
            set_last_created(Some(workspace), Some(TerminalAgent::ClaudeCode), cx);
        });
        let session = cx.update(|cx| session_id(kept, cx));
        assert!(session.is_some());
        cx.run_until_parked();

        cx.update(|cx| {
            init(cx);
            assert_eq!(session_id(kept, cx), session);
            assert_eq!(
                cx.global::<TerminalAgentThreads>().state.fork_sources,
                HashMap::from_iter([(kept.to_key_string(), fork_source)])
            );
            assert!(agent(closed, cx).is_none());
            assert_eq!(
                last_created_in_workspace(workspace, cx),
                Some(TerminalAgent::ClaudeCode)
            );
            assert!(last_created_in_workspace(other_workspace, cx).is_none());
            assert!(last_created_in_workspace(new_workspace, cx).is_none());
            assert_eq!(last_created_anywhere(cx), Some(TerminalAgent::ClaudeCode));
        });
    }

    #[gpui::test]
    async fn test_has_transcript(cx: &mut TestAppContext) {
        let session_id = Uuid::new_v4();
        let fs = FakeFs::new(cx.executor());
        assert!(
            !has_transcript(fs.clone(), session_id).await.unwrap(),
            "no transcripts directory"
        );

        fs.insert_tree(
            transcripts_directory(),
            json!({
                "-work-api": { "6c1d7a52-3f0e-4b8a-9c2d-1e5f7a9b3c4d.jsonl": "" },
                "-work-web": {},
            }),
        )
        .await;
        assert!(
            !has_transcript(fs.clone(), session_id).await.unwrap(),
            "only another session's transcript"
        );

        fs.insert_file(
            transcripts_directory()
                .join("-work-web")
                .join(format!("{session_id}.jsonl")),
            Vec::new(),
        )
        .await;
        assert!(has_transcript(fs, session_id).await.unwrap());
    }
}
