//! Terminal threads that run a Claude Code session, and resume the session
//! Claude Code was in last when the thread is restored.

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

const STATE_KEY: &str = "agent_panel__claude_code_threads";

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct State {
    /// Claude Code session id by terminal thread id.
    sessions: HashMap<String, Uuid>,
    /// The session a fork copies the conversation of, by terminal thread id of
    /// the fork. Claude Code saves the copy with the fork's first message.
    /// Until then, restoring the fork makes a new copy, which has what was
    /// said in the source since.
    fork_sources: HashMap<String, Uuid>,
    /// Whether the entry created last in a workspace was a Claude Code
    /// thread, by workspace id.
    last_created_by_workspace: HashMap<i64, bool>,
    /// The same for the entry created last in any workspace: what a workspace
    /// without agent panel state starts from.
    last_created: bool,
}

#[derive(Default)]
struct ClaudeCodeThreads {
    state: State,
    pending_write: Option<Task<()>>,
}

impl Global for ClaudeCodeThreads {}

pub(crate) fn init(cx: &mut App) {
    let state = KeyValueStore::global(cx)
        .read_kvp(STATE_KEY)
        .log_err()
        .flatten()
        .and_then(|json| serde_json::from_str::<State>(&json).log_err())
        .unwrap_or_default();
    cx.set_global(ClaudeCodeThreads {
        state,
        pending_write: None,
    });
}

fn update_state(cx: &mut App, update: impl FnOnce(&mut State)) {
    let threads = cx.default_global::<ClaudeCodeThreads>();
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
    cx.default_global::<ClaudeCodeThreads>().pending_write = Some(write);
}

pub(crate) fn session_id(terminal_id: TerminalId, cx: &App) -> Option<Uuid> {
    cx.try_global::<ClaudeCodeThreads>()?
        .state
        .sessions
        .get(&terminal_id.to_key_string())
        .copied()
}

pub fn is_claude_code_thread(terminal_id: TerminalId, cx: &App) -> bool {
    session_id(terminal_id, cx).is_some()
}

pub fn terminal_thread_icon(terminal_id: TerminalId, cx: &App) -> IconName {
    if is_claude_code_thread(terminal_id, cx) {
        IconName::AiClaude
    } else {
        IconName::Terminal
    }
}

/// What Claude Code puts in front of its terminal title while it waits for
/// input.
const IDLE_TITLE_SYMBOL: &str = "✳";

/// Whether the thread's icon should be shown rather than `symbol`, which its
/// terminal title starts with: Claude Code's idle symbol says no more than
/// its logo.
pub fn icon_stands_for_title_symbol(terminal_id: TerminalId, symbol: &str, cx: &App) -> bool {
    symbol == IDLE_TITLE_SYMBOL && is_claude_code_thread(terminal_id, cx)
}

/// Makes `terminal_id` a Claude Code thread with a session id of its own. The
/// session starts with a copy of the conversation in `fork_source`, if any.
pub(crate) fn register(terminal_id: TerminalId, fork_source: Option<Uuid>, cx: &mut App) {
    update_state(cx, |state| {
        let key = terminal_id.to_key_string();
        if let Some(fork_source) = fork_source {
            state.fork_sources.insert(key.clone(), fork_source);
        }
        state.sessions.insert(key, Uuid::new_v4());
    });
}

pub(crate) fn forget(terminal_id: TerminalId, cx: &mut App) {
    if !is_claude_code_thread(terminal_id, cx) {
        return;
    }
    update_state(cx, |state| {
        let key = terminal_id.to_key_string();
        state.sessions.remove(&key);
        state.fork_sources.remove(&key);
    });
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

/// Whether the entry created last in the workspace was a Claude Code thread.
pub(crate) fn last_created_in_workspace(workspace_id: WorkspaceId, cx: &App) -> bool {
    cx.try_global::<ClaudeCodeThreads>().is_some_and(|threads| {
        threads
            .state
            .last_created_by_workspace
            .get(&i64::from(workspace_id))
            == Some(&true)
    })
}

/// Whether the entry created last in any workspace was a Claude Code thread.
pub(crate) fn last_created_anywhere(cx: &App) -> bool {
    cx.try_global::<ClaudeCodeThreads>()
        .is_some_and(|threads| threads.state.last_created)
}

/// Records whether the entry just created was a Claude Code thread.
/// `workspace_id` is `None` for a workspace that is not saved.
pub(crate) fn set_last_created(
    workspace_id: Option<WorkspaceId>,
    last_created: bool,
    cx: &mut App,
) {
    let workspace_id = workspace_id.map(i64::from);
    let is_current = cx.try_global::<ClaudeCodeThreads>().is_some_and(|threads| {
        let state = &threads.state;
        state.last_created == last_created
            && workspace_id.is_none_or(|workspace_id| {
                state.last_created_by_workspace.get(&workspace_id) == Some(&last_created)
            })
    });
    if is_current {
        return;
    }
    update_state(cx, |state| {
        state.last_created = last_created;
        if let Some(workspace_id) = workspace_id {
            state
                .last_created_by_workspace
                .insert(workspace_id, last_created);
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
                    FolderPicker::new(folders, picked_tx, window, cx)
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
        folders: Vec<PathBuf>,
        picked: oneshot::Sender<PathBuf>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let delegate = FolderPickerDelegate {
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
        "claude code folder picker"
    }

    fn placeholder_text(&self, _window: &mut Window, _cx: &mut App) -> Arc<str> {
        "Start Claude Code in…".into()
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
            ListItem::new(("claude-code-folder", index))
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

/// The conversation a Claude Code session starts with.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Conversation {
    New,
    /// The one Claude Code has saved under the session's own id.
    Saved,
    /// A copy of the one saved under another session's id.
    CopyOf(Uuid),
}

/// How to start Claude Code in a thread's shell.
pub(crate) struct ClaudeCodeLaunch {
    session_id: Uuid,
    conversation: Conversation,
    /// The project's folders other than the one the session starts in.
    /// Claude Code does not keep these across a resume.
    additional_directories: Vec<PathBuf>,
    /// Settings with the hooks that tell Zed about the session.
    settings_file: PathBuf,
}

impl ClaudeCodeLaunch {
    #[cfg(test)]
    pub(crate) fn new(
        session_id: Uuid,
        conversation: Conversation,
        additional_directories: &[&str],
        settings_file: impl Into<PathBuf>,
    ) -> Self {
        Self {
            session_id,
            conversation,
            additional_directories: additional_directories.iter().map(PathBuf::from).collect(),
            settings_file: settings_file.into(),
        }
    }

    /// The command line to type into the thread's shell. The shell exits
    /// with Claude Code, which closes the thread, but stays when Claude Code
    /// fails, so that its error can be read.
    pub(crate) fn command(&self, shell_kind: ShellKind) -> Result<String> {
        let session_id = self.session_id;
        let session = match self.conversation {
            Conversation::New => format!("--session-id {session_id}"),
            Conversation::Saved => format!("--resume {session_id}"),
            Conversation::CopyOf(fork_source) => {
                format!("--resume {fork_source} --fork-session --session-id {session_id}")
            }
        };
        // Shells can keep a line with a leading space out of their history;
        // fish does by default.
        let mut command = format!(
            " claude {session} --settings {}",
            quote(&self.settings_file, shell_kind)?
        );
        if !self.additional_directories.is_empty() {
            command.push_str(" --add-dir");
        }
        for directory in &self.additional_directories {
            command.push(' ');
            command.push_str(&quote(directory, shell_kind)?);
        }
        // Without `&&` the shell would also exit after a failure.
        if shell_kind.sequential_and_commands_separator() == "&&" {
            command.push_str(" && exit");
        }
        Ok(command)
    }
}

/// Works out how to start the Claude Code session of `terminal_id`, or `None`
/// when it is not a Claude Code thread.
pub(crate) fn launch(
    terminal_id: TerminalId,
    working_directory: Option<&Path>,
    project: &Project,
    cx: &App,
) -> Option<Task<Result<ClaudeCodeLaunch>>> {
    let thread_session = ThreadSession::new(terminal_id, cx)?;
    let additional_directories = folders(project, cx)
        .into_iter()
        .filter(|folder| Some(folder.as_path()) != working_directory)
        .collect();
    let fs = project.fs().clone();
    Some(cx.background_spawn(async move {
        let (session_id, conversation) = thread_session.current(fs.clone()).await?;
        let settings_file = hook_settings_file(terminal_id);
        fs.create_dir(&thread_files_directory()).await?;
        fs.atomic_write(
            settings_file.clone(),
            hook_settings(&session_report_file(terminal_id))?,
        )
        .await?;
        Ok(ClaudeCodeLaunch {
            session_id,
            conversation,
            additional_directories,
            settings_file,
        })
    }))
}

/// Works out which session a fork of `terminal_id` copies the conversation of:
/// none while the thread has no conversation yet. Returns `None` when it is not
/// a Claude Code thread.
pub(crate) fn fork_source(
    terminal_id: TerminalId,
    project: &Project,
    cx: &App,
) -> Option<Task<Result<Option<Uuid>>>> {
    let thread_session = ThreadSession::new(terminal_id, cx)?;
    let fs = project.fs().clone();
    Some(cx.background_spawn(async move {
        let (session_id, conversation) = thread_session.current(fs).await?;
        Ok(match conversation {
            Conversation::New => None,
            Conversation::Saved => Some(session_id),
            Conversation::CopyOf(fork_source) => Some(fork_source),
        })
    }))
}

/// What Zed has stored about the session of a thread.
struct ThreadSession {
    terminal_id: TerminalId,
    first_session_id: Uuid,
    fork_source: Option<Uuid>,
}

impl ThreadSession {
    fn new(terminal_id: TerminalId, cx: &App) -> Option<Self> {
        let state = &cx.try_global::<ClaudeCodeThreads>()?.state;
        let key = terminal_id.to_key_string();
        Some(Self {
            terminal_id,
            first_session_id: *state.sessions.get(&key)?,
            fork_source: state.fork_sources.get(&key).copied(),
        })
    }

    /// The session the thread's Claude Code was in last, and the conversation
    /// to start it with.
    async fn current(&self, fs: Arc<dyn Fs>) -> Result<(Uuid, Conversation)> {
        let session_id = reported_session_id(fs.as_ref(), self.terminal_id)
            .await?
            .unwrap_or(self.first_session_id);
        let conversation = if has_transcript(fs, session_id).await? {
            Conversation::Saved
        } else if let Some(fork_source) = self.fork_source
            // A fork that was cleared is in a later session, which is empty.
            && session_id == self.first_session_id
        {
            Conversation::CopyOf(fork_source)
        } else {
            Conversation::New
        };
        Ok((session_id, conversation))
    }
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

    fn test_launch(
        conversation: Conversation,
        additional_directories: &[&str],
    ) -> ClaudeCodeLaunch {
        ClaudeCodeLaunch::new(
            Uuid::from_u128(0x0f3c2a10_9d4b_4e6f_8a71_5b2c3d4e5f60),
            conversation,
            additional_directories,
            "/zed/thread.settings.json",
        )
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
            test_launch(Conversation::Saved, &[])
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
            test_launch(Conversation::Saved, &[])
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
                Conversation::Saved,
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
            register(terminal_id, None, cx);
            register(other_terminal_id, None, cx);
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
            register(claude_code_terminal_id, None, cx);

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
            register(kept, Some(fork_source), cx);
            register(closed, Some(fork_source), cx);
            forget(closed, cx);
            set_last_created(Some(other_workspace), false, cx);
            set_last_created(Some(workspace), true, cx);
        });
        let session = cx.update(|cx| session_id(kept, cx));
        assert!(session.is_some());
        cx.run_until_parked();

        cx.update(|cx| {
            init(cx);
            assert_eq!(session_id(kept, cx), session);
            assert_eq!(
                cx.global::<ClaudeCodeThreads>().state.fork_sources,
                HashMap::from_iter([(kept.to_key_string(), fork_source)])
            );
            assert!(!is_claude_code_thread(closed, cx));
            assert!(last_created_in_workspace(workspace, cx));
            assert!(!last_created_in_workspace(other_workspace, cx));
            assert!(!last_created_in_workspace(new_workspace, cx));
            assert!(last_created_anywhere(cx));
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
