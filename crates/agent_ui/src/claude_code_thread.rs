//! Terminal threads that run a Claude Code session, and resume that session
//! by id when the thread is restored.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, Result};
use collections::HashMap;
use db::kvp::KeyValueStore;
use fs::Fs;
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

pub(crate) fn is_claude_code_thread(terminal_id: TerminalId, cx: &App) -> bool {
    session_id(terminal_id, cx).is_some()
}

pub fn terminal_thread_icon(terminal_id: TerminalId, cx: &App) -> IconName {
    if is_claude_code_thread(terminal_id, cx) {
        IconName::AiClaude
    } else {
        IconName::Terminal
    }
}

/// Makes `terminal_id` a Claude Code thread with a session id of its own.
pub(crate) fn register(terminal_id: TerminalId, cx: &mut App) {
    update_state(cx, |state| {
        state
            .sessions
            .insert(terminal_id.to_key_string(), Uuid::new_v4());
    });
}

pub(crate) fn forget(terminal_id: TerminalId, cx: &mut App) {
    if is_claude_code_thread(terminal_id, cx) {
        update_state(cx, |state| {
            state.sessions.remove(&terminal_id.to_key_string());
        });
    }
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

/// How to start Claude Code in a thread's shell.
pub(crate) struct ClaudeCodeLaunch {
    session_id: Uuid,
    /// Whether Claude Code has a conversation under `session_id` to continue.
    resume: bool,
    /// The project's folders other than the one the session starts in.
    /// Claude Code does not keep these across a resume.
    additional_directories: Vec<PathBuf>,
}

impl ClaudeCodeLaunch {
    #[cfg(test)]
    pub(crate) fn new(session_id: Uuid, resume: bool, additional_directories: &[&str]) -> Self {
        Self {
            session_id,
            resume,
            additional_directories: additional_directories.iter().map(PathBuf::from).collect(),
        }
    }

    /// The command line to type into the thread's shell. The shell exits
    /// with Claude Code, which closes the thread, but stays when Claude Code
    /// fails, so that its error can be read.
    pub(crate) fn command(&self, shell_kind: ShellKind) -> Result<String> {
        let session_flag = if self.resume {
            "--resume"
        } else {
            "--session-id"
        };
        // Shells can keep a line with a leading space out of their history;
        // fish does by default.
        let mut command = format!(" claude {session_flag} {}", self.session_id);
        if !self.additional_directories.is_empty() {
            command.push_str(" --add-dir");
        }
        for directory in &self.additional_directories {
            let directory = directory
                .to_str()
                .with_context(|| format!("{directory:?} is not valid UTF-8"))?;
            let quoted = shell_kind
                .try_quote(directory)
                .with_context(|| format!("{directory:?} cannot be quoted for the shell"))?;
            command.push(' ');
            command.push_str(&quoted);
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
    let session_id = session_id(terminal_id, cx)?;
    let additional_directories = folders(project, cx)
        .into_iter()
        .filter(|folder| Some(folder.as_path()) != working_directory)
        .collect();
    let fs = project.fs().clone();
    Some(cx.background_spawn(async move {
        Ok(ClaudeCodeLaunch {
            session_id,
            resume: has_transcript(fs, session_id).await?,
            additional_directories,
        })
    }))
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

    fn test_launch(resume: bool, additional_directories: &[&str]) -> ClaudeCodeLaunch {
        ClaudeCodeLaunch::new(
            Uuid::from_u128(0x0f3c2a10_9d4b_4e6f_8a71_5b2c3d4e5f60),
            resume,
            additional_directories,
        )
    }

    #[test]
    fn test_command_starts_or_resumes_the_session() {
        assert_eq!(
            test_launch(false, &[]).command(ShellKind::Fish).unwrap(),
            " claude --session-id 0f3c2a10-9d4b-4e6f-8a71-5b2c3d4e5f60 && exit"
        );
        assert_eq!(
            test_launch(true, &[]).command(ShellKind::Posix).unwrap(),
            " claude --resume 0f3c2a10-9d4b-4e6f-8a71-5b2c3d4e5f60 && exit"
        );
    }

    #[test]
    fn test_command_leaves_a_shell_without_and_open() {
        assert_eq!(
            test_launch(true, &[]).command(ShellKind::Nushell).unwrap(),
            " claude --resume 0f3c2a10-9d4b-4e6f-8a71-5b2c3d4e5f60"
        );
    }

    #[test]
    fn test_command_quotes_additional_directories() {
        assert_eq!(
            test_launch(true, &["/work/api", "/work/my notes", "/work/it's"])
                .command(ShellKind::Fish)
                .unwrap(),
            " claude --resume 0f3c2a10-9d4b-4e6f-8a71-5b2c3d4e5f60 \
             --add-dir /work/api '/work/my notes' \"/work/it's\" && exit"
        );
    }

    #[gpui::test]
    async fn test_state_survives_a_restart(cx: &mut TestAppContext) {
        let kept = TerminalId::new();
        let closed = TerminalId::new();
        let workspace = WorkspaceId::from_i64(1);
        let other_workspace = WorkspaceId::from_i64(2);
        let new_workspace = WorkspaceId::from_i64(3);
        cx.update(|cx| {
            cx.set_global(db::AppDatabase::test_new());
            init(cx);
            register(kept, cx);
            register(closed, cx);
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
