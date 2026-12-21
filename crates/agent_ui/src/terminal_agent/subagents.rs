use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail, ensure};
use async_tungstenite::{WebSocketStream, client_async, tungstenite::Message};
use collections::{HashMap, HashSet};
use futures::StreamExt as _;
use gpui::App;
use serde::Deserialize;
use serde_json::{Value, json};
use smol::net::unix::UnixStream;
use uuid::Uuid;

use super::{Session, SubagentCounts, TerminalId, session};

pub(crate) fn target(terminal: TerminalId, cx: &App) -> Option<(PathBuf, Uuid)> {
    let Session::Codex {
        root_id: Some(root),
        home,
        ..
    } = session(terminal, cx)?
    else {
        return None;
    };
    let home = home
        .clone()
        .unwrap_or_else(|| paths::home_dir().join(".codex"));
    Some((
        home.join("app-server-control/app-server-control.sock"),
        *root,
    ))
}

#[derive(Deserialize)]
struct Page {
    data: Vec<Thread>,
    #[serde(rename = "nextCursor")]
    next_cursor: Option<String>,
}

#[derive(Deserialize)]
struct Thread {
    id: Uuid,
    #[serde(rename = "parentThreadId")]
    parent: Uuid,
    status: Status,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
enum Status {
    Active {
        #[serde(rename = "activeFlags")]
        flags: Vec<String>,
    },
    Idle,
    NotLoaded,
    SystemError,
}

async fn request(
    connection: &mut WebSocketStream<UnixStream>,
    id: u64,
    method: &str,
    params: Value,
) -> Result<Value> {
    let request = json!({"id": id, "method": method, "params": params});
    connection.send(Message::text(request.to_string())).await?;
    while let Some(message) = connection.next().await {
        let Message::Text(text) = message? else {
            continue;
        };
        let mut response: Value = serde_json::from_str(&text)?;
        // The daemon may send notifications or requests for the owning client.
        if response.get("method").is_some() {
            continue;
        }
        ensure!(response["id"] == id, "Unexpected Codex response ID");
        ensure!(response.get("error").is_none(), "Codex rejected {method}");
        return response
            .get_mut("result")
            .map(Value::take)
            .context("Missing Codex result");
    }
    bail!("Codex disconnected during {method}")
}

// A long-lived client can keep spawned threads attached to the server.
pub(crate) async fn counts(socket: &Path, root: Uuid) -> Result<SubagentCounts> {
    let stream = UnixStream::connect(socket).await?;
    let (mut connection, _) = client_async("ws://localhost", stream).await?;
    request(
        &mut connection,
        1,
        "initialize",
        json!({
            "clientInfo": {"name": "zed_subagents", "version": env!("CARGO_PKG_VERSION")},
            "capabilities": {"experimentalApi": true}
        }),
    )
    .await?;
    connection
        .send(Message::text(r#"{"method":"initialized"}"#))
        .await?;

    let mut cursor = None::<String>;
    let mut children: HashMap<Uuid, Vec<Uuid>> = HashMap::default();
    let mut seen = HashSet::default();
    seen.insert(root);
    let mut cursors = HashSet::default();
    let mut counts = SubagentCounts::default();
    let mut id = 2;
    loop {
        let result = request(
            &mut connection,
            id,
            "thread/list",
            json!({
                "ancestorThreadId": root, "sourceKinds": ["subAgentThreadSpawn"],
                "modelProviders": [], "useStateDbOnly": true, "archived": false,
                "limit": 100, "cursor": cursor
            }),
        )
        .await?;
        let page: Page = serde_json::from_value(result)?;
        for thread in page.data {
            ensure!(seen.insert(thread.id), "Duplicate Codex subagent");
            children.entry(thread.parent).or_default().push(thread.id);
            if let Status::Active { flags } = thread.status {
                counts.active += 1;
                if flags.iter().any(|flag| flag == "waitingOnApproval") {
                    counts.waiting_for_approval += 1;
                }
            }
        }
        let Some(next_cursor) = page.next_cursor else {
            break;
        };
        ensure!(cursors.insert(next_cursor.clone()), "Repeated Codex cursor");
        cursor = Some(next_cursor);
        id += 1;
    }
    connection.close(None).await?;
    // Older daemons can ignore ancestorThreadId. A parent may be on a later page.
    let mut pending = vec![root];
    while let Some(parent) = pending.pop() {
        if let Some(ids) = children.remove(&parent) {
            pending.extend(ids);
        }
    }
    ensure!(
        children.is_empty(),
        "Codex returned an incomplete or unrelated subagent tree"
    );
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use smol::net::unix::UnixListener;

    #[test]
    fn test_subagent_pages() {
        let root = Uuid::new_v4();
        let child = Uuid::new_v4();
        let row = |id: Uuid, parent: Uuid, status: Value| json!({"id": id, "parentThreadId": parent, "status": status});
        let active = row(
            Uuid::new_v4(),
            child,
            json!({"type":"active", "activeFlags":[]}),
        );
        let waiting = row(
            child,
            root,
            json!({"type":"active", "activeFlags":["waitingOnApproval"]}),
        );
        let idle = row(Uuid::new_v4(), root, json!({"type":"idle"}));
        let unrelated = row(child, Uuid::new_v4(), json!({"type":"idle"}));
        let cycle = row(child, child, json!({"type":"idle"}));
        let missing_flags = row(child, root, json!({"type":"active"}));
        for (last_page, expected) in [
            (
                json!({"data":[waiting, idle], "nextCursor":null}),
                Some(SubagentCounts {
                    active: 2,
                    waiting_for_approval: 1,
                }),
            ),
            (json!({"data":[unrelated], "nextCursor":null}), None),
            (json!({"data":[cycle], "nextCursor":null}), None),
            (json!({"data":[waiting, active], "nextCursor":null}), None),
            (json!({"data":[missing_flags], "nextCursor":null}), None),
            (json!({"data":[], "nextCursor":"next"}), None),
        ] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("codex.sock");
            let listener = UnixListener::bind(&path).unwrap();
            let server = async {
                let (stream, _) = listener.accept().await.unwrap();
                let mut connection = async_tungstenite::accept_async(stream).await.unwrap();
                for (id, result) in [
                    (1, json!({})),
                    (2, json!({"data":[active],"nextCursor":"next"})),
                    (3, last_page),
                ] {
                    if id == 2 {
                        let initialized = connection.next().await.unwrap().unwrap();
                        assert_eq!(
                            initialized.to_text().unwrap(),
                            r#"{"method":"initialized"}"#
                        );
                    }
                    let message = connection.next().await.unwrap().unwrap();
                    let request: Value = serde_json::from_str(message.to_text().unwrap()).unwrap();
                    assert_eq!(request["id"], id);
                    if id == 1 {
                        assert_eq!(request["method"], "initialize");
                    } else {
                        assert_eq!(request["method"], "thread/list");
                        assert_eq!(request["params"]["ancestorThreadId"], root.to_string());
                        assert_eq!(
                            request["params"]["cursor"],
                            if id == 2 { Value::Null } else { json!("next") }
                        );
                    }
                    connection
                        .send(Message::text(
                            json!({"id": id, "result":result}).to_string(),
                        ))
                        .await
                        .unwrap();
                }
                connection.next().await;
            };
            let (result, ()) = smol::block_on(smol::future::zip(counts(&path, root), server));
            match expected {
                Some(counts) => assert_eq!(result.unwrap(), counts),
                None => assert!(result.is_err()),
            }
        }
    }
}
