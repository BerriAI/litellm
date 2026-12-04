use std::os::unix::fs::PermissionsExt as _;
use std::path::Path;

use litellm_cli::settings::claude::{ClaudePatch, merge, read_key, unmerge};
use litellm_cli::settings::codex::{CodexPatch, edit, unedit};
use litellm_cli::settings::undo::{BACKUPS_KEPT, UndoRecord, backup};
use litellm_util::secret::SecretValue;

use super::{Home, run_cli, stderr};
use crate::client::fixture::{Reply, Script};

const FILE: &str = "settings.json";
const NEW_TOKEN: &str = "sk-gateway-key-new";
const OLD_TOKEN: &str = "sk-previous-token-old";

fn patch(statusline: bool) -> ClaudePatch {
    ClaudePatch {
        base_url: "https://gw.example.test".into(),
        token: SecretValue::new(NEW_TOKEN),
        model: None,
        statusline_command: statusline.then(|| "litellm statusline --claude".to_owned()),
    }
}

fn record(touched: Vec<litellm_cli::settings::undo::Touched>) -> UndoRecord {
    UndoRecord {
        file: FILE.into(),
        backup: None,
        touched,
        created_at: 1,
    }
}

fn key_order(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.trim().strip_prefix('"'))
        .filter_map(|rest| rest.split('"').next())
        .map(str::to_owned)
        .collect()
}

#[test]
fn json_merge_touches_only_declared_keys_and_preserves_order() {
    let existing = r#"{"zeta": 1, "theme": "dark", "env": {"KEEP": "yes", "ANTHROPIC_BASE_URL": "old"}, "alpha": [1, 2]}"#;
    let (text, touched) = merge(Path::new(FILE), existing, None, &patch(false)).unwrap();
    let order = key_order(&text);
    let position = |name: &str| order.iter().position(|k| k == name).unwrap();
    assert!(position("zeta") < position("theme"));
    assert!(position("theme") < position("env"));
    assert!(position("env") < position("alpha"));
    let url = read_key(Path::new(FILE), &text, &["env", "ANTHROPIC_BASE_URL"])
        .unwrap()
        .unwrap();
    assert_eq!(url, "https://gw.example.test");
    assert_eq!(
        read_key(Path::new(FILE), &text, &["env", "KEEP"])
            .unwrap()
            .unwrap(),
        "yes"
    );
    assert_eq!(
        read_key(Path::new(FILE), &text, &["alpha"])
            .unwrap()
            .unwrap(),
        serde_json::json!([1, 2])
    );
    assert_eq!(touched.len(), 2);
    assert!(
        read_key(Path::new(FILE), &text, &["statusLine"])
            .unwrap()
            .is_none()
    );
}

#[test]
fn invalid_existing_json_aborts_without_a_result() {
    assert!(merge(Path::new(FILE), "{not json", None, &patch(false)).is_err());
    assert!(merge(Path::new(FILE), "[1,2]", None, &patch(false)).is_err());
    assert!(merge(Path::new(FILE), "", None, &patch(false)).is_ok());
}

#[test]
fn undo_record_holds_no_secret_and_unconfigure_restores_the_old_token() {
    let existing = format!(r#"{{"env": {{"ANTHROPIC_AUTH_TOKEN": "{OLD_TOKEN}"}}, "mine": true}}"#);
    let (text, touched) = merge(Path::new(FILE), &existing, None, &patch(true)).unwrap();
    let rec = record(touched);
    let serialized = serde_json::to_string(&rec).unwrap();
    assert!(
        !serialized.contains(OLD_TOKEN) && !serialized.contains(NEW_TOKEN),
        "{serialized}"
    );
    let (restored, kept) = unmerge(Path::new(FILE), &text, &rec, &existing).unwrap();
    assert!(kept.is_empty());
    assert_eq!(
        read_key(Path::new(FILE), &restored, &["env", "ANTHROPIC_AUTH_TOKEN"])
            .unwrap()
            .unwrap(),
        OLD_TOKEN
    );
    assert!(
        read_key(Path::new(FILE), &restored, &["env", "ANTHROPIC_BASE_URL"])
            .unwrap()
            .is_none()
    );
    assert!(
        read_key(Path::new(FILE), &restored, &["statusLine"])
            .unwrap()
            .is_none()
    );
    assert_eq!(
        read_key(Path::new(FILE), &restored, &["mine"])
            .unwrap()
            .unwrap(),
        true
    );
}

#[test]
fn unconfigure_keeps_user_edits_made_after_and_restores_the_rest() {
    let existing = r#"{"statusLine": {"type": "command", "command": "old-line"}}"#;
    let (text, touched) = merge(Path::new(FILE), existing, None, &patch(true)).unwrap();
    let rec = record(touched);
    // The user changes the base URL after configuring.
    let edited = text.replace("https://gw.example.test", "https://mine.example.test");
    let (restored, kept) = unmerge(Path::new(FILE), &edited, &rec, existing).unwrap();
    assert_eq!(kept, ["env.ANTHROPIC_BASE_URL"]);
    assert_eq!(
        read_key(Path::new(FILE), &restored, &["env", "ANTHROPIC_BASE_URL"])
            .unwrap()
            .unwrap(),
        "https://mine.example.test"
    );
    // The status line goes back to what it was.
    assert_eq!(
        read_key(Path::new(FILE), &restored, &["statusLine", "command"])
            .unwrap()
            .unwrap(),
        "old-line"
    );
}

#[test]
fn reconfigure_is_idempotent_and_keeps_the_original_values() {
    let existing = r#"{"env": {"ANTHROPIC_BASE_URL": "https://original.example.test"}}"#;
    let (first, touched) = merge(Path::new(FILE), existing, None, &patch(false)).unwrap();
    let rec = record(touched);
    let (second, touched_again) =
        merge(Path::new(FILE), &first, Some(&rec), &patch(false)).unwrap();
    assert_eq!(first, second);
    let rec_again = record(touched_again);
    let (restored, _) = unmerge(Path::new(FILE), &second, &rec_again, existing).unwrap();
    assert_eq!(
        read_key(Path::new(FILE), &restored, &["env", "ANTHROPIC_BASE_URL"])
            .unwrap()
            .unwrap(),
        "https://original.example.test"
    );
}

#[test]
fn backup_keeps_mode_and_older_backups_are_trimmed() {
    let dir = litellm_test_suite::dist_dir("cli_configure_backup").unwrap();
    let file = dir.join("settings.json");
    std::fs::write(&file, "{}").unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o640)).unwrap();
    let first = backup(&file, 100).unwrap().unwrap();
    assert_eq!(
        std::fs::metadata(&first).unwrap().permissions().mode() & 0o777,
        0o640
    );
    for stamp in 101..110 {
        backup(&file, stamp).unwrap();
    }
    let backups = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".bak"))
        .count();
    assert_eq!(backups, BACKUPS_KEPT);
    assert!(!first.exists(), "the oldest backup is the one removed");
    assert!(backup(&dir.join("absent.json"), 1).unwrap().is_none());
}

const CODEX_EXISTING: &str =
    "# my codex settings\nmodel = \"o3\"\n\n[model_providers.other]\nname = \"Other\" # keep me\n";

fn codex_patch() -> CodexPatch {
    CodexPatch {
        base_url: "https://gw.example.test/v1".into(),
        env_key: "LITELLM_API_KEY".into(),
        stop_hook_command: None,
    }
}

#[test]
fn toml_edit_preserves_comments_and_unrelated_tables() {
    let (text, touched) = edit(CODEX_EXISTING, None, &codex_patch()).unwrap();
    assert!(text.contains("# my codex settings"));
    assert!(text.contains("name = \"Other\" # keep me"));
    assert!(text.contains("model_provider = \"litellm\""));
    assert!(text.contains("[model_providers.litellm]"));
    assert!(
        !text.contains("sk-"),
        "no key is written to the Codex config"
    );
    let rec = record(touched);
    let (restored, kept) = unedit(&text, &rec).unwrap();
    assert!(kept.is_empty());
    assert_eq!(restored.trim_end(), CODEX_EXISTING.trim_end());
}

#[test]
fn codex_unedit_keeps_a_provider_the_user_repointed() {
    let (text, touched) = edit(CODEX_EXISTING, None, &codex_patch()).unwrap();
    let repointed = text.replace("model_provider = \"litellm\"", "model_provider = \"other\"");
    let (restored, kept) = unedit(&repointed, &record(touched)).unwrap();
    assert_eq!(kept, ["model_provider"]);
    assert!(restored.contains("model_provider = \"other\""));
    assert!(!restored.contains("[model_providers.litellm]"));
}

const HOOK_COMMAND: &str = "litellm statusline --codex-hook";

fn codex_patch_with_hook() -> CodexPatch {
    CodexPatch {
        stop_hook_command: Some(HOOK_COMMAND.into()),
        ..codex_patch()
    }
}

#[test]
fn codex_stop_hook_is_written_as_a_command_hook_and_undone_with_the_rest() {
    let (text, touched) = edit(CODEX_EXISTING, None, &codex_patch_with_hook()).unwrap();
    let parsed: toml::Table = toml::from_str(&text).unwrap();
    let command = parsed["hooks"]["Stop"][0]["hooks"][0]["command"]
        .as_str()
        .unwrap();
    assert_eq!(command, HOOK_COMMAND);
    assert_eq!(
        parsed["hooks"]["Stop"][0]["hooks"][0]["type"].as_str(),
        Some("command")
    );
    assert!(text.contains("# my codex settings"));
    let (restored, kept) = unedit(&text, &record(touched)).unwrap();
    assert!(kept.is_empty());
    assert_eq!(restored.trim_end(), CODEX_EXISTING.trim_end());
}

#[test]
fn codex_edit_keeps_the_hooks_the_user_declared() {
    let existing = format!(
        "{CODEX_EXISTING}\n[[hooks.Stop]]\n[[hooks.Stop.hooks]]\ntype = \"command\"\ncommand = \"my-hook\"\n"
    );
    let (text, touched) = edit(&existing, None, &codex_patch_with_hook()).unwrap();
    assert!(
        touched
            .iter()
            .all(|t| t.path.first().map(String::as_str) != Some("hooks")),
        "no hook entry is recorded when the user's own hooks stay"
    );
    assert!(text.contains("command = \"my-hook\""));
    assert!(!text.contains(HOOK_COMMAND));
}

#[test]
fn codex_unedit_keeps_a_stop_hook_the_user_changed_since() {
    let (text, touched) = edit(CODEX_EXISTING, None, &codex_patch_with_hook()).unwrap();
    let changed = text.replace(HOOK_COMMAND, "my-own-line");
    let (restored, kept) = unedit(&changed, &record(touched)).unwrap();
    assert_eq!(kept, ["hooks.Stop"]);
    assert!(restored.contains("my-own-line"));
}

#[test]
fn declares_hooks_sees_every_form_and_ignores_text_that_does_not_parse() {
    use litellm_cli::settings::codex::declares_hooks;
    for text in [
        "[hooks]\n",
        "hooks.Stop = []\n",
        "[[hooks.Stop]]\n[[hooks.Stop.hooks]]\ntype = \"command\"\ncommand = \"x\"\n",
    ] {
        assert!(declares_hooks(text), "{text}");
    }
    assert!(!declares_hooks("model = \"o3\"\n"));
    assert!(!declares_hooks("this is = = not toml"));
}

#[test]
fn statusline_setting_in_claude_settings_is_restored_to_the_previous_value() {
    let previous = serde_json::json!({"type": "command", "command": "old-line", "padding": 2});
    let existing = format!(r#"{{"theme": "dark", "statusLine": {previous}}}"#);
    let (text, touched) = merge(Path::new(FILE), &existing, None, &patch(true)).unwrap();
    let configured = read_key(Path::new(FILE), &text, &["statusLine", "command"])
        .unwrap()
        .unwrap();
    assert_eq!(configured, "litellm statusline --claude");
    let (restored, kept) = unmerge(Path::new(FILE), &text, &record(touched), &existing).unwrap();
    assert!(kept.is_empty());
    assert_eq!(
        read_key(Path::new(FILE), &restored, &["statusLine"])
            .unwrap()
            .unwrap(),
        previous
    );
    assert_eq!(
        read_key(Path::new(FILE), &restored, &["theme"])
            .unwrap()
            .unwrap(),
        "dark"
    );
}

fn gateway_with_a_team() -> impl Fn(&crate::client::fixture::Seen) -> Reply {
    |seen| {
        if seen.method == "POST" {
            Reply::json(
                201,
                r#"{"key_id":"k1","secret":"sk-read-only-key","expires_at":"2099-01-01T00:00:00Z","scopes":["inference"],"replaced_key_ids":[]}"#,
            )
        } else if seen.target.starts_with("/admin/v1/me") {
            Reply::json(200, r#"{"teams":["t1"]}"#)
        } else {
            Reply::json(200, r#"{"items":[],"next_cursor":null}"#)
        }
    }
}

fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map(|rows| {
            rows.filter_map(Result::ok)
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

#[tokio::test]
async fn read_only_target_reports_error_and_changes_nothing() {
    let script = Script::start(gateway_with_a_team()).await;
    for (tool, directory, name, content) in [
        (
            "claude",
            ".claude",
            "settings.json",
            "{\"theme\": \"dark\"}\n",
        ),
        ("codex", ".codex", "config.toml", "model = \"o3\"\n"),
    ] {
        let home = Home::new(&format!("cli_configure_read_only_{tool}"));
        let dir = home.home().join(directory);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(name);
        std::fs::write(&file, content).unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o444)).unwrap();
        let output = run_cli(
            &home,
            script.url().as_str(),
            &[("LITELLM_API_KEY", "admin-key")],
            None,
            &["configure", tool],
        )
        .await;
        assert_eq!(output.status.code(), Some(1), "{tool}: {}", stderr(&output));
        assert!(
            stderr(&output).contains(name),
            "the error names the file: {}",
            stderr(&output)
        );
        assert_eq!(std::fs::read_to_string(&file).unwrap(), content, "{tool}");
        assert_eq!(
            std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o444
        );
        assert_eq!(
            entries(&dir),
            [name],
            "{tool}: no backup was left beside it"
        );
        assert!(
            entries(&home.config_dir().join("undo")).is_empty(),
            "{tool}: no undo record or original copy was left"
        );
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
    }
}
