use std::{fs, io, path::Path};

const FILTERS: [(&str, &str, &str); 5] = [
    ("user", "user_id", "matching_users"),
    ("user", "user_id", "first_matching_record"),
    ("key_lookup", "token", "first_matching_record"),
    ("config", "param_name", "first_matching_record"),
    ("spend_log", "request_id", "matching_spend_logs"),
];

pub(super) fn prepare(check: bool) -> io::Result<bool> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../repositories/src");
    let predicate = fs::read_to_string(root.join("templates/client_filter.sql.in"))?;
    for (repo, id, query) in FILTERS {
        let folder = root.join(repo).join("queries");
        let source = folder.join(format!("record_by_{id}.sql"));
        let indexed = fs::read_to_string(&source)?;
        let projection = indexed
            .strip_suffix(&format!("WHERE r.\"{id}\" = $1\n"))
            .ok_or_else(|| io::Error::other(format!("Check the lookup in {}", source.display())))?;
        let fields = projection
            .lines()
            .filter_map(|line| {
                let (name, value) = line.trim().trim_end_matches(',').split_once(", ")?;
                let column = value.strip_suffix("::text")?;
                Some(format!("WHEN {name} THEN {column} #> f.path[2:]"))
            })
            .collect::<Vec<_>>()
            .join("\n            ");
        if fields.is_empty() {
            return Err(io::Error::other(format!(
                "No JSON fields in {}",
                source.display()
            )));
        }
        let predicate = predicate.replace("{{json_fields}}", &fields);
        let limit = if query == "first_matching_record" {
            "LIMIT 1\n"
        } else {
            ""
        };
        let sql = format!("{projection}{predicate}{limit}");
        let path = folder.join(format!("{query}.sql"));
        if fs::read_to_string(&path).ok().as_ref() == Some(&sql) {
            continue;
        }
        if check {
            eprintln!("Run make rust-sqlx-prepare to refresh {}", path.display());
            return Ok(false);
        }
        fs::write(path, sql)?;
    }
    Ok(true)
}
