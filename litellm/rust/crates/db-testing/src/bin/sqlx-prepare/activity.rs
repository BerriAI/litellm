use std::{fs, io, path::Path};

const SOURCES: [(&str, &str, &str); 8] = [
    ("user", "User", "user_id"),
    ("team", "Team", "team_id"),
    ("tag", "Tag", "tag"),
    ("organization", "Organization", "organization_id"),
    ("customer", "EndUser", "end_user_id"),
    ("customer_by_team", "EndUser", "end_user_id"),
    ("agent", "Agent", "agent_id"),
    (
        "member",
        "CustomerMember",
        "CASE $6::jsonb ->> 'field' WHEN 'customer_member_id' THEN customer_member_id WHEN 'customer_team_id' THEN customer_team_id WHEN 'customer_org_id' THEN customer_org_id END",
    ),
];

const READS: [&str; 13] = [
    "daily_count",
    "daily_page",
    "grouped",
    "entities",
    "guardrails",
    "key_page",
    "user_page",
    "search_keys",
    "top_keys_for_model",
    "cache_leakage",
    "export_totals",
    "export_accounts",
    "export_details",
];

const KEY: &str = "CASE WHEN api_key = '' THEN ($6 ->> 'unattributed')
WHEN api_key = ($6 ->> 'unattributed') OR api_key LIKE 'raw:%' THEN 'raw:' || api_key ELSE api_key END";
const APPS: &str = "
      AND (($6 ->> 'app') IS NULL OR app_id = ($6 ->> 'app'))
      AND (($6 ->> 'app_group') IS NULL OR app_group_id = ($6 ->> 'app_group'))";

fn expand(input: &str, token: &str, value: &str) -> String {
    let Some((before, _)) = input.split_once(token) else {
        return input.into();
    };
    let width = before.rsplit('\n').next().map_or(0, str::len);
    input.replace(
        token,
        &value
            .trim_end()
            .replace('\n', &format!("\n{}", " ".repeat(width))),
    )
}

fn template(name: &str) -> io::Result<String> {
    fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../repositories/src/daily_activity/templates")
            .join(format!("{name}.sql.in")),
    )
}

fn export(source: &str, read: &str) -> io::Result<String> {
    let (join, alias) = match source {
        "team" => (
            r#"LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id = a.team_id"#,
            "t.team_alias",
        ),
        "organization" => (
            r#"LEFT JOIN "LiteLLM_OrganizationTable" t ON t.organization_id = a.organization_id"#,
            "t.organization_alias",
        ),
        _ => ("", "NULL::text"),
    };
    let sql = template("export")?
        .replace("@alias@", alias)
        .replace("@entity_join@", join);
    if read == "export_totals" {
        return Ok(expand(&sql.replace("@owner_joins@", ""), "@export_columns@",
            "NULL::text AS recorded_alias, NULL::text AS recorded_user, NULL::text AS recorded_email,
NULL::text AS key_info, NULL::text AS user_info"));
    }
    let metadata = read == "export_details";
    let user = if source == "user" {
        "CASE WHEN NULLIF(COALESCE(vt.user_id, dvt.user_id), '') IS NOT NULL AND NULLIF(a.user_id, '') IS NOT NULL THEN a.user_id ELSE COALESCE(vt.user_id, dvt.user_id) END"
    } else {
        "COALESCE(vt.user_id, dvt.user_id)"
    };
    let joins = template("export_owners")?.replace("@user@", user).replace(
        "@deleted_metadata@",
        if metadata { ", metadata" } else { "" },
    );
    let info = if metadata {
        template("export_metadata")?
    } else {
        "NULL::text AS key_info, NULL::text AS user_info".into()
    };
    let fields = format!("CASE WHEN a.api_key = '' THEN 'Unattributed' ELSE COALESCE(vt.key_alias, dvt.key_alias) END AS recorded_alias,
{user} AS recorded_user, u.user_email AS recorded_email,
{info}");
    Ok(expand(
        &expand(&sql, "@owner_joins@", &joins),
        "@export_columns@",
        &fields,
    ))
}

fn render(source: &str, table: &str, entity: &str, read: &str) -> io::Result<String> {
    let member = source == "member";
    let scope = template("scope")?
        .replace("@table@", &format!("LiteLLM_Daily{table}Spend"))
        .replace("@entity@", entity)
        .replace("@apps@", if member { APPS } else { "" });
    let activity = if source == "customer_by_team" {
        template("customer_keys")?
    } else {
        ", activity AS NOT MATERIALIZED (SELECT * FROM scoped)\n".into()
    };
    let body = if read.starts_with("export_") {
        export(source, read)?
    } else {
        template(read)?
    };
    let totals = template("key_metrics")?;
    let keys = format!(
        "{},
COALESCE(SUM(cache_read_input_tokens), 0)::bigint AS cache_read_input_tokens,
COALESCE(SUM(cache_creation_input_tokens), 0)::bigint AS cache_creation_input_tokens",
        totals.trim_end()
    );
    let query = [
        ("@top_keys@", template("top_keys")?),
        ("@metrics@", template("metrics")?),
        ("@key_metrics@", keys),
        ("@user_metrics@", totals),
        ("@key@", KEY.into()),
    ]
    .into_iter()
    .fold(body, |sql, (token, value)| expand(&sql, token, &value));
    let sql = format!("{scope}{activity}{query}")
        .replace(
            "@ptu@",
            if source == "team" {
                "SUM(ptu_flat_cost)::float"
            } else {
                "0::float"
            },
        )
        .replace(
            "@cache@",
            if member {
                "SUM(cache_cost)::float"
            } else {
                "0::float"
            },
        )
        .replace(
            "@priced@",
            if member {
                "SUM(priced_cache_tokens)::bigint"
            } else {
                "0::bigint"
            },
        );
    Ok(sql
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        + "\n")
}

pub(super) fn prepare(check: bool) -> io::Result<bool> {
    let folder =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../repositories/src/daily_activity/queries");
    if !check {
        fs::create_dir_all(&folder)?;
    }
    for (source, table, entity) in SOURCES {
        let customer = matches!(source, "customer" | "customer_by_team");
        let extra = [
            customer.then_some("customer_rows"),
            (source == "customer_by_team").then_some("customer_teams"),
        ];
        for read in READS.into_iter().chain(extra.into_iter().flatten()) {
            let path = folder.join(format!("{read}_{source}.sql"));
            let sql = render(source, table, entity, read)?;
            if fs::read_to_string(&path).ok().as_ref() == Some(&sql) {
                continue;
            }
            if check {
                eprintln!("Run make rust-sqlx-prepare to refresh {}", path.display());
                return Ok(false);
            }
            fs::write(path, sql)?;
        }
    }
    Ok(true)
}
