//! Recognizes placeholder migrations, whose only statements are `SELECT 1`, so an attempt of one can be retried.

/// Whether `sql` holds nothing but comments, empty statements and `SELECT 1`.
pub fn is_inert_migration(sql: &str) -> bool {
    let Some(rest) = skip_trivia(sql) else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    if let Some(rest) = rest.strip_prefix(';') {
        return is_inert_migration(rest);
    }
    let Some(after_select) = strip_keyword(rest, "SELECT") else {
        return false;
    };
    let Some(argument) = skip_trivia(after_select).filter(|s| s.len() < after_select.len()) else {
        return false;
    };
    let Some(end) = argument.strip_prefix('1').and_then(skip_trivia) else {
        return false;
    };
    end.is_empty() || end.strip_prefix(';').is_some_and(is_inert_migration)
}

fn strip_keyword<'a>(sql: &'a str, keyword: &str) -> Option<&'a str> {
    let head = sql.get(..keyword.len())?;
    head.eq_ignore_ascii_case(keyword)
        .then(|| &sql[keyword.len()..])
}

/// `sql` after leading whitespace and comments, or `None` when a block comment never closes.
fn skip_trivia(sql: &str) -> Option<&str> {
    let sql = sql.trim_start_matches(|ch: char| ch.is_ascii_whitespace());
    if let Some(comment) = sql.strip_prefix("--") {
        return skip_trivia(comment.find(['\r', '\n']).map_or("", |end| &comment[end..]));
    }
    match sql.strip_prefix("/*") {
        Some(comment) => skip_trivia(after_block_comment(comment, 1)?),
        None => Some(sql),
    }
}

/// The text after the block comment that `rest` is inside, at nesting `depth`.
fn after_block_comment(rest: &str, depth: usize) -> Option<&str> {
    if depth == 0 {
        return Some(rest);
    }
    let rest = &rest[rest.find(['/', '*'])?..];
    if let Some(after) = rest.strip_prefix("*/") {
        return after_block_comment(after, depth - 1);
    }
    if let Some(after) = rest.strip_prefix("/*") {
        return after_block_comment(after, depth + 1);
    }
    after_block_comment(&rest[1..], depth)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case::empty("", true)]
    #[case::select_one("SELECT 1;", true)]
    #[case::lowercase_without_semicolon("select 1", true)]
    #[case::repeated("SELECT 1; ;SELECT 1;", true)]
    #[case::line_comment("-- placeholder\nSELECT 1;", true)]
    #[case::nested_block_comment("/* a /* b */ c */ SELECT /* x */ 1 -- y\n;", true)]
    #[case::unclosed_comment("/* SELECT 1;", false)]
    #[case::glued_select("SELECT1;", false)]
    #[case::other_value("SELECT 2;", false)]
    #[case::longer_number("SELECT 10;", false)]
    #[case::then_ddl("SELECT 1; CREATE TABLE t (id int);", false)]
    #[case::ddl("CREATE TABLE t (id int);", false)]
    #[case::trailing_text("SELECT 1 x;", false)]
    fn recognizes_placeholder_migrations(#[case] sql: &str, #[case] inert: bool) {
        assert_eq!(is_inert_migration(sql), inert);
    }
}
