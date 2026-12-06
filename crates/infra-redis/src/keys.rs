/// Builds keys under one prefix so that related keys share a Redis Cluster hash tag (§9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeySpace {
    prefix: String,
}

impl KeySpace {
    /// A key space rooted at `prefix` (for example `lgw:`).
    pub fn new(prefix: &str) -> Self {
        Self {
            prefix: prefix.to_owned(),
        }
    }

    /// `{prefix}{family}:{{{scope}:{id}}}[:rest...]`; keys with equal `scope` and `id` hash to
    /// one cluster slot whatever their `family` and `rest`.
    pub fn scoped(&self, family: &str, scope: &str, id: &str, rest: &[&str]) -> String {
        let mut key = format!("{}{family}:{{{scope}:{id}}}", self.prefix);
        for part in rest {
            key.push(':');
            key.push_str(part);
        }
        key
    }

    /// `{prefix}bg:{<response id>}`: the wake-up channel of one background Response.
    pub fn background(&self, response_id: &str) -> String {
        format!("{}bg:{{{response_id}}}", self.prefix)
    }

    /// `{prefix}cache:{team:<team>}:<digest_hex>`; every cache key of one team shares a slot.
    pub fn cache(&self, team: &str, digest_hex: &str) -> String {
        self.scoped("cache", "team", team, &[digest_hex])
    }

    /// `{prefix}cache_fence:{team:<team>}`: set by a flush of the team's namespace, it refuses the
    /// buffered cache writes of that team for its lifetime. Outside the namespace's flush glob.
    pub fn cache_team_fence(&self, team: &str) -> String {
        self.scoped("cache_fence", "team", team, &[])
    }

    /// `{prefix}cache_fence:{team:<team>}:<digest_hex>`: set by a delete of one cache key, it
    /// refuses the buffered writes of that key for its lifetime.
    pub fn cache_key_fence(&self, team: &str, digest_hex: &str) -> String {
        self.scoped("cache_fence", "team", team, &[digest_hex])
    }

    /// `{prefix}sess_sum:{team:<team>}:<digest_hex>`; the session summaries of one team share a slot.
    pub fn session_summary(&self, team: &str, digest_hex: &str) -> String {
        self.scoped("sess_sum", "team", team, &[digest_hex])
    }
}

/// The hash tag of `key` by the Redis rule: the text between the first `{` and the first `}`
/// after it, provided it is not empty.
pub fn hash_tag(key: &str) -> Option<&str> {
    let (_, after_open) = key.split_once('{')?;
    let (tag, _) = after_open.split_once('}')?;
    (!tag.is_empty()).then_some(tag)
}
