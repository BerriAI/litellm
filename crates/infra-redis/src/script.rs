use redis::ScriptInvocation;

/// A Lua script with its SHA1 computed once at construction.
#[derive(Clone)]
pub struct Script {
    inner: redis::Script,
    source: &'static str,
}

impl Script {
    /// Hashes `lua`; nothing is sent to Redis until the script is first executed.
    pub fn new(lua: &'static str) -> Self {
        Self {
            inner: redis::Script::new(lua),
            source: lua,
        }
    }

    /// Lowercase hex SHA1 of the source, as used by `EVALSHA`.
    pub fn sha1(&self) -> &str {
        self.inner.get_hash()
    }

    /// The Lua source, as sent by `EVAL` inside a pipeline.
    pub(crate) fn source(&self) -> &'static str {
        self.source
    }

    pub(crate) fn invocation(&self, keys: &[String], args: &[Vec<u8>]) -> ScriptInvocation<'_> {
        let mut invocation = self.inner.prepare_invoke();
        invocation.key(keys).arg(args);
        invocation
    }
}
