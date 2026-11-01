use redis::ScriptInvocation;

/// A Lua script with its SHA1 computed once at construction.
#[derive(Clone)]
pub struct Script(redis::Script);

impl Script {
    /// Hashes `lua`; nothing is sent to Redis until the script is first executed.
    pub fn new(lua: &'static str) -> Self {
        Self(redis::Script::new(lua))
    }

    /// Lowercase hex SHA1 of the source, as used by `EVALSHA`.
    pub fn sha1(&self) -> &str {
        self.0.get_hash()
    }

    pub(crate) fn invocation(&self, keys: &[String], args: &[Vec<u8>]) -> ScriptInvocation<'_> {
        let mut invocation = self.0.prepare_invoke();
        invocation.key(keys).arg(args);
        invocation
    }
}
