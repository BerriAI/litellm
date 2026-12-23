use std::{
    collections::HashSet,
    fmt,
    hash::{BuildHasherDefault, DefaultHasher, Hash},
};

use parking_lot::Mutex;

/// The keys seen so far, to act on each one only the first time, like warning once per key.
pub struct FirstSeen<K>(Mutex<HashSet<K, BuildHasherDefault<DefaultHasher>>>);

impl<K> FirstSeen<K> {
    pub const fn new() -> Self {
        Self(Mutex::new(HashSet::with_hasher(BuildHasherDefault::new())))
    }
}

impl<K: Eq + Hash + Clone> FirstSeen<K> {
    /// Whether `key` is new, remembering it either way.
    pub fn is_first(&self, key: &K) -> bool {
        let mut seen = self.0.lock();
        if seen.contains(key) {
            return false;
        }
        seen.insert(key.clone())
    }
}

impl<K> Default for FirstSeen<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: fmt::Debug> fmt::Debug for FirstSeen<K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("FirstSeen")
            .field(&*self.0.lock())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_key_is_first_only_once() {
        let seen = FirstSeen::default();
        assert_eq!(
            [
                seen.is_first(&"a"),
                seen.is_first(&"a"),
                seen.is_first(&"b"),
                seen.is_first(&"a")
            ],
            [true, false, true, false]
        );
    }
}
