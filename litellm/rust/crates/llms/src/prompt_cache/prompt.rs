//! A prompt as its cache reads it, whatever request format it came in.

use super::lifetime::Lifetime;

/// One block the provider renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Block {
    pub(super) takes_breakpoint: bool,
    pub(super) mark: Option<Lifetime>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Section {
    Tools,
    System,
    Message(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Part<'a> {
    pub(super) section: Section,
    pub(super) role: Option<&'a str>,
    pub(super) blocks: Vec<Block>,
}

/// Every block in the order the provider renders them, with the breakpoint each carries, and the
/// one top-level automatic caching adds. Each request format reads its own request into one.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Prompt<'a> {
    pub(super) parts: Vec<Part<'a>>,
    pub(super) automatic: Option<Lifetime>,
}

impl Prompt<'_> {
    /// Every breakpoint's lifetime in render order, automatic caching's last, where it lands.
    pub(super) fn breakpoints(&self) -> impl Iterator<Item = Lifetime> + '_ {
        self.parts
            .iter()
            .flat_map(|part| &part.blocks)
            .filter_map(|block| block.mark)
            .chain(self.automatic)
    }

    /// The block automatic caching lands on: the last one that takes a breakpoint.
    pub(super) fn automatic_block(&self) -> Option<&Block> {
        self.parts
            .iter()
            .rev()
            .flat_map(|part| part.blocks.iter().rev())
            .find(|block| block.takes_breakpoint)
    }

    /// The message at `index`, counted from the end when negative, as Python indexes a list.
    pub(super) fn message(&self, index: i64) -> Option<Section> {
        let count = self
            .parts
            .iter()
            .filter(|part| matches!(part.section, Section::Message(_)))
            .count();
        resolved(index, count).map(Section::Message)
    }

    /// The messages of `role`, newest first, so the turns a next request reads back from are the
    /// ones covered when slots run out.
    pub(super) fn newest_of_role<'a>(
        &'a self,
        role: &'a str,
    ) -> impl Iterator<Item = Section> + 'a {
        self.parts
            .iter()
            .rev()
            .filter(move |part| {
                matches!(part.section, Section::Message(_)) && part.role == Some(role)
            })
            .map(|part| part.section)
    }

    /// This prompt with a breakpoint on `section`, and the block it goes on: the last block that
    /// takes one, in a part that carries none yet.
    pub(super) fn with_breakpoint(
        &self,
        section: Section,
        lifetime: Lifetime,
    ) -> Option<(Self, usize)> {
        let at = self.parts.iter().position(|part| part.section == section)?;
        let part = &self.parts[at];
        if part.blocks.iter().any(|block| block.mark.is_some()) {
            return None;
        }
        let block = part
            .blocks
            .iter()
            .rposition(|block| block.takes_breakpoint)?;
        let mut next = self.clone();
        next.parts[at].blocks[block].mark = Some(lifetime);
        Some((next, block))
    }
}

fn resolved(index: i64, count: usize) -> Option<usize> {
    let count = i64::try_from(count).ok()?;
    let at = if index < 0 {
        index.checked_add(count)?
    } else {
        index
    };
    (0..count)
        .contains(&at)
        .then(|| usize::try_from(at).ok())
        .flatten()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::resolved;

    #[rstest]
    #[case::first(0, 3, Some(0))]
    #[case::last(-1, 3, Some(2))]
    #[case::first_from_the_end(-3, 3, Some(0))]
    #[case::past_the_end(3, 3, None)]
    #[case::before_the_start(-4, 3, None)]
    #[case::the_most_negative(i64::MIN, 3, None)]
    fn an_index_resolves_as_python_indexes_a_list(
        #[case] index: i64,
        #[case] count: usize,
        #[case] at: Option<usize>,
    ) {
        assert_eq!(resolved(index, count), at);
    }
}
