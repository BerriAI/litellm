//! Realtime session rules (design §8.18.5): the upper bound of a turn window, the settlement
//! table of its endings and the limits that end a session.

pub mod limits;
pub mod settle;
pub mod turn_bound;
