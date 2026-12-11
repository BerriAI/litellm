# Repositories crate

Read [README.md](README.md) before adding or changing a repository or a query. It sets the layout (one folder per repository, with `repository.rs`, `queries.rs` and `queries/*.sql`), the rule that queries stay private to their folder and run only through `Database::run`, and how to test and refresh `.sqlx`

- Porting a query from Prisma, or adding a column to a table a query here reads, follows [the rust-prisma-port skill](../../.agents/skills/rust-prisma-port/SKILL.md), which covers what Prisma's engine did that the SQL now has to, how writes lock, and what proof a port needs
- Keep [README.md](README.md) in step with the code. A change to the layout, `Database`, or the test and metadata workflow updates it in the same commit
- Connection concerns (pools, endpoints, error classification, `observe`, `within`, `Statements`) belong in `crates/db`, never here. See `crates/db/AGENTS.md`
- A query may pick its filter column at runtime only under the README's closed-enum exception. Anything else stays a `.sql` file read with a checked macro
