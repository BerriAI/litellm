# ADR 036: 录制批次的 manifest 放在 provider 目录下的 batches 子目录

Status: Accepted **[设计方决定]**（P3 计划执行期裁定 E-T30-1）

Supersedes in part: adr_010 §3 "Layout" 中"每个批次有 `manifest.toml`"一句对 manifest 位置的隐含约定。adr_010 的其余内容不变

## Context

无设计编号。依据：设计 §11（录制目录布局）；`adr_010` §3；P3 计划 D22、E-T30-1。实现位置：`xtask/src/replay.rs`（`replay-import` 写批次与 manifest 骨架）、`tests/test_suite/fixtures/replay/`。

`adr_010` 规定样本位于 `tests/test_suite/fixtures/replay/<provider>/<family>/<mode>/<sample_id>/`，并规定每个批次有 `manifest.toml`，但没有说明 manifest 放在哪里。一个批次可以包含多个 family 与 mode 的样本，manifest 放进任何一个样本目录都会让其归属不清

## Decision

**manifest 位于 `tests/test_suite/fixtures/replay/<provider>/batches/<batch_id>/manifest.toml`。** 样本目录布局不变，批次级信息（批次 id、时间窗口、网关 tip SHA、对账记录、豁免记录）集中在该文件。`xtask replay-import` 按此布局写入 manifest 骨架，已存在的 manifest 不被覆盖。`replay-scan` 的 secret 扫描覆盖 `batches/` 目录

## Alternatives Considered

**manifest 放在 `<provider>/` 根目录**。同一 provider 的多个批次互相覆盖或需要在文件名里编码批次 id

**每个样本目录各存一份 manifest 副本**。批次级信息重复，修改豁免记录时容易不一致

## Consequences

Benefits:

- 批次级信息有唯一位置，样本目录只含样本
- 一个 provider 的全部批次可以按 `batches/` 目录枚举

Costs:

- 已按旧约定放置 manifest 的录制需要迁移，P3 在此之前没有入库的录制批次
