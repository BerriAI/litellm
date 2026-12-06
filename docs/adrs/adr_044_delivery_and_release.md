# ADR 044: 交付物与发布：CLI、镜像、版本一致性与未决的发布动作

Status: Accepted in part **[设计方决定，控制方签字，用户可否决]**（P11 计划 OD-1 至 OD-17，Task 42b；设计 §8.27；本记录写于 2026-12-02，只记录计划与账本里已经裁定、且能在树 `989c3bd317` 里找到对应物的决定；未裁定项在最后一节单列，不当作已决）

## Context

设计 §8.27 只写了交付物清单，没有写 CLI 退出码、输出格式、凭证存储的平台差异、探针子命令、`db init` 在已初始化库上的行为、版本号规则与发布动作。P11 计划把这些列为开放决策 OD-1 至 OD-17。编号：`adr_043` 是单一加密 provider（P11 Task 5），本记录是计划为 Task 42b 预分配的 `adr_044`；`adr_045` 记录 OD-16（`litellm-client` 的发布方案）。

## Decision（已裁定并有代码对应物）

- **CLI 退出码（OD-3）**：0 成功，1 未分类，2 用法错误，3 未登录或令牌失效，4 权限不足，5 未找到，6 版本冲突或前置条件失败，7 网络或服务端不可用。与 `litellm-server` 的 0 至 4 分开（`crates/cli/src/exit.rs:9`）。
- **CLI 输出（OD-4）**：`--output table|json`，不做 yaml（`crates/cli/src/output.rs:7`）。
- **凭证存储（OD-5）**：macOS 与 Windows 用系统 keyring，Linux 默认 0600 文件存储，不用 Linux 内核 keyutils，Secret Service 在 musl 下的行为未实证前不引入（`crates/cli/Cargo.toml:42`，`crates/cli/src/store/`）。设计 §8.27.1 写的 Secret Service 据此收窄。
- **探针子命令（OD-6）**：`litellm-server healthcheck [--ready]` 与 `drain`，见设计 §8.27.4 的回写。镜像的 `HEALTHCHECK` 用前者（`deploy/docker/Dockerfile:16`）。
- **非 TLS 远端（OD-11）**：拒绝非回环主机的 `http://`，回环只认字面 `127.0.0.0/8`、`::1`、`localhost`，不做 DNS 判定（`crates/client/src/builder.rs:26`，裁定 E-T8-1，2026-11-12）。
- **`db init` 幂等（OD-15）**：已初始化且 `schema_meta` 哈希等于本二进制时退出 0，不执行任何语句（`crates/server/src/startup.rs:378`）。检查与应用在一个事务内，先取固定键 `pg_advisory_xact_lock`（`crates/infra-postgres/src/schema.rs` 的 `apply_schema`，常量 `SCHEMA_INIT_LOCK_KEY`），两个实例并发安装时串行；非空且哈希不同时拒绝（`InitError::NotEmpty`）。2026-12-02 记的"该锁在 `startup.rs` 中未核对到"是找错了文件，2026-12-05 收尾核对更正。
- **版本号（OD-12）**：P12 门禁前一律 `0.y.z`；GA 时 client 主版本等于 `/admin/v<N>` 的 N。`xtask release-check versions` 断言 workspace、chart `appVersion`、VS Code 扩展、provider 与 client 版本一致（`xtask/src/release_check.rs`，用例 `xtask::release_check::versions`）。provider 暂无版本文件，该项为 `None`。**[协调方按推荐裁定 2026-12-06：ruling 103]** 不另设 provider 版本来源；`xtask release-check versions --tag <发布 tag>` 另断言 tag 为 `v<workspace 版本>`（`check_release_tag`，用例 `xtask::release_check::versions::the_release_tag_must_be_v_followed_by_the_workspace_version`），goreleaser 从该 tag 得出 provider 版本，由此与 workspace 绑定。
- **Windows（OD-13）**：只编译，不做运行测试，登记欠账 P11-G8。
- **OpenAPI 到 client（OD-2）**：`typify` 生成 schema 类型，xtask 生成操作表，手写泛型调用层。
- **Terraform 验收网关来源（OD-7）**：默认 `ServerProcess`，testcontainers 变体为 live 用例。（2026-12-06 修订，lane test-debt，[协调方按推荐裁定 2026-12-06：ruling 103]：testcontainers 变体取消，其无启动逻辑的桩 `client::terraform::acceptance_against_a_containerized_gateway` 已删除；网关来源只有 `ServerProcess`，用例 `client::terraform::acceptance_against_a_real_gateway`。理由见设计 §8.27.3 的同日回写。）
- **`litellm-client` 的发布方案（OD-16）**：取方案 C，整体推迟，不跑 `cargo publish` 及其 dry-run，只做 `cargo package --list` 与依赖闭包断言；方案 A 与 B 待设计方裁定，见 `adr_045`。（2026-12-06 补记，lane test-debt：此前只在 Context 提到 `adr_045`，Decision 中没有本条结果。）
- **默认只构建，不发布（OD-9）**：每个发布目的地需要用户的账号、令牌或密钥，工作流默认 `publish: false`。

## 未裁定或与计划不一致（不是决定）

- OD-1（CI 托管位置）：2026-11-12 用户裁定"CI later, not now"（E-OD1-1），CI 相关任务推迟。树里只有 `.github/workflows/saml-xmlsec1-crosscheck.yml`。
- OD-8（cosign keyless 与 SBOM）：**需用户确认**，未确认。OD-10（`git-cliff`）：**已裁定**（用户 2026-11-16，UD-55：引入 `git-cliff`，钉版本并校验 SHA-256，先下载到文件再校验、不用 curl|sh，只在 CI 的发布工作流里运行，`cliff.toml` 入库；2026-12-05 收尾核对更正本条原记的"仍待用户确认"）；`cliff.toml` 已入库，`xtask release-check changelog --version <v> --file <notes>` 校验该配置与生成的更新日志含该版本的非空小节；git-cliff 本身未安装也未运行，发布工作流步骤（CI 推迟，OD-1）未写；剩下的只是 CI 推迟带来的执行欠账（工作流步骤与首次运行），不是未决决定。
- OD-14（AWS 与 GCP 计算目标）：计划要求先核对官方文档再定，核对结果见 Task 39、40 的账本，不在本记录里下结论。
- OD-17（交付物 profile）：计划写 `release-fast`；用户 2026-11-24 的裁定改为只用 Cargo 内置 `release`，`deploy/docker/Dockerfile:8` 用 `--release`，以后者为准，计划条目作废。
- OD-6 的 `drain` 实际从 `server.drain_token` 读取，不是计划写的环境变量 `LITELLM_DRAIN_TOKEN`。

## Alternatives Considered

见 P11 计划 OD 表各行的"选项"列，本记录不重复。

## Consequences

发布前的版本一致性有机器检查；发布动作本身（crates.io、Marketplace、Terraform Registry、签名）全部等用户确认。
