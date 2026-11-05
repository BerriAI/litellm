# P3 计划回写备忘（Task 45 产出，由控制方合并进 P3 计划后删除本文件）

本文件只含需要写进 `docs/superpowers/plans/2026-11-02-rust-rewrite-p3-inference-router-providers.md` 的内容，不改计划本身。

## 1. 建议追加到"执行期裁定"表的一行

| 编号 | 裁定 | 影响的任务 / 章节 |
|---|---|---|
| E-T45-1（Task 45 实现，**[设计方决定]**） | ① 10 篇 ADR 已写入：设计 ADR-001 -> `adr_023`、002 -> `adr_024`、008 -> `adr_025`、015 -> `adr_026`、016 -> `adr_027`、017 -> `adr_028`、018 -> `adr_029`、024 -> `adr_030`、036 -> `adr_031`、037 -> `adr_032`，设计 §14 的两套编号映射与"P3 已写入"段已补；② 设计回写按"以已落地实现与计划裁定为准"处理，冲突处在设计里标 `[实现期回写]` 与裁定编号；③ 附录 A.3.3.1 的 D7 新行用 **D-T5**，不用计划原文的"D-T4"：已有的 D-T4 是"流式请求客户端中途断开"，重名会让 parity 核对出现歧义；④ 附录 A.1 的 15 行：六个 compat provider（mistral、deepseek、xai、groq、fireworks_ai、together_ai）记"实现中"，其余 9 行（含 ollama）记"未开始"，范围列为 D14 的"原生端点 ∩ Call 端点"，已验收端点均为"无"，因为适配器响应方向与录制验收都在 Part B；⑤ A.2 的 g01、g03、g49 相关行：chat、completions、embeddings、messages、count_tokens、`/engines`、`/openai/deployments`、event_logging、三个 health 行记"实现中"（经真实 provider 的端到端随 Part B），`/queue/chat/completions` 记"不适用"；⑥ A.3.3.1 的 D-W1、D-T1、D-R1、D-H1、D-H2、D-B2、D-PTU1 改记"已验收"（`api_http::admission_http::*`）；⑦ **retention-check 已由用户裁定**（2026-11-05）：缓存条目 TTL 取缓存 TTL、组织请求日志保留期与 team 的 body_retention_days 的最小值，保留期为 0 等价于不缓存，写入时计算、读取时不再检查，不新增字段，已写入设计 §8.5 与 `adr_026`，实现任务为 P3 Task 45b；⑧ 计划 Task 18 中"ADR-008 为 MCP 会话 ADR"的更正：设计 ADR-008 是编译期插件，对应 `adr_025`，MCP 会话恢复的正式文件 `adr_008` 对应设计 ADR-019，两者无关 | Task 45、18、21、24 |

## 2. 需要在计划其他位置同步修改的地方

1. Task 45 的 Step 1 勾选，Step 2 的验收语句（`ls docs/adrs` 列出 `adr_023` 至 `adr_032`，`xtask zero-python` 退出码 0）。
2. D7 行末"附录 A.3.3.1 增 D-T4 行"改为"增 D-T5 行"，设计 ↔ 计划对照表里 A.3.3.1 一行的"D-T4 新增"同样改为"D-T5 新增"（计划约 1051 行与 1122 行的 `D-T4` 字样）。
3. 设计 ↔ 计划对照表与"设计 ↔ 计划匹配性审查"中，Task 45 一行补充本次回写新增的设计节：§4.3、§5.1、§5.2、§6.3、§6.4、§6.5、§7.2、§7.3.8、§7.4.2、§7.4.5、§7.4.7、§7.5.3、§8.2、§8.3、§8.4.2、§8.5、§8.6、§8.7.1、§8.9、§8.12、§8.13、§8.14、§8.14.1、§8.15、§8.16、§8.18.1、§8.23.13、§9、§11、§14、§17、附录 A.1、A.2、A.3.3.1、A.3.4、A.3.6、A.3.13、A.3.13.1。
4. D15 行改写为"除 `/embeddings`（api_base 不带 `/v1` 的兼容别名，E-T25-1）外不提供无 `/v1` 别名"，与设计 A.2 g01 一致。
5. D34 行补一句访问控制：`/health/backlog` 与 `/health/shared-status` 不对普通租户 key 开放，需要 `[server] drain_token`（`X-Drain-Token`）或平台管理员作用域（E-T25-1 S4，已在设计 A.2 g49 行记录），计划原文"需推理 key"作废。
6. Task 26 Interfaces 的配置清单与设计 §8.12 的 P3 回写对齐：`[inference] image_fetch_timeout`、`image_max_bytes`、`request_images_max_bytes`、`spawn_blocking_threshold_bytes` 已按 E-T26-3 S5 删除，`[inference] estimate_margin_permille` 并入 `[cost_bound] estimate_margin_permille`（E-T26-3 S7）。
7. Task 28 Interfaces：`litellm_deployment_state` 归 P8（设计 §8.9 已注明），`CooldownOpened` 与 `litellm_deployment_cooldowns_total` 已删除，`lgw_k8s_pods` 与 `lgw_k8s_dns_errors_total` 在 P3 的指标集合内没有发射点（E-T20-1 ⑥ 原指派给 Task 28，E-T28-1 未接收），已在设计 §8.9 与路线图 P8 节登记归属 P8。
8. 路线图 P3 节、P4 入口、后台任务归属、ADR 归属表已由 Task 45 修改，计划"执行期裁定"一节不再单独记录这些路线图修改，引用本备忘 E-T45-1 即可。

## 3. 仍然开放的事项（Task 45 没有也不应自行解决）

1. **实现任务 P3 Task 45b（待控制方派发）**：`app::cache` 接入保留期 TTL 上限，写入时取 `min(缓存 TTL, 组织请求日志保留期, team 的 body_retention_days)`，保留期为 0 不写缓存，读取时不检查，含测试（保留期更短时 TTL 被收紧、为 0 时不写、读取路径不查保留）。
2. `uncertain` 没有过期机制，故障 provider 的发送后超时会冻结 team 预算，Part B 须补适配器 `contract_evidence` 或用量导出与运维工具（E-T21-1 遗留，已写入设计 §8.7.1 的 Unknown 行）。
3. `SafetyFactor` 取默认 1.2，provider 级配置不存在（E-T22-1 遗留，设计 §8.7.1 PartialEvidence 行仍写"按 provider 配置"）。
4. compat spec 的 `Capabilities.tokenizer` 生产恒为 `None`（E-T23-1 遗留），count_tokens 的估算路径在 compat provider 上尚未有 provider 到 tokenizer 名的映射。
5. Task 46 关账须核对 `LossyReport::record` 的 src 调用点不为零，否则删除（E-T28-1 S6，已写入设计 §8.9）。
6. 设计 §8.17 一处文字引用了 `test-support`（"由 test-support 提供"，状态机测试的 PG 时间偏移），P3 不建该 crate，该处属 P6 的 §8.17 范围，C 轨改写 §8.17 时应一并处理，Task 45 未改。
7. E-T31-2 ④ 的 ADR 已写为 `adr_035_g3_p3_measurement_deviation.md`（部分取代 `adr_022` 与 `adr_007` 的相应条款），路线图 P3 节的偏差条目保留数字。
8. E-T30-1 的 ADR 已写为 `adr_036_provider_manifest_location.md`（部分取代 `adr_010` §3 的 manifest 位置约定）。
