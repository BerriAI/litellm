# ADR 039: HF tokenizer 按名钉住版本与 SHA-256，文件在树外分发，缺失时失败关闭

Status: Accepted **[设计方决定，用户答复 2026-11-10]**（无设计 ADR 编号，同 `adr_034`；编号待控制方确认）

## Context

设计 §7.3.8 的 tokenizer 栏、D33；计划 P5 Task 6、OD-7。Provider 的输入用量界定需要与上游一致的 tokenizer，HF 的 `tokenizer.json` 体积大、各有许可，不适合提交进仓库，又不能因为缺文件悄悄换成别的 tokenizer 而改变费用上界

## Decision

`infra_tokenizer::hf::HF_TOKENIZERS` 以名字钉住 `{ name, sha256, file }`，文件放在配置项 `[tokenizers] dir` 指向的树外目录，`HfTokenizer::load` 核对 SHA-256，缺文件或不符时记 ERROR 且该 tokenizer 不提供，引用它的 deployment 的费用上界为 `Unboundable`，不回落到 o200k。`infra_tokenizer::builtin_names()` 是 spec 校验与启动装载的唯一名单。只钉有发布方公布测试向量的 tokenizer，首批只有 `gpt2`（`openai-community/gpt2` 修订 `607a30d7`），其余核对不到可验证 golden 的不钉，对应 spec 维持 `context_window`。用户答复：允许下载 tokenizer.json 到树外新目录，固定版本与 SHA-256，不提交；允许 `onig` 特性；golden 只取发布方公布的文本与 id

## Alternatives Considered

- 把 tokenizer.json 编译进二进制：体积与许可问题，更新需要重新发布
- 缺文件时回落到 o200k：计数与上游不一致，费用上界会悄悄变小
- 用外部工具生成 golden：属于零 Python 边界，改为只钉有官方向量的模型

## Consequences

多数 provider 在 P5 末仍按 `context_window` 界定输入，硬预算下偏保守；musl 与 aarch64 的交叉构建在本机失败，登记为补-g；每增加一个钉住的 tokenizer 需要来源、许可、SHA-256 与官方 golden
