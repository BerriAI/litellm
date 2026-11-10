# gpt2 tokenizer.json pin

File: `gpt2/tokenizer.json` of `https://huggingface.co/openai-community/gpt2`, revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e` (resolved 2026-11-10), licence MIT, 1355256 bytes,
SHA-256 `8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6`.
Download URL: `https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json`.
The file is not committed. It lives in a directory outside the tree, named by
`LITELLM_TEST_HF_TOKENIZER_DIR` (tests) or `[tokenizers] dir` (server), as `gpt2/tokenizer.json`.

Reference ids: the OpenAI tiktoken repository publishes the `gpt2` encoding's result for
`hello world` as `[31373, 995]` in `tests/test_simple_public.py` (line 10), commit
`79dc2c0533685b893616c78160b5d9e40876e724`, read 2026-11-10 from
`https://raw.githubusercontent.com/openai/tiktoken/79dc2c0533685b893616c78160b5d9e40876e724/tests/test_simple_public.py`.
`texts.jsonl` holds only that cited pair. The other cases of `infra_tokenizer::p5_hf` assert
properties of byte-level BPE (an empty text is zero tokens, a token never spans more than one
byte of input, a text of identical pre-tokenized words counts as a multiple of one word, a
special-token spelling is not one token), not outputs of any third party.

Why gpt2 is the only pin: it is the one candidate whose publisher documents ids for a file the
publisher hosts. No spec of a built-in provider names it, because none of those providers serves
this tokenizer's models, so every built-in spec keeps `input = "context_window"`.
