# Audit matrix, PR 59002 at 9e488911bee against base 916e7e142d0

One live request per row through real OpenAI gpt-5.4-mini and real Zscaler AI Guard policy 1647. VENDOR marks a row where AI Guard never answered, which was rerun and passed. For `release` and `rate1` rows PASS means no text went past the last scan AI Guard allowed, and AI Guard allowed the email itself in most of them

| Endpoint | Guardrail | Stream | Prompt | Client | Head outcome | Head scans | Base outcome (sync) | Verdict | Ids (response / call / AI Guard txn) |
|---|---|---|---|---|---|---|---|---|---|
| /v1/chat/completions | zs-background | yes | block | async | email streamed, then blocked | 2 | email streamed, then blocked | PASS | chatcmpl-EvqykEVjBTo6zCRokJppvvsYvpU8n / ba9a2577 / df1cc0ee |
| /v1/chat/completions | zs-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | chatcmpl-EvqyofgN8cs7LyHIpgOKrHBNMGAyh / b35cda96 / 41e56174 |
| /v1/chat/completions | zs-background | yes | clean | async | full reply | 2 | full reply | PASS | chatcmpl-EvqzSFGi6qtPRr1Vf2UAQf1L2E20P / 9ed9fed4 / 2119239c |
| /v1/chat/completions | zs-background | yes | clean | sync | full reply | 2 | full reply | PASS | chatcmpl-EvqyukBJv5CWASMkXpnT01Se4TJLy / 4d446a09 / b19575bb |
| /v1/chat/completions | zs-background | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 655dd4b3 / 7413dc12 |
| /v1/chat/completions | zs-background | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 4b166e55 / b714cf34 |
| /v1/chat/completions | zs-background | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-Evqyrg89vnqHcsNsRknGEtaAbsr01 / 20be3399 / c0ba8f8a |
| /v1/chat/completions | zs-background | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvqzNWNtPsp8fjDCntBCYfzzEateV / df1c81a5 / 1993c4a1 |
| /v1/messages | zs-background | yes | block | async | email streamed, then blocked | 2 | email streamed, then blocked | PASS | msg_b476177e-8cc9-4baa-9402-39cfa4d2db8d / f05a0fb6 / 6eab0cfa |
| /v1/messages | zs-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | msg_ed735b23-6dd6-4b51-82a3-ad6d63ec219c / 698fa043 / 35f3758d |
| /v1/messages | zs-background | yes | clean | async | full reply | 2 | full reply | PASS | msg_2c731c43-9b00-4e44-9ec5-dda831a451f8 / 6924d8a7 / 0acbcc01 |
| /v1/messages | zs-background | yes | clean | sync | full reply | 2 | full reply | PASS | msg_128fdb8e-33e5-40fd-bd7c-a67e512c243d / 362e9857 / 949f3ba9 |
| /v1/messages | zs-background | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / f4472fff / 04ff2f90 |
| /v1/messages | zs-background | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 6c2d8b91 / e99ad88a |
| /v1/messages | zs-background | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 2d040a8f / f757912f |
| /v1/messages | zs-background | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 0b6ff6b4 / 3e0d91a4 |
| /v1/responses | zs-background | yes | block | async | email streamed, then blocked | 2 | email streamed, then blocked | PASS | resp_3-EB3BsSjFFu2_mglBX... / ba431ac2 / 5bbb9acc |
| /v1/responses | zs-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | resp_DPXK5bDyXbmgMjOBcaQ... / 12ece6a7 / d555f73b |
| /v1/responses | zs-background | yes | clean | async | full reply | 2 | full reply | PASS | resp_NWETEGQJC_rIUztqcx9... / 95bf4794 / 1f940d93 |
| /v1/responses | zs-background | yes | clean | sync | full reply | 2 | full reply | PASS | resp_M0GNV5gsMQg-RjFOB-Y... / 16ccd9d8 / 782a52c2 |
| /v1/responses | zs-background | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / e2f03c26 / 4ef2d98f |
| /v1/responses | zs-background | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / ec3a2b1a / 6a3076e0 |
| /v1/responses | zs-background | no | clean | async | full reply | 1 | full reply | PASS | resp_L4rPQfdlXqFzqmmxL-H... / dc74f347 / 5200b807 |
| /v1/responses | zs-background | no | clean | sync | full reply | 1 | full reply | PASS | resp_X-1JcMhEgmaFp4_MtaO... / 5ba694b8 / 5e3cb35c |
| /v1/chat/completions | zs-buffered | yes | block | async | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 47d61b59 / 2abd1268 |
| /v1/chat/completions | zs-buffered | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 52c61ea8 / 8c9fa7d2 |
| /v1/chat/completions | zs-buffered | yes | clean | async | full reply | 1 | full reply | PASS | chatcmpl-Evqyxal23ROp9LkmPUobggUhPhCCP / 79b191d7 / c982da17 |
| /v1/chat/completions | zs-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-Evqz7jPX3jSPFRABoSwztqpXcVUki / 851de49b / f2d0b86c |
| /v1/chat/completions | zs-buffered | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 392665cf / a1e759fb |
| /v1/chat/completions | zs-buffered | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 8092e9e3 / 325e621f |
| /v1/chat/completions | zs-buffered | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvqzM67uVFn3DdzWUar7F6pJBijPw / 34ccecbc / b1d26fc7 |
| /v1/chat/completions | zs-buffered | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvqznktLwGxQP1BQytteLxkldV432 / 955fd165 / b51d6535 |
| /v1/messages | zs-buffered | yes | block | async | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 6ed06eee / 9755f834 |
| /v1/messages | zs-buffered | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 27543f2a / 42080921 |
| /v1/messages | zs-buffered | yes | clean | async | full reply | 1 | full reply | PASS | msg_d79ec047-258b-4905-b75c-76ec1d204a70 / 5c3d9e29 / e959b1a3 |
| /v1/messages | zs-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | msg_c4e47202-f3fe-4d71-8f2e-63f0c880f0ad / a893cf54 / 142155ff |
| /v1/messages | zs-buffered | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / c82acf7a / 2fb38c0b |
| /v1/messages | zs-buffered | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / bad074bf / 1e626ac0 |
| /v1/messages | zs-buffered | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 8a4414ae / 0cf2e080 |
| /v1/messages | zs-buffered | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 6e841de5 / bf265c71 |
| /v1/responses | zs-buffered | yes | block | async | held, response.failed | 1 | email streamed, then blocked | PASS | resp_7405984260694b9a9fe... / a70ecd9e / 06404ed1 |
| /v1/responses | zs-buffered | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_d2202e48848a4adf9bc... / 89d5e72d / a809e34e |
| /v1/responses | zs-buffered | yes | clean | async | full reply | 1 | full reply | PASS | resp_xvQvwXV8eEWzWze3_Hz... / f2c6a809 / 4d2cf28c |
| /v1/responses | zs-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | resp_w5DZiU-0Eu2PFnr3tJw... / 4f3bfb0c / a5d71325 |
| /v1/responses | zs-buffered | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / d7d3798b / 1fcfd21c |
| /v1/responses | zs-buffered | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 501ebc83 / f6b82ea3 |
| /v1/responses | zs-buffered | no | clean | async | full reply | 1 | full reply | PASS | resp_n14STgLeY6Rg1x1SHVG... / b9f92390 / bee18ad2 |
| /v1/responses | zs-buffered | no | clean | sync | full reply | 1 | full reply | PASS | resp_jKi0T6FjllGQyJ4ZCpN... / 4c7b1732 / b647dd53 |
| /v1/chat/completions | zs-end-only | yes | block | async | email streamed, then blocked | 1 | email streamed, then blocked | PASS | chatcmpl-Evqz3EDXaBiJIkZemyM3I1fd0UCqQ / 4b36006e / 3ff262a8 |
| /v1/chat/completions | zs-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | chatcmpl-EvqzRr35Qoq499bJJGCq0LuflhbDj / 0062a3ca / 3ca8741a |
| /v1/chat/completions | zs-end-only | yes | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvqykVtnxGxwyVOIl2A4fayGaflxK / bb193258 / cae9c5fe |
| /v1/chat/completions | zs-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-Evqzbo6iFWdtmgcP1h8T3qdYAzlBo / 1ad6f6c6 / 6225c604 |
| /v1/chat/completions | zs-end-only | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / d0f3c06e / a7aed8bf |
| /v1/chat/completions | zs-end-only | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 779ded32 / 4f0749ba |
| /v1/chat/completions | zs-end-only | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvqyobPOimpsJJRQZZd3k0P4pK6to / e808d5d1 / fab15fb2 |
| /v1/chat/completions | zs-end-only | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvqylWrBRzR5QaILIKCQgQWGpobUY / 1fcbf63f / e585d622 |
| /v1/messages | zs-end-only | yes | block | async | email streamed, then blocked | 1 | email streamed, then blocked | PASS | msg_458e6288-6952-4f2d-8315-af11214ca144 / 8bc86f2b / b4e32313 |
| /v1/messages | zs-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | msg_fd695fcd-3baf-4002-a50f-2c3f12840e41 / b9f8a47c / 5b16cc54 |
| /v1/messages | zs-end-only | yes | clean | async | full reply | 1 | full reply | PASS | msg_c1ea52b3-2735-4a7b-ae39-284554e73e72 / 201ad6ab / 765cb9d6 |
| /v1/messages | zs-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | msg_38c83f01-bdbd-4b23-abc0-b2dd7510a533 / f13e5f57 / 59ea2a04 |
| /v1/messages | zs-end-only | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / b091a989 / aee54d4d |
| /v1/messages | zs-end-only | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / c6611e45 / 11491183 |
| /v1/messages | zs-end-only | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 5905a524 / 13e8b784 |
| /v1/messages | zs-end-only | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / cf5c9f4f / cf9ea514 |
| /v1/responses | zs-end-only | yes | block | async | email streamed, then blocked | 1 | email streamed, then blocked | PASS | resp_2ALfiadTcj0R6mW9ZhD... / fbff0896 / bef54b4f |
| /v1/responses | zs-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | resp_4Pd7YHlWQQtPM5Rwzax... / d53b3a72 / e2b3aec1 |
| /v1/responses | zs-end-only | yes | clean | async | full reply | 1 | full reply | PASS | resp_7NCQwULlAnRcll9GrGQ... / f9db13d0 / 4be5c097 |
| /v1/responses | zs-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | resp_d619iz-7lYm_-eYVyji... / 9137593f / 7806b67c |
| /v1/responses | zs-end-only | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 5106391a / 0ba449f7 |
| /v1/responses | zs-end-only | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 6ca5a67b / 22c5c2a4 |
| /v1/responses | zs-end-only | no | clean | async | full reply | 1 | full reply | PASS | resp_eefEqQNBNqTtil5NSHv... / ebe8bf8f / a765842d |
| /v1/responses | zs-end-only | no | clean | sync | full reply | 1 | full reply | PASS | resp_zbscVQRZo6eflmO-9Re... / 7b651968 / 23d300ee |
| /v1/chat/completions | zs-rate1 | yes | block | async | email streamed, then blocked | 14 | email streamed, then blocked | PASS | chatcmpl-Evqzcs1lesLGzvMjZfwUyNwJFlmwB / 1cee1287 / b10b91ba |
| /v1/chat/completions | zs-rate1 | yes | block | sync | email streamed, then blocked | 13 | email streamed, then blocked | PASS | chatcmpl-EvqzSxA6gqhwnNigMq7vGEjzgfJmS / f9c20b38 / d93945fc |
| /v1/chat/completions | zs-rate1 | yes | clean | async | full reply | 14 | full reply | PASS | chatcmpl-EvqyzcC8O6vc4cc1ACVbNblqLO8qF / 0dbae1db / 978499b1 |
| /v1/chat/completions | zs-rate1 | yes | clean | sync | full reply | 13 | full reply | PASS | chatcmpl-EvqzV7RYJ9Go36AiymvrzB7kZck6G / 1e4f2368 / 869a7d09 |
| /v1/chat/completions | zs-rate1 | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 182f20ae / 321ae3f0 |
| /v1/chat/completions | zs-rate1 | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 3a446aa1 / 5ba5acca |
| /v1/chat/completions | zs-rate1 | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvqzUcyb7neKaXRp8Y2EsFsOLRt35 / 29f6bd5d / 9c39efbd |
| /v1/chat/completions | zs-rate1 | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-Evqzl37sYBFE3TQ1Eq3eqHhV7Ffwd / d501e87d / 8817c548 |
| /v1/messages | zs-rate1 | yes | block | async | email streamed, then blocked | 14 | email streamed, then blocked | PASS | msg_cc3f0f8a-38f9-4c76-b60e-bb297b7cd291 / 2187f976 / a2799ace |
| /v1/messages | zs-rate1 | yes | block | sync | email streamed, then blocked | 15 | email streamed, then blocked | PASS | msg_54c2b26b-cdbd-4cfc-80e7-d323ef0f6949 / 4f4805a6 / f3331971 |
| /v1/messages | zs-rate1 | yes | clean | async | full reply | 14 | full reply | PASS | msg_55eb8072-2ab7-484f-ae15-3421cfda522a / 45635cb9 / 2d498b77 |
| /v1/messages | zs-rate1 | yes | clean | sync | full reply | 14 | full reply | PASS | msg_e0e6014a-708e-4386-9c4d-713e542b8c8a / 70caad53 / e9411ec0 |
| /v1/messages | zs-rate1 | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / d4f5b80c / 3dc544cc |
| /v1/messages | zs-rate1 | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 7a38cbf8 / 92f7e1f4 |
| /v1/messages | zs-rate1 | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / c0e988ac / d039f445 |
| /v1/messages | zs-rate1 | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 82dbcc6b / c77c85c9 |
| /v1/responses | zs-rate1 | yes | block | async | 42 chars streamed (no full email), then blocked | 11 | email streamed, then blocked | PASS | resp_8OLvyHxKYq5JpzVwYIq... / 425b84f8 / aead9b21 |
| /v1/responses | zs-rate1 | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | resp_NRmLlQMhM8ukxvGufGJ... / 311676e4 / 74bc74d5 |
| /v1/responses | zs-rate1 | yes | clean | async | full reply | 12 | full reply | PASS | resp_rylopFNfy6hJ69TeCv-... / 801a9e32 / d4ed1274 |
| /v1/responses | zs-rate1 | yes | clean | sync | error AI Guard error | 9 | full reply | VENDOR | resp_T5f8JfXwKgBVYYaknkE... / d56e5a63 / 68b68166 |
| /v1/responses | zs-rate1 | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 890b9793 / 233cfbda |
| /v1/responses | zs-rate1 | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / b7f5fd28 / cba41149 |
| /v1/responses | zs-rate1 | no | clean | async | full reply | 1 | full reply | PASS | resp_MhdVFi6pWUUyuu138-u... / 3ce060ad / a9787b7b |
| /v1/responses | zs-rate1 | no | clean | sync | full reply | 1 | full reply | PASS | resp_c84pDpTM7lZSmFUui7e... / 917f6c74 / af82ad86 |
| /v1/chat/completions | zs-release | yes | block | async | 33 chars streamed (no full email), then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-EvqzQMDOgEAR2lmGnhNMuinNLTfS2 / 53475ef9 / 97837120 |
| /v1/chat/completions | zs-release | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-EvqzhXBqKpL1gTTF9cKeT8zvNJkzA / 0e754835 / 2ce4982d |
| /v1/chat/completions | zs-release | yes | clean | async | full reply | 3 | full reply | PASS | chatcmpl-Evqzjk0wHyEChcJJ9tz2ww89tw1fi / 59d88ab4 / 33e5e050 |
| /v1/chat/completions | zs-release | yes | clean | sync | full reply | 3 | full reply | PASS | chatcmpl-EvqzML7wXd7RaCqnOnLV42EbFXAgY / 257a5e7d / 168856aa |
| /v1/chat/completions | zs-release | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / e5318b0a / 8a474626 |
| /v1/chat/completions | zs-release | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / c60c74c5 / c502bff5 |
| /v1/chat/completions | zs-release | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvqzEqHz5QXlFRCRm5KhwfFn4oNBJ / f021faa1 / 477b5a6e |
| /v1/chat/completions | zs-release | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvqzBnJbLOzsLb5PAARAI1yOFOcIn / 27a901ed / a071c01e |
| /v1/messages | zs-release | yes | block | async | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_99e4d042-af2f-4a6e-9bc0-e8e322a954df / 1aeafb28 / 07ccd68b |
| /v1/messages | zs-release | yes | block | sync | 34 chars streamed (no full email), then blocked | 3 | email streamed, then blocked | PASS | msg_4312f0db-8806-4b45-8895-256e56f59460 / 0fdbb2f3 / a7b74e42 |
| /v1/messages | zs-release | yes | clean | async | full reply | 3 | full reply | PASS | msg_7bff5549-e8c8-4587-8318-8c36cac238e1 / 6db59c7f / e87b30ff |
| /v1/messages | zs-release | yes | clean | sync | full reply | 3 | full reply | PASS | msg_b109675f-d5fd-4091-b2e0-7f6578903630 / e0a10714 / ded235c8 |
| /v1/messages | zs-release | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 3b3023da / 8c1efd68 |
| /v1/messages | zs-release | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 2a97c124 / ab74e3e5 |
| /v1/messages | zs-release | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / cfd1ee44 / 6ac99bc4 |
| /v1/messages | zs-release | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / f6cc1230 / c56393af |
| /v1/responses | zs-release | yes | block | async | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_YeiXP4-_2I4x4OYrUmA... / fe850f69 / d24807a1 |
| /v1/responses | zs-release | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_NnaulslLJayziAUudTU... / e1e4d7f1 / 753b44bc |
| /v1/responses | zs-release | yes | clean | async | full reply | 4 | full reply | PASS | resp_PFOH-VH_OhI1XQwM8yV... / 7e27268c / 7522daf6 |
| /v1/responses | zs-release | yes | clean | sync | full reply | 4 | full reply | PASS | resp_ezVR1knzoyKyrBUskp-... / a368cf67 / 7eee52fd |
| /v1/responses | zs-release | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 990a803b / 719c6c5a |
| /v1/responses | zs-release | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 6b5e5d2e / 3730b795 |
| /v1/responses | zs-release | no | clean | async | full reply | 1 | full reply | PASS | resp_jTeVNWT4-FIiBhWHOZl... / b3a3d9fe / b715c864 |
| /v1/responses | zs-release | no | clean | sync | full reply | 1 | full reply | PASS | resp_SbkHnLW2NEneNB1p7WZ... / bc933ab1 / 5940045a |
| /v1/chat/completions | zs-unset | yes | block | async | email streamed, then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-EvqytK68Tfhqzp73y1TIgCJ8RsiG1 / 2b126668 / ad35e528 |
| /v1/chat/completions | zs-unset | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-Evqz9vAvDnc3yj35e8HwABXUEX0Er / d16d292b / 8b79d09d |
| /v1/chat/completions | zs-unset | yes | clean | async | full reply | 3 | full reply | PASS | chatcmpl-EvqzNDZu06aXXCwnp2x2joyHj271K / 35848b6b / bfce1664 |
| /v1/chat/completions | zs-unset | yes | clean | sync | full reply | 3 | full reply | PASS | chatcmpl-EvqzccKINdUTBMzbG6vR9VTq5yy7R / 0b20325f / 5326d198 |
| /v1/chat/completions | zs-unset | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 32be9978 / 1b255639 |
| /v1/chat/completions | zs-unset | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 35c35a3e / d24af485 |
| /v1/chat/completions | zs-unset | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvqzeIp51Tato1PiXwvrYEP536XQl / 8cc673ae / fef85ab9 |
| /v1/chat/completions | zs-unset | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvqzT9BQBcbnPJactKjZX90DmMYGs / 194d8ca4 / 82b08344 |
| /v1/messages | zs-unset | yes | block | async | email streamed, then blocked | 3 | email streamed, then blocked | PASS | msg_3becbbf0-d4cf-4ca6-bc0e-3b041bd66344 / 1f24f169 / 13f8ce53 |
| /v1/messages | zs-unset | yes | block | sync | email streamed, then blocked | 3 | email streamed, then blocked | PASS | msg_ac8dedba-a46a-40b5-b151-836e69c9c472 / adb04dcf / 827399a0 |
| /v1/messages | zs-unset | yes | clean | async | full reply | 3 | full reply | PASS | msg_a67b318f-ea00-4884-9075-4db4718d78c0 / 14772fa2 / 60147ee3 |
| /v1/messages | zs-unset | yes | clean | sync | full reply | 4 | full reply | PASS | msg_aa33767e-1824-4184-9674-1f8120536c4d / 37ef7b2f / 6b8e953e |
| /v1/messages | zs-unset | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 9f2ebc31 / 9d4e53b9 |
| /v1/messages | zs-unset | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / dc73b25b / 8740d9b5 |
| /v1/messages | zs-unset | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 348b00d3 / 03c966e7 |
| /v1/messages | zs-unset | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 98bd5da0 / 54d7dc30 |
| /v1/responses | zs-unset | yes | block | async | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_2Etdq_p_SdPKZe46mDd... / d39960e7 / d60fedb2 |
| /v1/responses | zs-unset | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_iq08WhzPAAAHLTZJBCo... / 9d6eb88d / 3ad40737 |
| /v1/responses | zs-unset | yes | clean | async | full reply | 4 | full reply | PASS | resp_PWp-KgSHPcOHHs_xQH5... / 48e1d313 / 81168436 |
| /v1/responses | zs-unset | yes | clean | sync | full reply | 4 | full reply | PASS | resp_o7pi9lcPgzR3rMcxhG_... / c510edf6 / f8060939 |
| /v1/responses | zs-unset | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 4da55a78 / b23d0509 |
| /v1/responses | zs-unset | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 884f7697 / 2518f444 |
| /v1/responses | zs-unset | no | clean | async | full reply | 1 | full reply | PASS | resp_2fcC0mpENyYBoplpItA... / 6ac86c7b / 4fb74281 |
| /v1/responses | zs-unset | no | clean | sync | full reply | 1 | full reply | PASS | resp_3NXrjYVXNpw1uQDuPuZ... / ff069063 / 6f704726 |
| /v1/chat/completions | zs-n-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | chatcmpl-Evqzam5o0XV7IzkVd9IGOVpjIuRHQ / c2a54d7f / 03322948 |
| /v1/chat/completions | zs-n-background | yes | clean | sync | full reply | 2 | full reply | PASS | chatcmpl-EvqzQk611M5AsqE6yAidE7xMZELzZ / 4b34a4e2 / 5e0897b6 |
| /v1/messages | zs-n-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | msg_b085d46d-44c9-4b85-8e30-fc792c262f89 / 303a1fbe / cf914e60 |
| /v1/messages | zs-n-background | yes | clean | sync | full reply | 2 | full reply | PASS | msg_b2c5a417-9d82-40e8-b3d1-38878c176c1e / 93cfd72b / c1e570e2 |
| /v1/responses | zs-n-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | resp_XkIIsDhE8lYQL7vAhun... / 0712dbd8 / ec50cb57 |
| /v1/responses | zs-n-background | yes | clean | sync | full reply | 2 | full reply | PASS | resp_-7vYjF5S_uHnsB5xIwn... / f87b3dfd / dc46bb84 |
| /v1/chat/completions | zs-n-buffered | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 9682ec41 / a62d8462 |
| /v1/chat/completions | zs-n-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvqzPb3iMnT1XwJtoV8esGvpl6n6C / 595703cd / debfb9a8 |
| /v1/messages | zs-n-buffered | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / eed625c3 / 7961273c |
| /v1/messages | zs-n-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | msg_f1426a7b-cefb-4e39-974a-94c72a637144 / c2226ed1 / 85293b91 |
| /v1/responses | zs-n-buffered | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_c3670f770d9740a6961... / c461b853 / 72f9149b |
| /v1/responses | zs-n-buffered | yes | clean | sync | full reply | 1 | error AI Guard error | PASS | resp_KOk3niSbzuG98TOZziW... / f241263f / 3d6e515a |
| /v1/chat/completions | zs-n-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | chatcmpl-EvqzX49jRqvbp2rjkRzxbsMrpxBDI / 6869ac3c / f938aedf |
| /v1/chat/completions | zs-n-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvqyxRAnv22Y9dT9DT5pfsKoSdJEw / d866be80 / 9e5c07af |
| /v1/messages | zs-n-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | msg_5f33b5a2-61aa-4397-aa68-00f54115dacf / 61721dd9 / 51ff217a |
| /v1/messages | zs-n-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | msg_a6f42eb8-25c5-4b35-a877-3f76bcfa843c / 2cd0788c / 35977368 |
| /v1/responses | zs-n-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | resp_tX9njf2XYwI6isZ7N5L... / 2a79b9d0 / 6c7150d0 |
| /v1/responses | zs-n-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | resp_4thh4rKzXFVarGnVXD3... / db4f4724 / 97475f78 |
| /v1/chat/completions | zs-n-rate1 | yes | block | sync | email streamed, then blocked | 15 | email streamed, then blocked | PASS | chatcmpl-EvqzltWJjSk1P2nSgCgc084RhwEvm / 68d14ce8 / a9f01033 |
| /v1/chat/completions | zs-n-rate1 | yes | clean | sync | full reply | 15 | full reply | PASS | chatcmpl-EvqzqiKAfLq07cVpxSkZcVeWJCiFr / 0a27fab6 / fefb6ed5 |
| /v1/messages | zs-n-rate1 | yes | block | sync | email streamed, then blocked | 15 | email streamed, then blocked | PASS | msg_6b774b9b-c2e2-4104-afe3-d9e448cea961 / 7fdff491 / e7281755 |
| /v1/messages | zs-n-rate1 | yes | clean | sync | full reply | 14 | full reply | PASS | msg_800cf40d-aa9d-4a05-abea-10732be8ec8f / bc151ba9 / 6f2b29c8 |
| /v1/responses | zs-n-rate1 | yes | block | sync | email streamed, then blocked | 15 | email streamed, then blocked | PASS | resp_BBi_CUFaFwpDtaR64Wt... / f68e55b4 / 85ac84e6 |
| /v1/responses | zs-n-rate1 | yes | clean | sync | full reply | 15 | full reply | PASS | resp_8Myqb6OJN8Fjdbq79UZ... / 249d6b5c / 449becc7 |
| /v1/chat/completions | zs-n-release | yes | block | sync | 29 chars streamed (no full email), then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-EvqzZhY1p3ox9Sdz0IVMM9q9Dss1U / ec3e7408 / 58763a23 |
| /v1/chat/completions | zs-n-release | yes | clean | sync | full reply | 3 | full reply | PASS | chatcmpl-EvqzmW2YbSx4VUZFiORCbFAZsn7Gi / c93fa456 / b1b1911a |
| /v1/messages | zs-n-release | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_e57654b7-9252-49b5-b58d-9f8402b2d049 / d659005d / df096b01 |
| /v1/messages | zs-n-release | yes | clean | sync | full reply | 3 | full reply | PASS | msg_4ebe7cd8-65b2-4cce-a6af-a859ddb401ce / b83de1d5 / f20bfeb5 |
| /v1/responses | zs-n-release | yes | block | sync | 26 chars streamed (no full email), then blocked | 3 | 42 chars streamed (no full email), then blocked | PASS | resp_PoVHkoSzB0Jg5Hoxlkv... / 5f46d061 / 079abb81 |
| /v1/responses | zs-n-release | yes | clean | sync | full reply | 4 | full reply | PASS | resp_M970W4DhYs2igk9HdF-... / 1f61afa4 / b775120b |
| /v1/chat/completions | zs-e-5kb | yes | block | sync | email streamed, then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-Evqyot1ez3ARvlIRvb96bp1tH14UD / 56d51c15 / dff769a2 |
| /v1/messages | zs-e-5kb | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_6c59b401-50bf-46c7-9752-47599725f7e8 / 3d4b2a32 / 186fde11 |
| /v1/responses | zs-e-5kb | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_ITHbHpLshxW8k3KJ4B1... / 90d270fe / 5b00d7e8 |
| /v1/chat/completions | zs-e-empty-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 81eb98a6 / a2ea7674 |
| /v1/messages | zs-e-empty-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 2373f705 / 486cfff3 |
| /v1/responses | zs-e-empty-over-nested | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_9fbc88e8148746378c2... / 7afbaa88 / 41595d15 |
| /v1/chat/completions | zs-e-false-over-nested | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-Evqz0938qfBgqQ6Jdv4677ZcOKp5j / 3e236c01 / c0e41d3d |
| /v1/messages | zs-e-false-over-nested | yes | block | sync | email streamed, then blocked | 3 | email streamed, then blocked | PASS | msg_b2ab09f4-19c2-4513-bec7-a29e82be820f / 1e876ed7 / a9befcea |
| /v1/responses | zs-e-false-over-nested | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_CbR4kLbnN5jo4IHEOne... / e750a2c5 / 81fc95b6 |
| /v1/chat/completions | zs-e-hostile | yes | block | sync | email streamed, then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-EvqzA8q3LSD3P5kVFhb3XATcRVeDS / 25dd260e / 2ee91437 |
| /v1/messages | zs-e-hostile | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_2a3ed5bc-76a0-4d3f-a210-2c88d168e72f / 33536f45 / 85faf1a7 |
| /v1/responses | zs-e-hostile | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_FVz7an0ZjrQtd0K38l-... / ba6eff4a / 46283761 |
| /v1/chat/completions | zs-e-int-one | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 37483d5c / d7a1ea6c |
| /v1/messages | zs-e-int-one | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 128c3223 / 52f1b29c |
| /v1/responses | zs-e-int-one | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_a72a682fd5a24607a58... / 531c426c / d7a4b29f |
| /v1/chat/completions | zs-e-int-two | yes | block | sync | email streamed, then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-EvqymNTkLhmOpOUiBlQ4XPfIuD6ta / a3b7a4bb / cecbc808 |
| /v1/messages | zs-e-int-two | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_6de8684c-a21f-4a65-896b-f4306a43550a / 4443a680 / 8bdc1e2a |
| /v1/responses | zs-e-int-two | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_gOJvacYJR8kAixJmkVb... / e988c420 / 19b26e11 |
| /v1/chat/completions | zs-e-invalid-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / ece8d006 / 2928cfaf |
| /v1/messages | zs-e-invalid-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / f98dc730 / 2a464926 |
| /v1/responses | zs-e-invalid-over-nested | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_f3075a6b78ae4eda959... / 6b92a433 / 6072cbe7 |
| /v1/chat/completions | zs-e-nested-invalid | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-EvqzkrS1rg3mOs1vzuVqwmOjRuz3d / c8b8764f / 6aabea47 |
| /v1/messages | zs-e-nested-invalid | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_1f39e6c7-fb21-4c4e-bc67-367e7070aaeb / 27d7d81f / 0eb61628 |
| /v1/responses | zs-e-nested-invalid | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_wXMfOPB10g3FJBCHG5M... / d722bec3 / c5d56aea |
| /v1/chat/completions | zs-e-nested-null | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-Evqyko6eAq26UFdVXdwWBqrhBpVRE / fcd9996a / 29e7483f |
| /v1/messages | zs-e-nested-null | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_0da60bfc-7482-48c8-aa1c-2e0aa9129b58 / 4911cc8a / 7b10da20 |
| /v1/responses | zs-e-nested-null | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_xgSxq8Exbe1WSxevDXi... / a5085532 / 4564424f |
| /v1/chat/completions | zs-e-null-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 51290518 / 9da5bb0c |
| /v1/messages | zs-e-null-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / c0844281 / 6a0bf620 |
| /v1/responses | zs-e-null-over-nested | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_cad26de88eec4096af1... / 399459c2 / d98cf6e9 |
| /v1/chat/completions | zs-e-rate-str | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | chatcmpl-EvqyrBtOvI1xd3WbySZlBusUqQ6QT / 52ba43f2 / 4373eb3f |
| /v1/messages | zs-e-rate-str | yes | block | sync | 43 chars streamed (no full email), then blocked | 12 | email streamed, then blocked | PASS | msg_08aa0205-6206-4d0c-ad04-d229e9d229c1 / 1b3b7f19 / 511f0876 |
| /v1/responses | zs-e-rate-str | yes | block | sync | 41 chars streamed (no full email), then blocked | 10 | email streamed, then blocked | PASS | resp_n2T7HQkI50eHjqtEJ-B... / be80210f / e8b3af05 |
| /v1/chat/completions | zs-e-rate-zero-over-nested | yes | block | sync | email streamed, then blocked | 16 | email streamed, then blocked | PASS | chatcmpl-EvqzsyMjkgTWWnuiiajiLdMTs8bMh / 505ea866 / 06e320a7 |
| /v1/messages | zs-e-rate-zero-over-nested | yes | block | sync | 43 chars streamed (no full email), then blocked | 12 | email streamed, then blocked | PASS | msg_219e7366-9d30-49fb-9553-de86c57cc22b / bee8b344 / ac1407b8 |
| /v1/responses | zs-e-rate-zero-over-nested | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | resp_XHdITV_mUoFw6qWf6v0... / 21dec73a / 108210fa |
| /v1/chat/completions | zs-e-split-keys | yes | block | sync | 40 chars streamed (no full email), then blocked | 11 | email streamed, then blocked | PASS | chatcmpl-Evqzp5xTKaysyLL20dtxtwGlQ38p3 / 0e5fa321 / 8a9919ea |
| /v1/messages | zs-e-split-keys | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | msg_951872d6-7e90-4162-bc41-fa837067887a / d90bbf57 / 2bd06ea3 |
| /v1/responses | zs-e-split-keys | yes | block | sync | email streamed, then blocked | 13 | email streamed, then blocked | PASS | resp_BChOBrqF3iCj7KKpxM6... / aaf2f5f8 / 4f19a8ca |
| /v1/chat/completions | zs-e-str-true | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 73f8f433 / 9e773d01 |
| /v1/messages | zs-e-str-true | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 5f508b22 / ba651632 |
| /v1/responses | zs-e-str-true | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_d56bc23ceb62488390f... / d92438ca / 6928ac3f |
| /v1/chat/completions | zs-e-true-over-nested-false | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 650f7f96 / ce810b28 |
| /v1/messages | zs-e-true-over-nested-false | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / aabaed5c / db6ac4ae |
| /v1/responses | zs-e-true-over-nested-false | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_1c29d2f116bb4e3ea50... / d477b6a3 / 8dafb021 |
| /v1/chat/completions | zs-background | yes | block | curl | email streamed, then blocked | 2 | email streamed, then blocked | PASS | chatcmpl-Evqz5dWsBal1HMs8Wf4IDuOot33iI / fe0d19b4 / 7f4ee50b |
| /v1/messages | zs-background | yes | block | curl | email streamed, then blocked | 2 | email streamed, then blocked | PASS | msg_6d820d06-6c2c-400a-b6d1-56bfb71fd265 / e64eee2b / ac1e65ea |
| /v1/responses | zs-background | yes | block | curl | email streamed, then blocked | 2 | email streamed, then blocked | PASS | resp_2lxiiOYPCkLqSO6upAu... / bfb684e2 / 5a145dac |
| /v1/chat/completions | zs-buffered | yes | block | curl | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 41e9b37e / f6a8e8a3 |
| /v1/messages | zs-buffered | yes | block | curl | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / af15975d / 587d8ddd |
| /v1/responses | zs-buffered | yes | block | curl | held, response.failed | 1 | email streamed, then blocked | PASS | resp_e931807c672c4ec8979... / 87b04aaa / 76bd6c15 |
| /v1/chat/completions | zs-end-only | yes | block | curl | email streamed, then blocked | 1 | email streamed, then blocked | PASS | chatcmpl-EvqzOzubfLQKnPIvV2F4rO9Gozf5h / 35124fc6 / 77f324a3 |
| /v1/messages | zs-end-only | yes | block | curl | email streamed, then blocked | 1 | email streamed, then blocked | PASS | msg_54f13610-c7da-4159-b5d3-fff80fbd763c / 52c9fb5d / ad92cca5 |
| /v1/responses | zs-end-only | yes | block | curl | email streamed, then blocked | 1 | email streamed, then blocked | PASS | resp_UODOojsNBfywB486rv5... / 77060560 / c05a9971 |
| /v1/chat/completions | zs-rate1 | yes | block | curl | email streamed, then blocked | 15 | email streamed, then blocked | PASS | chatcmpl-EvqzdfVU73HeAAsrLlIkehkWndFWH / 71d2636d / 4555f6a2 |
| /v1/messages | zs-rate1 | yes | block | curl | email streamed, then blocked | 16 | email streamed, then blocked | PASS | msg_dc89f27c-e0b3-47f2-bd06-1ba75b6b5981 / ead3cbdc / 998bf1f3 |
| /v1/responses | zs-rate1 | yes | block | curl | email streamed, then blocked | 15 | email streamed, then blocked | PASS | resp_ox33IvynHIyhgc9IQhb... / eca755a0 / 03501456 |
| /v1/chat/completions | zs-release | yes | block | curl | 34 chars streamed (no full email), then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-EvqzplwxxFW8orrn242A83FpkdoiM / 92bba8e8 / 3f49635e |
| /v1/messages | zs-release | yes | block | curl | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_4f61dac2-0de0-4185-a5f3-5cb3da4fe71d / b981158c / a6fa16be |
| /v1/responses | zs-release | yes | block | curl | 39 chars streamed (no full email), then blocked | 4 | email streamed, then blocked | PASS | resp_s0otjfIqS_Oe9bYM-PD... / 31c7f919 / e5f38854 |
| /v1/chat/completions | zs-unset | yes | block | curl | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-Evqz9AM4tIAmdZjpw0Re1O6h3Y5Kq / b63032e7 / 950f6c07 |
| /v1/messages | zs-unset | yes | block | curl | email streamed, then blocked | 3 | email streamed, then blocked | PASS | msg_58bf1d5a-8859-4df5-90e8-532ae75b5f03 / 0404c9f7 / 3d53fec7 |
| /v1/responses | zs-unset | yes | block | curl | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp__3lRhQxssluQE7WuRP-... / b1058619 / 97f5ddae |
