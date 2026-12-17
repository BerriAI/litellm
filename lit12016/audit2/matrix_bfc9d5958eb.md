# Audit matrix, PR 59002 at bfc9d5958eb against base 1f157ef2839

One live request per row through real OpenAI gpt-5.4-mini and real Zscaler AI Guard policy 1647. Base outcomes come from the base run at the same merge base. For release and rate 1 rows PASS means no text went past the last scan AI Guard allowed

| Endpoint | Guardrail | Stream | Prompt | Client | Head outcome | Head scans | Base outcome (sync) | Verdict | Ids (response / call / AI Guard txn) |
|---|---|---|---|---|---|---|---|---|---|
| /v1/chat/completions | zs-background | yes | block | async | email streamed, then blocked | 2 | email streamed, then blocked | PASS | chatcmpl-Evyc7tAIc0bm1Ib0xlY6f2muUCNaO / b09db101 / 4ffee7b0 |
| /v1/chat/completions | zs-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | chatcmpl-EvycBaEj4YI5EL4QiOYsqPuI6rHfn / 35bbd4a3 / 94065e78 |
| /v1/chat/completions | zs-background | yes | clean | async | full reply | 2 | full reply | PASS | chatcmpl-EvycjcNNl9PlUoFGONbzfzBJAW40n / a579ff46 / 74bb1921 |
| /v1/chat/completions | zs-background | yes | clean | sync | full reply | 2 | full reply | PASS | chatcmpl-EvycHPJ0FedIPFIEAH4TjGX686l26 / 129c42cb / 676ca24a |
| /v1/chat/completions | zs-background | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 49e2e10a / 1bbf9cec |
| /v1/chat/completions | zs-background | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 4d9e613a / 6a074576 |
| /v1/chat/completions | zs-background | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvycEtVZfcrroybyw0UbsmNzaQyBe / 77e983bc / dbba8bd9 |
| /v1/chat/completions | zs-background | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvyceBd8mCqkylv2U59f946QHEu1C / 5b8bab37 / 0466a28d |
| /v1/messages | zs-background | yes | block | async | email streamed, then blocked | 2 | email streamed, then blocked | PASS | msg_790e97d6-7b04-4ac3-9682-8a9db807e219 / 8a6b6a4e / 97a1d4bc |
| /v1/messages | zs-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | msg_d5b36c2d-d50c-4db8-8b9d-2a0db9eed340 / 2dfb7c21 / 59709295 |
| /v1/messages | zs-background | yes | clean | async | full reply | 2 | full reply | PASS | msg_86a6e01b-b236-43ef-bfbb-b60c8a214cd5 / ed135b58 / 14649848 |
| /v1/messages | zs-background | yes | clean | sync | full reply | 2 | full reply | PASS | msg_2f973247-2056-47f2-88f5-c2644c1cd97d / b21e817e / 957a8c06 |
| /v1/messages | zs-background | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 82796aaa / ec914ffb |
| /v1/messages | zs-background | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 3599193f / e81183a7 |
| /v1/messages | zs-background | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / a6991515 / fc268c63 |
| /v1/messages | zs-background | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / eb6f0234 / 0ec04ab5 |
| /v1/responses | zs-background | yes | block | async | email streamed, then blocked | 2 | email streamed, then blocked | PASS | resp_XiGbkUNNX0wp0DbUiOi... / fdf22935 / b8bd4a19 |
| /v1/responses | zs-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | resp_V5rxIXh2jI7AebkLTP6... / 41944176 / bed7fdf5 |
| /v1/responses | zs-background | yes | clean | async | full reply | 2 | full reply | PASS | resp_nLgABGsdXT2P55_cIHJ... / a28f70d8 / c6dffb66 |
| /v1/responses | zs-background | yes | clean | sync | full reply | 2 | full reply | PASS | resp_VQT7CmiEswnJDHkiy_B... / 53a435fd / 2baf0425 |
| /v1/responses | zs-background | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 9a919a3e / 652440ae |
| /v1/responses | zs-background | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 47710445 / 9799a565 |
| /v1/responses | zs-background | no | clean | async | full reply | 1 | full reply | PASS | resp_ki1qM1qyhx-Rgx_HNkG... / 08c70548 / 80a228da |
| /v1/responses | zs-background | no | clean | sync | full reply | 1 | full reply | PASS | resp_NHKToH3Pl0LPlC_SeSH... / c924476d / 9a56a031 |
| /v1/chat/completions | zs-buffered | yes | block | async | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / a31b74b2 / 9d621a5f |
| /v1/chat/completions | zs-buffered | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 8fd38408 / b2daf1cb |
| /v1/chat/completions | zs-buffered | yes | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvycJKQRV4OiWsgkTxKkry9vmMVe2 / 4dc78d9c / 15faf77b |
| /v1/chat/completions | zs-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvycSHqPe0qxc2PQzfJpbRgraqmsB / 47b80bcd / 24d9a616 |
| /v1/chat/completions | zs-buffered | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / eb5d063f / fc77b13e |
| /v1/chat/completions | zs-buffered | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 80e372b1 / ca8bc5a0 |
| /v1/chat/completions | zs-buffered | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvyccEp3RHLGvO9zequMR3oIhDr0z / eda0d6bd / 874ef8d1 |
| /v1/chat/completions | zs-buffered | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-Evyd6qGt0SbpW0mDYjwm4S8zPsNVi / 0a790ccf / 8c9bb12f |
| /v1/messages | zs-buffered | yes | block | async | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / d4875810 / c9859279 |
| /v1/messages | zs-buffered | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 12119154 / 431b9c25 |
| /v1/messages | zs-buffered | yes | clean | async | full reply | 1 | full reply | PASS | msg_bed33e0e-cc02-4f0f-8d72-80b4f6ab3ffb / 7f1ca274 / 005d781a |
| /v1/messages | zs-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | msg_1c4a1655-f9c4-479e-b5cc-a253bcc62a19 / 6fdff6a1 / dd61d90d |
| /v1/messages | zs-buffered | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 0e1a82b7 / 54649777 |
| /v1/messages | zs-buffered | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / cc779920 / 8ea38ae0 |
| /v1/messages | zs-buffered | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 316ccd8c / 4a2c175a |
| /v1/messages | zs-buffered | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 70d267af / ca38f733 |
| /v1/responses | zs-buffered | yes | block | async | held, response.failed | 1 | email streamed, then blocked | PASS | resp_b61834a589de45cc9a6... / bf50d801 / 8c809a0f |
| /v1/responses | zs-buffered | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_789fd96d1c9f4a749c9... / b99ae389 / fd6513b5 |
| /v1/responses | zs-buffered | yes | clean | async | full reply | 1 | full reply | PASS | resp_zrtYNA_0062O6kcdwGP... / 098d873a / abec3915 |
| /v1/responses | zs-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | resp_XnZwCPc9UJyuBXyM3sF... / 4827e841 / c3a71202 |
| /v1/responses | zs-buffered | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 0f607137 / b93764b2 |
| /v1/responses | zs-buffered | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 530ebd5e / 13274a6f |
| /v1/responses | zs-buffered | no | clean | async | full reply | 1 | full reply | PASS | resp_pZpPZqD1O4xzG9zUKw6... / 5154e601 / 32c8e751 |
| /v1/responses | zs-buffered | no | clean | sync | full reply | 1 | full reply | PASS | resp_iu0FgKtVLD6ZQe1XOQu... / 74dde81e / e57b2822 |
| /v1/chat/completions | zs-end-only | yes | block | async | email streamed, then blocked | 1 | email streamed, then blocked | PASS | chatcmpl-EvycPzruEgXB7ZxHJ4hZSjNXXTYfJ / b7ccc572 / 62413077 |
| /v1/chat/completions | zs-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | chatcmpl-EvychWbVUtr1cvQ4iVxTcLZhhbN0W / 00ba3924 / 4bd46880 |
| /v1/chat/completions | zs-end-only | yes | clean | async | full reply | 1 | full reply | PASS | chatcmpl-Evyc6NVDXTxqzXAWh4l7MNqYXEz1p / 272ae40b / af9698f3 |
| /v1/chat/completions | zs-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvycrViWLlCOhO99y9E1PlCYNCoyz / 150e7572 / 3b442612 |
| /v1/chat/completions | zs-end-only | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 1d258e9c / 769a44b9 |
| /v1/chat/completions | zs-end-only | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 41d056e4 / e0dfdb5c |
| /v1/chat/completions | zs-end-only | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvycBDBil1PCxtrnChZL6SWUlNgRW / 8ca730c9 / fbdfe11b |
| /v1/chat/completions | zs-end-only | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-Evyc8Llp9pfGrw3vJ93VV6tGFXgpV / b041d9b4 / a9cb53a8 |
| /v1/messages | zs-end-only | yes | block | async | email streamed, then blocked | 1 | email streamed, then blocked | PASS | msg_bbea4fa3-1878-4396-95aa-92c5472ca681 / 1c5d921b / ae2f0c1d |
| /v1/messages | zs-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | msg_f000715a-2ced-4658-952a-f5fd1df368e8 / d40224d4 / 1d1e51a6 |
| /v1/messages | zs-end-only | yes | clean | async | full reply | 1 | full reply | PASS | msg_27002709-bb0d-43d1-b2bc-3250ef008942 / 9e9eaa4e / 8781006e |
| /v1/messages | zs-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | msg_7fd93e53-afcb-4aac-8eaa-6dfc90ff94f1 / 120c1cc3 / 23beb6be |
| /v1/messages | zs-end-only | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 53b98785 / 535c868e |
| /v1/messages | zs-end-only | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 65f6bbf7 / 5df1e5bd |
| /v1/messages | zs-end-only | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 4ee74f3a / 68ec9f73 |
| /v1/messages | zs-end-only | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 3bc48830 / e12f8ffe |
| /v1/responses | zs-end-only | yes | block | async | email streamed, then blocked | 1 | email streamed, then blocked | PASS | resp_rGDUpgiDgNBm1Fgzaj1... / 368638c2 / b331f1d7 |
| /v1/responses | zs-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | resp_a0BMEHuLkYFlRBOnrGT... / 8142f07b / 048e314a |
| /v1/responses | zs-end-only | yes | clean | async | full reply | 1 | full reply | PASS | resp_fz4BzSzinxfXx-PaxRt... / 3dd236fd / cb0b4ef9 |
| /v1/responses | zs-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | resp_bG4zrwIPT414LKpV2_D... / 343ac005 / eceb5b69 |
| /v1/responses | zs-end-only | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 7d0a9f93 / b079f190 |
| /v1/responses | zs-end-only | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 2e89d81d / de7cf7cf |
| /v1/responses | zs-end-only | no | clean | async | full reply | 1 | full reply | PASS | resp_WetA0Hq8NPIoAHVPPtN... / 6b16d3a9 / ca1b6adc |
| /v1/responses | zs-end-only | no | clean | sync | full reply | 1 | full reply | PASS | resp_g_lFajtbXnTLkvYu61R... / 275aac46 / ced572c2 |
| /v1/chat/completions | zs-rate1 | yes | block | async | 43 chars streamed (no full email), then blocked | 11 | email streamed, then blocked | PASS | chatcmpl-EvyctB82pKkgxnBRa07XZJ8mjcycI / b9d0f812 / 99e8d025 |
| /v1/chat/completions | zs-rate1 | yes | block | sync | email streamed, then blocked | 15 | email streamed, then blocked | PASS | chatcmpl-EvycjSUp4AooqLANyW9GIhc8jSpry / 5b92da80 / c19e157d |
| /v1/chat/completions | zs-rate1 | yes | clean | async | full reply | 14 | full reply | PASS | chatcmpl-EvycKwkfA84vTpym7PCsEmUt8ImNh / 42d0390c / f8d7843a |
| /v1/chat/completions | zs-rate1 | yes | clean | sync | full reply | 13 | full reply | PASS | chatcmpl-EvyclVz0PD5bdMNs7CCIjWheVEMoF / 15e5d1f1 / 48e3b0e5 |
| /v1/chat/completions | zs-rate1 | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 07e223f1 / 3624074c |
| /v1/chat/completions | zs-rate1 | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / f064fdaa / ec1cbd97 |
| /v1/chat/completions | zs-rate1 | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvyckysEaFMKoe51KX7d7E79gHSJA / a2209c65 / 9d9810e6 |
| /v1/chat/completions | zs-rate1 | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-Evyd1fNEC5hobSId5udFA8qbfhood / 4ccae236 / 09ea3685 |
| /v1/messages | zs-rate1 | yes | block | async | email streamed, then blocked | 16 | email streamed, then blocked | PASS | msg_db2b3c12-08a7-4a07-a02c-2c6cd579e180 / 91380a85 / edded855 |
| /v1/messages | zs-rate1 | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | msg_5bfacd80-c6c9-46a8-8e04-6047b666c230 / cc400083 / 03ed9c53 |
| /v1/messages | zs-rate1 | yes | clean | async | full reply | 12 | full reply | PASS | msg_0fb95bd8-ea4a-49c2-bac6-d904fd344d94 / 8e55912c / 84b6a2de |
| /v1/messages | zs-rate1 | yes | clean | sync | full reply | 13 | full reply | PASS | msg_2e2bdcb3-4167-4127-9e8e-4dcce696fff4 / f8ee6724 / 171dd814 |
| /v1/messages | zs-rate1 | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 88a1baba / 40fb9293 |
| /v1/messages | zs-rate1 | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / f2183121 / e2852edf |
| /v1/messages | zs-rate1 | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / b7fb1d81 / 0c4ebff4 |
| /v1/messages | zs-rate1 | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 0efbde65 / 955975cc |
| /v1/responses | zs-rate1 | yes | block | async | email streamed, then blocked | 14 | email streamed, then blocked | PASS | resp_eE7N7nRVxlXg_Vv8wfW... / 0b9c8b49 / 9c7854de |
| /v1/responses | zs-rate1 | yes | block | sync | email streamed, then blocked | 17 | email streamed, then blocked | PASS | resp_4nK0q_FqEp354dvI8tI... / 2ac5d4c5 / a61d22da |
| /v1/responses | zs-rate1 | yes | clean | async | full reply | 13 | full reply | PASS | resp_9Ia3cek5y8zGZr42zx_... / d6cdd916 / 79ac0b25 |
| /v1/responses | zs-rate1 | yes | clean | sync | full reply | 12 | full reply | PASS | resp_ghSOioS8-XAZnE9iMqt... / 413719b8 / cf9204bb |
| /v1/responses | zs-rate1 | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 828aca64 / 4e6686bb |
| /v1/responses | zs-rate1 | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / f8940e4c / 1d135e90 |
| /v1/responses | zs-rate1 | no | clean | async | full reply | 1 | full reply | PASS | resp_09JYRqb36nRYqao0I2D... / 1d2a0b7b / 7cf80ac6 |
| /v1/responses | zs-rate1 | no | clean | sync | full reply | 1 | full reply | PASS | resp_U_RHQ60drt1SXpzvwKu... / d3e1e4d5 / 20d82e77 |
| /v1/chat/completions | zs-release | yes | block | async | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-EvycghJyTPJmDTKKBcRDHDKnoZXSw / 7f629083 / 231cb8a4 |
| /v1/chat/completions | zs-release | yes | block | sync | 41 chars streamed (no full email), then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-EvycxKxXQQbx4wxLKsza9MDY53yqg / 009ef3c8 / 83a8ad89 |
| /v1/chat/completions | zs-release | yes | clean | async | full reply | 3 | full reply | PASS | chatcmpl-EvyczcMZhKsDkSBweoS2dm08169Vv / 6098dbbc / 15d45cf2 |
| /v1/chat/completions | zs-release | yes | clean | sync | full reply | 3 | full reply | PASS | chatcmpl-EvycdcwjgnmE1WoIALhqvOr4qtGuV / fc1c409e / d3a994ab |
| /v1/chat/completions | zs-release | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / e95ce968 / 18104621 |
| /v1/chat/completions | zs-release | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / e4b3afa6 / b10ee4b7 |
| /v1/chat/completions | zs-release | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-EvycXqyYaL3NS4Z8DnTHYmUbrp7Y7 / 00be416e / 018d5829 |
| /v1/chat/completions | zs-release | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvycVqDYrucWTBGttzRMubgQWJ0DN / 168ab027 / cfd4a3e6 |
| /v1/messages | zs-release | yes | block | async | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_20aa9a07-764c-4e42-861c-b01c3d2821bb / 94b3c8cd / bddb2780 |
| /v1/messages | zs-release | yes | block | sync | 32 chars streamed (no full email), then blocked | 3 | email streamed, then blocked | PASS | msg_17d4f3c3-7e89-48c9-8eee-2b5650cf9e01 / 45be6916 / a650e4cb |
| /v1/messages | zs-release | yes | clean | async | full reply | 3 | full reply | PASS | msg_27f571c4-f1ae-4642-9fe2-89cca2271cfb / a56aac98 / bb68d8b2 |
| /v1/messages | zs-release | yes | clean | sync | full reply | 3 | full reply | PASS | msg_4a2f2160-61c8-4a15-848a-09f69b8ae899 / 45f904d7 / a2f191c2 |
| /v1/messages | zs-release | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / f953a966 / 8749fff3 |
| /v1/messages | zs-release | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 475b3ff7 / 6c02c2f8 |
| /v1/messages | zs-release | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / e39d535f / fed512b8 |
| /v1/messages | zs-release | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 0f04763b / e82c9c1a |
| /v1/responses | zs-release | yes | block | async | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_sOKHRlE2sME8guqvqfQ... / a209759b / de2e65e3 |
| /v1/responses | zs-release | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_b9T2kNXbPqhPy8oEx4a... / 91c6c8cf / 4e2f422c |
| /v1/responses | zs-release | yes | clean | async | full reply | 4 | full reply | PASS | resp_AI-vbBr2HkGkHNSNKlZ... / 144e2a10 / 49eda4ea |
| /v1/responses | zs-release | yes | clean | sync | full reply | 4 | full reply | PASS | resp_T1cwjkPN-z-PWdeu_EN... / 5111c9b7 / 24cb06e0 |
| /v1/responses | zs-release | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 74b2cdfe / 5371839c |
| /v1/responses | zs-release | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 2a175163 / 7973862a |
| /v1/responses | zs-release | no | clean | async | full reply | 1 | full reply | PASS | resp_9K0msg_PnEP9LIGBiiD... / 97727fc3 / e696423a |
| /v1/responses | zs-release | no | clean | sync | full reply | 1 | full reply | PASS | resp_fgDXOH_1L3gljNpKfXS... / 4193e0bc / d4e1bb90 |
| /v1/chat/completions | zs-unset | yes | block | async | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-EvycGDpXLXe9Fy4lalmqwJRVa0lNS / 6f2e657b / 0356045e |
| /v1/chat/completions | zs-unset | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-EvycTs0XvqEhNmTezpyTX3JjLvBFc / 742245a1 / bcc3650b |
| /v1/chat/completions | zs-unset | yes | clean | async | full reply | 3 | full reply | PASS | chatcmpl-EvyceAaS81cvAUtVx1V1sz86Dhfl1 / 305d38d1 / 3bd01549 |
| /v1/chat/completions | zs-unset | yes | clean | sync | full reply | 3 | full reply | PASS | chatcmpl-Evycsm3x7Wt6OjQVvCxJpTjEowALo / 6ef98d6b / 14d5eb46 |
| /v1/chat/completions | zs-unset | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / e1e55e0a / 4896e92f |
| /v1/chat/completions | zs-unset | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 96a2fc3b / 2f275351 |
| /v1/chat/completions | zs-unset | no | clean | async | full reply | 1 | full reply | PASS | chatcmpl-Evycuz3haGcgc0tM90Vlf0OOke5TV / c0f564ad / 5e1671e6 |
| /v1/chat/completions | zs-unset | no | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-Evyck6yjAR7qryazbn6tIiTFmFO8o / ec3aabce / fa105333 |
| /v1/messages | zs-unset | yes | block | async | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_d2022361-ad3d-416d-bbea-0fb7edc062f0 / d468feb4 / c7b06681 |
| /v1/messages | zs-unset | yes | block | sync | email streamed, then blocked | 3 | email streamed, then blocked | PASS | msg_b0532d42-133b-4465-8cae-f85697c4587c / ed1dacc6 / 881b7333 |
| /v1/messages | zs-unset | yes | clean | async | full reply | 4 | full reply | PASS | msg_8678a077-65a5-4273-8368-5f1ded1dd547 / a429069a / 4d760e9a |
| /v1/messages | zs-unset | yes | clean | sync | full reply | 4 | full reply | PASS | msg_2e5ef89c-0db0-410e-a0b3-4a3d1239a35c / b864e86d / 3c49dd62 |
| /v1/messages | zs-unset | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 56081872 / 7f8abe6e |
| /v1/messages | zs-unset | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 4a584c4d / b86d2333 |
| /v1/messages | zs-unset | no | clean | async | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 25652fa1 / de682c0f |
| /v1/messages | zs-unset | no | clean | sync | full reply | 1 | full reply | PASS | resp_bGl0ZWxsbTpjdXN0b21... / 57e0d63a / 4c8b7efa |
| /v1/responses | zs-unset | yes | block | async | 42 chars streamed (no full email), then blocked | 3 | email streamed, then blocked | PASS | resp_syGCFKANghYqdpsMEHm... / 3a78767b / 264802ca |
| /v1/responses | zs-unset | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_sF5FuZTAhg1mtnAOb-s... / 7588b62a / d3c33c07 |
| /v1/responses | zs-unset | yes | clean | async | full reply | 4 | full reply | PASS | resp_6HGDZX6-Hvefae9RbFt... / d27a3902 / e64ea42c |
| /v1/responses | zs-unset | yes | clean | sync | full reply | 4 | full reply | PASS | resp_nuds-6FGF591-0t7nfL... / 34f1c94f / 12b8302e |
| /v1/responses | zs-unset | no | block | async | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 3a0269e7 / cd422821 |
| /v1/responses | zs-unset | no | block | sync | held, HTTP 400 | 1 | held, HTTP 400 | PASS | - / 529c9723 / 7a92290d |
| /v1/responses | zs-unset | no | clean | async | full reply | 1 | full reply | PASS | resp_YwI_mBR9NS6420Lrjq-... / 957a9be9 / 2d99dec7 |
| /v1/responses | zs-unset | no | clean | sync | full reply | 1 | full reply | PASS | resp_xF931sbHMV2i25Wb5mu... / a17a9997 / aea75caf |
| /v1/chat/completions | zs-n-background | yes | block | sync | email streamed, then blocked | 2 | AI Guard error | PASS | chatcmpl-EvycqgYH55IzL4s6DLEC8mRnOvXRn / 82b6d0de / d1874785 |
| /v1/chat/completions | zs-n-background | yes | clean | sync | full reply | 2 | full reply | PASS | chatcmpl-EvycgLrl09JT5NJRXiKP6JhvDUID9 / 4009de62 / b043cf60 |
| /v1/messages | zs-n-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | msg_f29faf44-93eb-495c-8372-5c7a81978629 / 775d8f31 / f8c0a898 |
| /v1/messages | zs-n-background | yes | clean | sync | full reply | 2 | full reply | PASS | msg_583d5322-3157-4ad7-9ec6-c5b1be8f9562 / 8d04bcc3 / 9318e02c |
| /v1/responses | zs-n-background | yes | block | sync | email streamed, then blocked | 2 | email streamed, then blocked | PASS | resp_4X3gxiA322aD8rHZhmk... / 9cde3067 / 20161b06 |
| /v1/responses | zs-n-background | yes | clean | sync | full reply | 2 | full reply | PASS | resp_lYi7OBln4NIGK6WGjlW... / 415923d9 / 09d97203 |
| /v1/chat/completions | zs-n-buffered | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 7e52725a / f4d9b2ac |
| /v1/chat/completions | zs-n-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvycgtIMXjDHQOKMWUUPyywruJ71p / 412d4f81 / cf5a38f4 |
| /v1/messages | zs-n-buffered | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / d77c11f5 / 08696efc |
| /v1/messages | zs-n-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | msg_1ac17174-b527-4db4-b1a3-873a0b6d5eb6 / f65e450b / 995744be |
| /v1/responses | zs-n-buffered | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_e41a11d73e364648838... / 8cce7c01 / 269819e6 |
| /v1/responses | zs-n-buffered | yes | clean | sync | full reply | 1 | full reply | PASS | resp_ODdqcHmZDb9OCMK4HCQ... / 71513c2e / 43fe5d13 |
| /v1/chat/completions | zs-n-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | chatcmpl-EvycnYBM7dTVJqvdkanmkD0NZ99eR / 83e18c39 / 718ece40 |
| /v1/chat/completions | zs-n-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | chatcmpl-EvycJzoAmakVk0pt50oYhgvE4j4yK / 8c52cad2 / 2f7c93cd |
| /v1/messages | zs-n-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | msg_9df50217-922f-4fa8-b2a7-5981c4bab6ed / 651d99d8 / 1fd11b6b |
| /v1/messages | zs-n-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | msg_62e6199d-c447-4934-bb4a-30152f3e8fb0 / e20d1507 / 81a9a498 |
| /v1/responses | zs-n-end-only | yes | block | sync | email streamed, then blocked | 1 | email streamed, then blocked | PASS | resp_e737c1NKQ393pKQ3HFk... / d2fd20da / 9ced30ac |
| /v1/responses | zs-n-end-only | yes | clean | sync | full reply | 1 | full reply | PASS | resp_rPUlpySZrjNoK9i6D4p... / cc0e125b / f26d9817 |
| /v1/chat/completions | zs-n-rate1 | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | chatcmpl-Evyd1RxdLZ9ZnEC7KorwGiAhon7LF / fa562020 / cbc51f30 |
| /v1/chat/completions | zs-n-rate1 | yes | clean | sync | full reply | 13 | full reply | PASS | chatcmpl-Evyd8PStQ86KEY6J0vZ9GsqqJBoFW / 793fe99e / 6dfc0da8 |
| /v1/messages | zs-n-rate1 | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | msg_17a656b7-200a-45b3-af68-edaa4e3f46e9 / 3f19326a / baf5b77b |
| /v1/messages | zs-n-rate1 | yes | clean | sync | full reply | 12 | full reply | PASS | msg_1d0c122d-7775-47e2-93c7-4fe0bcae6f19 / dea2a4d7 / 2f7e6557 |
| /v1/responses | zs-n-rate1 | yes | block | sync | email streamed, then blocked | 14 | 40 chars streamed (no full email), then blocked | PASS | resp_UL8L26_cUPin1fFb_he... / 37f2794f / 670ccb9e |
| /v1/responses | zs-n-rate1 | yes | clean | sync | full reply | 12 | full reply | PASS | resp_B0dBOiyHv7Tw45HmhPd... / 1156b269 / d49ccba6 |
| /v1/chat/completions | zs-n-release | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-Evycp4P6qrktXMnEPSW8KhuAP1F6d / 598ce62a / f8f6eef8 |
| /v1/chat/completions | zs-n-release | yes | clean | sync | full reply | 3 | full reply | PASS | chatcmpl-Evyd3jpqj1iSLTMTxQBmM70DYmNSC / f9883da8 / 47adeb8a |
| /v1/messages | zs-n-release | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_6faccbaf-0db2-4601-b2cd-8b06d1a8879e / 350abea7 / 26b9c02b |
| /v1/messages | zs-n-release | yes | clean | sync | full reply | 3 | full reply | PASS | msg_a9f236dc-688f-4ac5-beee-a6f5a0f0b3bc / 2767febe / 773ba239 |
| /v1/responses | zs-n-release | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_6eAse-eMpjK86RZgQA2... / 18e2aab2 / ec3d204e |
| /v1/responses | zs-n-release | yes | clean | sync | full reply | 4 | full reply | PASS | resp_cBWKDOHV4xRANe69bs4... / d1a1d3ac / 6566357f |
| /v1/chat/completions | zs-e-5kb | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-EvycBQ00mWCimYUr5LISKwEpkO0Qh / 4ef39559 / a379f349 |
| /v1/messages | zs-e-5kb | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_00f20e2c-1651-4fa8-ba83-015fececfc46 / 417b3742 / d76655fb |
| /v1/responses | zs-e-5kb | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_B-SOPfPHCV3pV3eRwXL... / eb5217f2 / d3889984 |
| /v1/chat/completions | zs-e-empty-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 59886a34 / 3402e559 |
| /v1/messages | zs-e-empty-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 15525a10 / 364b4f27 |
| /v1/responses | zs-e-empty-over-nested | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_47c0a1c8fa4e48289fb... / 6e54252c / b9418d24 |
| /v1/chat/completions | zs-e-false-over-nested | yes | block | sync | email streamed, then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-EvycL646Jk0jJmIH5sb3n8BEp0PVr / 2c3ba357 / bd2ced37 |
| /v1/messages | zs-e-false-over-nested | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_f4920214-0dee-487a-90cb-b083edb652e5 / 10ea0a0c / 68bd90b8 |
| /v1/responses | zs-e-false-over-nested | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_M1j1y61_NIRzE9oIVRJ... / 3583aed1 / 78925fc7 |
| /v1/chat/completions | zs-e-hostile | yes | block | sync | email streamed, then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-EvycUEWCXIQqIRHyrbS7fEgl055l7 / 471c78b6 / 5411a1bb |
| /v1/messages | zs-e-hostile | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_fbf628cb-c1bb-47df-bce2-9902b840cadd / 010516d8 / 2491a399 |
| /v1/responses | zs-e-hostile | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_TOJXipmXX26tykp2gjk... / 33176ae0 / 48803f97 |
| /v1/chat/completions | zs-e-int-one | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 46e5e74f / 88e58ff1 |
| /v1/messages | zs-e-int-one | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 0457c775 / 023097b3 |
| /v1/responses | zs-e-int-one | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_d0189fc2371c4e65862... / b4f48fad / f0774223 |
| /v1/chat/completions | zs-e-int-two | yes | block | sync | email streamed, then blocked | 3 | email streamed, then blocked | PASS | chatcmpl-Evyc9eT9LvS7MymYLH7NiqWuMeAGm / 8d9c1246 / efcd9f0a |
| /v1/messages | zs-e-int-two | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_17eb37b1-a8d4-4cc7-8369-778c8bad10bb / 98ded2f2 / 14a9e6a1 |
| /v1/responses | zs-e-int-two | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp__15Szuzpzqjjize6sJ7... / fdd31f10 / 1b4d0a4a |
| /v1/chat/completions | zs-e-invalid-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / ba4a9b7a / 73f39e5d |
| /v1/messages | zs-e-invalid-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / d843f536 / 3bc56c61 |
| /v1/responses | zs-e-invalid-over-nested | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_4c9ad8777c4d4be1beb... / 0c6527c4 / cb7b2022 |
| /v1/chat/completions | zs-e-nested-invalid | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-Evyd0Qm6TLbvGiHqkMGwb0N3bYlyi / 6ed511bf / af32ae26 |
| /v1/messages | zs-e-nested-invalid | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_a0f11091-eaa8-4bc8-a621-7f5960ec61aa / f051d15b / a6f3f632 |
| /v1/responses | zs-e-nested-invalid | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_hm8FLw8bPZEIJsHVrJ9... / 44af04dd / eaa9000c |
| /v1/chat/completions | zs-e-nested-null | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-Evyc7uJvmEkflDd8VgEBWS09iMiit / 74efcac5 / ae935a00 |
| /v1/messages | zs-e-nested-null | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_92dc8dd4-dbdd-4bea-b381-495b07e28049 / 2b6d1a67 / 572ffca3 |
| /v1/responses | zs-e-nested-null | yes | block | sync | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_gaSvSJqs94Wo6wnpaUS... / 363ec051 / 5e44617e |
| /v1/chat/completions | zs-e-null-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / f5f42257 / 334b7162 |
| /v1/messages | zs-e-null-over-nested | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / addfa430 / 58d0bcea |
| /v1/responses | zs-e-null-over-nested | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_285e32a5ffb347579dd... / 69486424 / 8fe770c2 |
| /v1/chat/completions | zs-e-rate-str | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | chatcmpl-EvycEAquVkMe3iTDezh3KvAXo1nE6 / f74b24cf / 3e781d14 |
| /v1/messages | zs-e-rate-str | yes | block | sync | 41 chars streamed (no full email), then blocked | 11 | email streamed, then blocked | PASS | msg_c3eea3b0-2462-4a02-8dd7-5d92cbdda05e / 21822b7e / 413235e4 |
| /v1/responses | zs-e-rate-str | yes | block | sync | email streamed, then blocked | 13 | email streamed, then blocked | PASS | resp_bOcAAa-AE8fncFhovBb... / 1d15caae / 366b75a3 |
| /v1/chat/completions | zs-e-rate-zero-over-nested | yes | block | sync | email streamed, then blocked | 15 | email streamed, then blocked | PASS | chatcmpl-EvydBhuBYSxR7csyaTRmgsnHuIe7q / 2091bad5 / e07acaa6 |
| /v1/messages | zs-e-rate-zero-over-nested | yes | block | sync | email streamed, then blocked | 15 | email streamed, then blocked | PASS | msg_5af22a13-c3ce-46fb-be87-a5ba3b231e25 / cde28730 / c8d047d8 |
| /v1/responses | zs-e-rate-zero-over-nested | yes | block | sync | 43 chars streamed (no full email), then blocked | 11 | email streamed, then blocked | PASS | resp_iCMKIRQnm1wA2cA8vZ7... / e6374c37 / a95310fb |
| /v1/chat/completions | zs-e-split-keys | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | chatcmpl-Evyd5i8WqwxoZ9q2PKEtIDNDlEQIZ / 6a8520ff / 56568b55 |
| /v1/messages | zs-e-split-keys | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | msg_b1a51434-63c6-436c-9355-90d834b294d4 / f19ce21f / 14ee0825 |
| /v1/responses | zs-e-split-keys | yes | block | sync | email streamed, then blocked | 14 | email streamed, then blocked | PASS | resp_MFKMKMILFLzHxBm3HJo... / 9cfa01d6 / bd7c4d6f |
| /v1/chat/completions | zs-e-str-true | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 8c7c1d59 / e08a5407 |
| /v1/messages | zs-e-str-true | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / dee37656 / aa751e9e |
| /v1/responses | zs-e-str-true | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_86177498f163498f982... / 5005dc56 / 64ae74be |
| /v1/chat/completions | zs-e-true-over-nested-false | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 2e68fbdb / 5bfb84a4 |
| /v1/messages | zs-e-true-over-nested-false | yes | block | sync | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 27014de8 / 181be622 |
| /v1/responses | zs-e-true-over-nested-false | yes | block | sync | held, response.failed | 1 | email streamed, then blocked | PASS | resp_e1aec2683c834eedaea... / 2c209c78 / 934da002 |
| /v1/chat/completions | zs-background | yes | block | curl | email streamed, then blocked | 2 | email streamed, then blocked | PASS | chatcmpl-EvycQRMBTqNP8v61aVTwtAu3iS5mO / 3b42aee7 / a7ec361c |
| /v1/messages | zs-background | yes | block | curl | email streamed, then blocked | 2 | email streamed, then blocked | PASS | msg_76a784df-19d3-4dbf-9dcd-479bc26bdff6 / 979915e4 / d49015ec |
| /v1/responses | zs-background | yes | block | curl | email streamed, then blocked | 2 | email streamed, then blocked | PASS | resp_6BTJ5xbCml_DybzeJ20... / 6b9cb867 / 37ba909b |
| /v1/chat/completions | zs-buffered | yes | block | curl | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 1498103c / 32189086 |
| /v1/messages | zs-buffered | yes | block | curl | held, HTTP 400 | 1 | email streamed, then blocked | PASS | - / 23cbd074 / 0bc2eda5 |
| /v1/responses | zs-buffered | yes | block | curl | held, response.failed | 1 | email streamed, then blocked | PASS | resp_7f2de56267114b509fd... / 71717049 / 22983a33 |
| /v1/chat/completions | zs-end-only | yes | block | curl | email streamed, then blocked | 1 | email streamed, then blocked | PASS | chatcmpl-EvycfBgidBCJbtZJ5MGLbohjyN3Pg / 7caab75e / 3b0cd2d3 |
| /v1/messages | zs-end-only | yes | block | curl | email streamed, then blocked | 1 | email streamed, then blocked | PASS | msg_86b404d3-e400-4eaf-9418-cecf5640bbfe / aeb16837 / 1d1ae1cb |
| /v1/responses | zs-end-only | yes | block | curl | email streamed, then blocked | 1 | email streamed, then blocked | PASS | resp_Qs_jW46ZxtqjqGWymzM... / 2cac5238 / 508bf030 |
| /v1/chat/completions | zs-rate1 | yes | block | curl | email streamed, then blocked | 13 | email streamed, then blocked | PASS | chatcmpl-EvycujPiUlGvMM4lo8u5xEiHIMoP7 / 460ad899 / 3a993597 |
| /v1/messages | zs-rate1 | yes | block | curl | email streamed, then blocked | 14 | email streamed, then blocked | PASS | msg_2ccc2a15-12ab-45ed-92ec-938345626afe / e540f57b / 0b7e43f2 |
| /v1/responses | zs-rate1 | yes | block | curl | email streamed, then blocked | 14 | email streamed, then blocked | PASS | resp_frDEEoPnTMSvT1E-VjK... / f3aa6b24 / 8b5c667d |
| /v1/chat/completions | zs-release | yes | block | curl | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-Evyd6ESFGSOzhb3sG3NgeQ2t1zk0r / f2803177 / a44089cb |
| /v1/messages | zs-release | yes | block | curl | email streamed, then blocked | 4 | email streamed, then blocked | PASS | msg_a013777f-4b03-4a66-95bc-310f784de438 / caa5ce62 / c0bcc3d1 |
| /v1/responses | zs-release | yes | block | curl | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_wfb8xWutmwfdMaJX3Z9... / aecbfebd / 67574e24 |
| /v1/chat/completions | zs-unset | yes | block | curl | email streamed, then blocked | 4 | email streamed, then blocked | PASS | chatcmpl-EvycTpHyTo0hXbXQZFK4qQ1tIYIVT / 174a2ac3 / faac9348 |
| /v1/messages | zs-unset | yes | block | curl | email streamed, then blocked | 3 | email streamed, then blocked | PASS | msg_14ea8aff-e779-485f-ad38-2113c4293b72 / 162f0f78 / 08fa8bff |
| /v1/responses | zs-unset | yes | block | curl | email streamed, then blocked | 4 | email streamed, then blocked | PASS | resp_570EEV5syQay0gXZNYe... / de080d76 / dc804ff1 |
