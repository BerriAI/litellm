# Memory v2

Memory v2 gives agents personal, team and organization knowledge across conversations. Start with the PostgreSQL database your gateway already uses. Keyword search works without S3, an embedding model or a vector extension.

## Upgrade the gateway

1. Choose a gateway build that includes Memory v2. This change is under review. Back up the database and use your regular LiteLLM upgrade process.
2. Apply the bundled `20261217000000_scoped_memory` migration before serving v2 traffic. Normal gateway startup runs Prisma migrations when schema updates are enabled. If you use `DISABLE_SCHEMA_UPDATE`, run the migration job for the new build first. Check that it completed successfully.
3. Finish upgrading every worker before enabling clients. Older workers lack the v2 routes and the v1 filter for scoped rows. If you roll back, stop v2 writes and keep old administrative memory readers offline until scoped rows are isolated.
4. In the LiteLLM dashboard, open **Memory → Memory settings** as a gateway administrator. Check that facts and permissions use PostgreSQL and the search mode is **Keyword search**. This panel shows the configuration. Use the test below to verify that storage works.

The migration adds five fields to `LiteLLM_MemoryTable`. The audience is stored in `scope` and `scope_id`. Optional semantic search uses `embedding_model` and either the local `embedding` array or a remote `vector_key`. The lookup index covers scope, scope ID and update time. Schedule a quiet period for a large table. The index build can block writes, and the migration has a 10-second lock wait limit.

Existing `/v1/memory` clients keep their key-value API. Existing rows have no v2 scope and stay in v1. There is no automatic conversion because a v1 item can belong to both a user and a team. To bring an item over, review its audience and save it explicitly in v2. A v2 fact is never returned by the upgraded v1 API.

## Two-minute demo

Connect a client to the gateway’s `/mcp` endpoint as a gateway user with MCP access. Select **LiteLLM Knowledge** if the client asks which tools to use. In Moyai, sign in with the same LiteLLM account and open a private chat. Older gateways need an upgrade before Moyai can use Knowledge.

1. Say “Remember that I prefer brief summaries.” Confirm that the assistant saved it for you.
2. Say “Add to org knowledge that our Friday meeting is called Launch Review.” If prompted, select the organization.
3. Open a new chat and ask “What kind of summaries do I prefer, and what is our Friday meeting called?” Check for both answers.
4. In Moyai, open **Settings → Knowledge**. Check the personal and organization filters. Change the preference, then repeat the question in another new chat.
5. Ask another organization member to look up the meeting and your preference. They should find only the meeting.

## Use the API

The HTTP API and MCP tools use the same facts and membership checks. Use a user-bound gateway key. Each save defaults to personal. Use `scope` set to `team` or `org` for shared knowledge. If you belong to more than one matching group, use its `scope_id` from a search response.

| Action | HTTP | MCP |
| --- | --- | --- |
| Save a fact | `POST /v2/memory` | `save_knowledge` |
| Search or list recent facts | `GET /v2/memory` | `search_knowledge` |
| Read a fact by ID | `GET /v2/memory/{id}` | Use the search results |
| Correct a fact | `PATCH /v2/memory/{id}` | `update_knowledge` |
| Forget a fact | `DELETE /v2/memory/{id}` | `delete_knowledge` |

Set `LITELLM_PROXY_API_BASE` to the gateway root and provide `LITELLM_PROXY_API_KEY` through your secret manager. Run this example with Python and HTTPX.

```python
import os
import httpx

with httpx.Client(
    base_url=os.environ["LITELLM_PROXY_API_BASE"],
    headers={"Authorization": "Bearer " + os.environ["LITELLM_PROXY_API_KEY"]},
) as gateway:
    saved = gateway.post("/v2/memory", json={"content": "I prefer brief summaries."})
    saved.raise_for_status()
    fact_id = saved.json()["id"]
    found = gateway.get("/v2/memory", params={"query": "summaries"})
    found.raise_for_status()
    assert any(entry["id"] == fact_id for entry in found.json()["entries"])
    gateway.delete(f"/v2/memory/{fact_id}").raise_for_status()
```

Omit the query to list recent facts and available spaces. Use `next_offset` as the next request’s `offset`. The author and current administrators of a shared scope can edit or delete its facts. An edit preserves the audience.

## Enable semantic search

Choose an embedding deployment in the gateway’s model list that can process private memory text. Add its model name under `litellm_settings` in your gateway config and restart the workers.

```yaml
litellm_settings:
  memory_embedding_model: memory-embeddings
```

Replace `memory-embeddings` with your deployment name. The gateway embeds new and edited facts once and stores the vectors in PostgreSQL. Each nonempty semantic query embeds the query text. To try it, save “Use brief summaries” and search for “concise recaps.” For a keyword-only query, set `semantic` to `false`.

## Use Amazon S3 Vectors for a larger collection

Choose this option before saving facts if you expect a large shared collection. PostgreSQL still stores the facts and enforces membership. S3 Vectors receives normalized vectors, random keys and a hash of the scope and model. Treat the index as sensitive data.

1. Use a current AWS CLI with the `s3vectors` command. Set `AWS_DEFAULT_REGION` to a supported region for both the CLI and the gateway. Choose a dedicated vector bucket and index. Set the dimension to the output size of your embedding deployment.

   ```sh
   export BUCKET="example-memory-vectors"
   export DIMENSIONS=1536
   aws s3vectors create-vector-bucket --vector-bucket-name "$BUCKET"
   aws s3vectors create-index --vector-bucket-name "$BUCKET" --index-name facts \
     --data-type float32 --dimension "$DIMENSIONS" --distance-metric cosine
   ```

2. Grant the gateway’s AWS role `s3vectors:PutVectors`, `s3vectors:QueryVectors`, `s3vectors:GetVectors` and `s3vectors:DeleteVectors` on the index. Keep the `space` metadata field filterable.

3. Add the bucket and index to the same settings block and restart the workers. Use the bucket name you chose above.

   ```yaml
   litellm_settings:
     memory_embedding_model: memory-embeddings
     memory_s3_vector_index: "example-memory-vectors:facts"
   ```

4. Save a new fact and repeat the paraphrase search. Check that the index contains a new key with the AWS CLI as an operator with `s3vectors:ListVectors` access.

   ```sh
   aws s3vectors list-vectors --vector-bucket-name "$BUCKET" --index-name facts --query 'length(vectors)'
   ```

If the model or index is unavailable, keyword search still works. Check the region, IAM permissions and embedding dimension. Re-save affected facts to index them after recovery. Switching models or indexes does not backfill older facts. Use a new index when changing dimensions.

Deleting a fact removes it from search immediately. If the cloud delete fails, an unreferenced vector can remain in the index. Check gateway warnings and remove orphaned vectors during maintenance.
