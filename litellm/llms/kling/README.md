# Kling video generation

Set `KLING_AI_API_KEY` to a developer API key from Kling or pass `api_key` on each SDK call. The API base defaults to `https://api-singapore.klingai.com`. Set `api_base` to override it.

## Python SDK

```python
import time

import litellm

video = litellm.video_generation(
    model="kling/kling-4.5-preview",
    prompt="A paper boat moves across a still pond.",
    seconds="3",
    resolution="480p",
)
for _ in range(120):
    if video.status in ("completed", "failed"):
        break
    time.sleep(5)
    video = litellm.video_status(video_id=video.id)
if video.status == "completed":
    with open("boat.mp4", "wb") as output:
        output.write(litellm.video_content(video_id=video.id))
else:
    print(video.id, video.status, video.error)
```

Use `avideo_generation`, `avideo_status` and `avideo_content` for the async equivalents. Keep the full ID LiteLLM returns for polling and downloads.

For [image to video](https://kling.ai/document-api/api/video/4-5-preview/image-to-video), add `input_reference` with a URL or an open PNG or JPEG file. To provide both ends of a clip, use `frame_images` instead.

```python
video = litellm.video_generation(
    model="kling/kling-4.5-preview",
    prompt="A paper boat drifts to the opposite bank.",
    seconds="3",
    resolution="480p",
    frame_images=[
        {"type": "image_url", "frame_type": "first_frame", "image_url": {"url": first_url}},
        {"type": "image_url", "frame_type": "last_frame", "image_url": {"url": last_url}},
    ],
)
```

## Gateway

```yaml
general_settings:
  health_check_skip_disabled_background_models: true
model_list:
  - model_name: kling-video
    litellm_params:
      model: kling/kling-4.5-preview
      api_key: os.environ/KLING_AI_API_KEY
    model_info:
      disable_background_health_check: true
```

```sh
curl "$LITELLM_BASE_URL/v1/videos" \
  -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"kling-video","prompt":"A paper boat moves across a still pond.","seconds":"3","resolution":"480p"}'
```

Use the same gateway key for `GET /v1/videos/{id}` and `GET /v1/videos/{id}/content`. Video health checks can submit paid jobs, so the example disables background checks for this deployment and tells on-demand `GET /health` calls to skip disabled models.

## Duration, resolution and spend

Use whole seconds from 3 through 45. LiteLLM sends an explicit duration of **30 seconds** and a resolution of **1080p** when omitted. This overrides any duration in the prompt. For a short draft, set `seconds="3"` and `resolution="480p"`.

For [text to video](https://kling.ai/document-api/api/video/4-5-preview/text-to-video), use `aspect_ratio` or a supported `size` such as `1920x1080`. The first frame determines the ratio for image inputs. A frame request uses only the resolution from `size`.

LiteLLM estimates spend when Kling accepts a job, using the submitted duration and [list price](https://kling.ai/dev/model-release/kling-4-5-preview) for that resolution. Polling and downloads add no generation cost. This estimate does not reconcile later failures, prepaid packs or discounts. Kling error 1102 means the account needs funds and maps to HTTP 402. Throttling stays HTTP 429.
