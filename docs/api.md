# Connect an AI app

Start a model in Spud Console. In your app, choose an OpenAI-compatible provider and copy the **/v1** address from **Dashboard**. Keep Spud running while you use the app.

| Field | What to enter |
| --- | --- |
| Base URL | The displayed address, usually `http://127.0.0.1:14938/v1` |
| Model ID | Select the model returned by `GET /v1/models` |
| API key | When required, use **Copy key** under **Server settings**. An automatically generated key changes on restart. |

The server supports `POST /v1/chat/completions` with JSON or streaming responses. Check readiness at `GET /health` on the same host and port. Support for other OpenAI endpoints varies. A separately launched `spud serve` uses port 8081 by default.

For a connection error, try **Open browser Chat** first, then check the address and key in your app. Keep the default local access for apps on the same PC. See [network access](../SECURITY.md) before enabling sharing.

## Image requests

Check the model's `vision` flag in `GET /v1/models`. Send PNG or JPEG data URLs in user messages. Browser Chat and the API accept as many images as the request, memory and context budgets permit. Each submitted conversation includes its image history. Allow room for text, image markers and the requested output. The default is `--vision-max-tokens 1080p`. Spud fits landscape images within 1920 × 1080 and portrait images within 1080 × 1920 before applying the model's patch grid. Small inputs keep their size apart from grid alignment and minimum patch counts. Nano also limits its long side to 1540 pixels.

Use `--vision-max-tokens native` for model-specific sizing without the Full HD fit, or give an integer from 8 to 16384 to bound merged visual tokens per image. For example, `--vision-max-tokens 256` restores the previous token budget. Every mode respects model limits. The table excludes separators, text and output tokens.

| Model | Visual tokens for a 1920 × 1080 screenshot | Native budget |
| --- | ---: | ---: |
| Qwen4 | 2040 | 16384 |
| Muse | 2691 | 4096 |
| Nano | 1705 | 3025 |

Larger grids use more memory and time. An image can exceed GPU workspace even if it fits in the context. Reduce the token budget or increase the prefill workspace in that case. Spud does not silently switch an encoder to CPU.

With a vision model registered, the JSON body limit defaults to 64 MiB, including Base64 expansion. Set `spud serve --vision-request-mib` to a value from 1 to 256. The models list reports the effective `max_request_bytes`. Oversized requests return HTTP 413. A shared 256 MiB admission budget covers incoming and queued payloads. A busy server may return HTTP 429 until earlier requests finish.

Each image must fit within 8,192 pixels per side and 16,777,216 source pixels. Resized RGB pixels and estimated projected embeddings share a 512 MiB budget per turn. Reduce the image sizes or shorten the history if the request does not fit. Spud does not silently discard older images.

The active Muse or Nano worker can move previously projected images into the next turn, including reordered attachments. It matches exact data URLs within the same workspace, projector and sizing configuration. Unused entries are evicted under the turn memory budget. Reusing the projection does not reuse the text KV cache. Qwen4 skips decoding the matching ordered image prefix only when its positions and encoder backend still match.
