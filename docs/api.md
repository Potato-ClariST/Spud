# Connect an AI app

Start a model in Spud Console. In your app, choose an OpenAI-compatible provider and copy the **/v1** address from **Dashboard**. Keep Spud running while you use the app.

| Field | What to enter |
| --- | --- |
| Base URL | The displayed address, usually `http://127.0.0.1:14938/v1` |
| Model ID | Select the model returned by `GET /v1/models` |
| API key | When required, use **Copy key** under **Server settings**. An automatically generated key changes on restart. |

The server supports `POST /v1/chat/completions` with JSON or streaming responses. Check readiness at `GET /health` on the same host and port. Support for other OpenAI endpoints varies. A separately launched `spud serve` uses port 8081 by default.

For a connection error, try **Open browser Chat** first, then check the address and key in your app. Keep the default local access for apps on the same PC. See [network access](../SECURITY.md) before enabling sharing.
