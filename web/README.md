# EGO Web conversation UI

A dependency-free, responsive chat interface inspired by the familiar two-column AI chat layout. It uses a near-black canvas with white as the primary accent and adapts to mobile screens with an off-canvas history drawer.

## Files

- `index.html` — semantic application shell.
- `styles.css` — desktop, tablet, and mobile layouts.
- `app.js` — local conversation history, prompt composition, accessibility interactions, API client, and affect metric rendering.

No third-party script, font, icon, analytics, or CDN is loaded.

## Current integration boundary

This commit provides the frontend and a strict same-origin API contract. It does **not** include an LLM inference provider or a running Rust HTTP server. Until the server is implemented, the interface correctly shows that EGO Core is disconnected instead of generating a fabricated reply.

### Health

`GET /api/v1/health`

Expected response:

```json
{ "status": "ok", "engine": "EGO" }
```

### Chat

`POST /api/v1/chat`

Request:

```json
{
  "conversation_id": null,
  "message": "質問本文"
}
```

Response:

```json
{
  "conversation_id": "opaque-server-generated-id",
  "reply": "EGOからの応答",
  "affect": {
    "wonder": 0.42,
    "awe_like": 0.12,
    "determination": 0.30,
    "relief": 0.08,
    "epistemic_humility": 0.64,
    "cognitive_tension": 0.20,
    "empathic_resonance": 0.00,
    "care_motivation": 0.00,
    "interpersonal_caution": 0.00
  }
}
```

All affect fields are optional normalized telemetry values in `[0, 1]`. The UI clamps numeric values before rendering and uses DOM text nodes rather than interpreting model output as HTML.

## Security and deployment requirements

Before exposing the API beyond a trusted local development environment, the server must enforce authentication, same-origin/CSRF policy, request-size and rate limits, per-user conversation isolation, output limits, and explicit authorization for tools or external side effects. The browser client does not store API keys. Conversation history is stored locally in the browser under `ego.chat.ui.v1`; it is not encrypted and should not be used on shared devices for sensitive content.

Serve the `web/` directory as static files and proxy `/api/v1/*` to the Rust service on the same origin. Do not expose the Rust service directly to the public internet without the controls above.
