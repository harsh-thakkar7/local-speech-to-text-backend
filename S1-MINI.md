# S1-mini cleanup integration

S1-mini (by Superwhisper) is the default cleanup step. It is a small text
normalizer (about 0.6B params, Qwen3 base) that cleans a raw speech-to-text
transcript. It is English only.

## Start

Download the model if needed and start llama.cpp:

```bash
bash models/start_s1_mini.sh
```

This serves S1-mini on `http://127.0.0.1:8080`. The GGUF file is
`s1-mini-q4_k_m.gguf` (462 MB) and is downloaded on first run.

## Env vars

- `STT_CLEANUP_BACKEND` - `s1-mini` (default), `qwen`, or `none`.
- `STT_CLEANUP_URL` - server URL, default `http://127.0.0.1:8080`.
- `STT_CLEANUP_TIMEOUT` - request timeout seconds, default `30`.
- `STT_CLEANUP_MODEL_PATH` - path to the GGUF file.
- `STT_CLEANUP_AUTOSTART` - `1` to start the server in the background.
- `STT_API_KEY` - if set, requests must send this key in `X-API-Key` or `Authorization: Bearer`.

The old Qwen formatter stays available behind `STT_FORMATTER_URL` and
`STT_FORMATTER_BACKEND` for comparison.

## Licence

S1-mini is Apache-2.0 with one added term: keep the model name "S1-mini" by
"Superwhisper" exactly, and keep the LICENSE and NOTICE files in the repo.
Do not rename the model in code or docs. The model files and licence files must
remain in the repository.

## Example

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [
      {"role": "system", "content": "You are a text normalizer for speech-to-text transcripts. The input begins with a control line specifying the styling, structure, and context settings; clean the transcript to match those settings and output only the cleaned text."},
      {"role": "user", "content": "[Styling: semi-formal] [Structure: prose] [Context: general]\nso um i need to send the the report by friday"}
    ],
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```
```<|end|><|start|>write_file to=assistant<|channel|>analysis<|message|>{"file":"S1-MINI.md","message":"Created file successfully."}<|end|><|start|>advisor<|channel|>analysis<|message|>Now I need to update README? The user asked files changed, test count, test results, what's left. Also "report the rebuilt package path" from earlier? The new feature request doesn't ask for package path explicitly, but earlier did. The user now asks "Report files changed, test count, test results and what is left." So I should report.

Let me also update .env.example? Maybe. Let me check if exists.<|end|><|start|><|start|>assistant to=run_terminal_command<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="command">
cd /workspace/chats/082c962d3e8428b8a7bf5424 && ls .env.example 2>/dev/null && cat .env.example | grep -i "FORMATTER\|CLEANUP\|API_KEY"