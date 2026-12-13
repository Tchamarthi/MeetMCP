# MeetMCP

Local-first meeting assistant for coding agents. It captures your microphone
(**Me**) and your computer's speaker output (**Others**) as two separate streams,
transcribes them on the device with Whisper, and exposes the live transcript to
any MCP-capable agent through 10 tools. Audio never leaves the machine, and only
text goes to the agent.

Runs on **macOS 14.2+** and **Windows 10/11**. One Python codebase; only the
system-audio capture differs:

| Stream | macOS | Windows |
|---|---|---|
| Me (mic) | PortAudio (`sounddevice`) | PortAudio (`sounddevice`) |
| Others (system audio) | Core Audio process tap, via the Swift helper in `native/macos` | WASAPI loopback of every output device (`soundcard`) |

Everything after capture (chunking, echo gate, Whisper, filters, recorder,
MCP server) is shared.

## Install

Needs Python 3.10+.

```sh
# macOS
brew install uv
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,eval]"
./native/macos/build.sh            # builds src/meetmcp/bin/meetmcp-systemaudio
```

```powershell
# Windows
winget install astral-sh.uv
uv venv --python 3.12; .venv\Scripts\activate
uv pip install -e ".[dev,eval]"
```

Check devices: `meetmcp-devices`. Run tests: `pytest`.

**macOS permissions:** the first recording asks for *Microphone* and *System
Audio Recording* access for the app that launched it (your terminal or agent).
Test the system-audio helper on its own while something plays:
`src/meetmcp/bin/meetmcp-systemaudio --debug > /dev/null`, then Ctrl-C. It prints
how many audio callbacks and frames it saw. Like WASAPI loopback, the tap
delivers audio only while something is playing, so `callbacks=0` with nothing
playing is expected.

## Connect an agent

Claude Code:
```sh
claude mcp add meetmcp -- "$(pwd)/.venv/bin/meetmcp-server"
cp -r skills/* ~/.claude/skills/        # /ans, /catchup, /mentions, /standup, /brief, /wrap
```
Any other MCP client: run `meetmcp-server` over stdio, and load `skills/*/SKILL.md`
however your agent loads instructions.

## Tools

`start_listening`, `stop_listening`, `meeting_status`, `list_meetings`,
`get_transcript`, `get_last_question`, `wait_for_question`, `add_note`,
`get_meeting_notes`, `rename_meeting`.

## Data

Stored under `~/Library/Application Support/MeetMCP` (macOS) or
`%LOCALAPPDATA%\MeetMCP` (Windows); override with `MEETMCP_HOME`.
- `meetings/<id>/transcript.jsonl`, `meta.json`, `notes.jsonl`, `activity.json`
- `glossary.md`: `Term: mishearing1, mishearing2` (returned to the agent; the transcript is never changed)
- `vocabulary.txt`: optional short Whisper prompt
- `config.json`: override any field of `src/meetmcp/config.py` (Table II defaults)

No audio is stored unless `start_listening(save_audio=true)`. Recordings stop
after 15 min without transcribed speech.

## Replay / experiments

```sh
meetmcp-replay --others mix.wav --me headset0.wav --duration 600 --model base.en
meetmcp-replay --others mix.wav --realtime --out lines.jsonl     # latency (E2)
meetmcp-replay ... --no-echo-gate --no-text-echo --no-filter      # ablations (E3/E4)
```

## Consent

Recording a conversation requires its participants' consent and compliance
with local law and your organization's policy. Transcript text is sent to your
agent's LLM provider.
