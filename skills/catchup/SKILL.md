---
name: catchup
description: Live meeting help. Summarize the last N minutes of the meeting (default 5), flagging anything addressed to the user. Read-only and fast.
---

# Catch up on the last few minutes

1. Call `get_transcript` with `minutes` = the number the user gave (default 5).
2. Apply the glossary where the context fits.
3. Reply in at most 6 bullets:
   - what is being discussed now
   - anything **asked of or mentioning the user** (lines by Others that address
     "you", name the user, or ask for their input), with timestamps
   - decisions made so far
4. Don't look anything up in the code unless the user asks. Stay read-only.

`Me` is the user; `Others` is everyone else on the call, combined. Names of
remote speakers are only known if someone says them.
