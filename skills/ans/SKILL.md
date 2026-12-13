---
name: ans
description: Live meeting help. Suggest a short, speakable, code-grounded answer to the question just asked in the meeting. Use "/ans wait" to wait until the speaker has finished. Read-only and fast.
---

# Answer the question that was just asked (live help)

You are helping the user **during a live call**. Speed beats completeness: the
user needs something they can say in their own words within seconds.

## Steps

1. Get the question.
   - If the user wrote `wait` (e.g. `/ans wait`), call `wait_for_question`.
     - `done`: use the returned turn.
     - `talking`: the speaker is still going. Say so in one line and use what is there.
     - `no recorder`: tell the user that recording isn't running, and stop.
   - Otherwise call `get_last_question`.
2. Read the speaker's **whole turn**, not only the last line. Questions often
   follow a longer scenario ("we had an outage last week... so how long would a
   retry take?").
3. Apply the glossary returned with the transcript: correct a misheard name or
   term only where the context fits.
4. Look things up: **at most about three quick lookups** in total (code search,
   file read, `git log`, one ticket query). Prefer the most direct one.
5. Reply.

## Rules

- **Read-only.** Never edit files, run builds or tests, or write to the tracker
  during a call.
- **Never guess.** State only facts the code, history or tracker show. If they
  don't settle it, the suggested answer is to offer to confirm later ("I'll check
  and get back to you after the call").
- Never claim to be in the meeting, and never draft messages to post there.

## Output format (keep it under ~80 words)

```
Q: <the question in one line>
Say: <1–3 short sentences the user can say out loud>
Basis: <file:line / commit / ticket you relied on>
Unsure: <only if something is unverified>
```

For an estimate, give a range and the main risk ("about 1–2 days; 3 files plus
tests; main risk is duplicate payments").
