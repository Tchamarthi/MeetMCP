---
name: standup
description: Prepare a short, speakable status update for the user (yesterday / today / blockers) from local git history, their open tickets and the current meeting. Read-only.
---

# Speakable status update

1. Look at the user's recent local commits (`git log --author=<user> --since=yesterday`
   or since the last working day) and the branches they touched.
2. If an issue tracker is available, read (don't change) their open and
   in-progress tickets.
3. Optionally check `get_transcript` (last 10 minutes) for anything that was
   asked of them.
4. Reply with at most three short spoken sentences: done, next, blockers. Name
   ticket IDs only if they help. Never invent progress that the history doesn't show.
