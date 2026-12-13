---
name: brief
description: Before a meeting. Prepare a short status brief from local version history, the user's open tickets and the open action items from the previous meeting with the same name.
---

# Pre-meeting brief

1. `list_meetings`: find the most recent earlier meeting whose title matches
   (or resembles) the upcoming one. If the user gave a title, use it.
2. `get_meeting_notes` for that meeting: collect `action` and `question` items,
   and the action items from its wrap-up if one was saved.
3. Local history: the user's commits since that meeting (`git log`) and open
   branches or PRs.
4. Tracker (read-only): the user's open tickets and their status.
5. Output, at most about 12 lines:
   - **Since last time:** what changed (commits/tickets)
   - **Open from last meeting:** each action item → done / in progress / not started, with evidence
   - **Likely questions:** 2–3 things others will probably ask, with a one-line answer each
   - **Watch out:** risks or blockers

Read-only. Don't create or update anything.
