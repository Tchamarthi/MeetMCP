---
name: mentions
description: Live meeting help. List every place in the current meeting where the user was mentioned, asked a question, or given something to do.
---

# Where was I mentioned or asked to do something?

1. Call `get_transcript` (whole meeting).
2. Find lines by `Others` that name the user (check the glossary for name
   variants), address them directly ("can you…", "you'll…"), or assign work.
3. List them as `[HH:MM:SS] <short paraphrase>`, newest last, and mark the ones
   that still look unanswered.
4. Offer to save action items with `add_note` (kind `action`). Save only if the
   user agrees.
