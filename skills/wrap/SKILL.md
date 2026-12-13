---
name: wrap
description: After a meeting. Produce a summary, decisions, action items with owners, likely code locations, and DRAFT tickets (with possible duplicates). Creates nothing without explicit approval.
---

# Meeting wrap-up (drafts only)

## Hard rule
**Do not call any tool that creates or changes tickets, issues, PRs, files or
messages.** Everything you produce here is a draft. After you show it, ask the
user which drafts to create. Create items only after explicit approval, one by
one.

## Steps
1. If still recording, ask whether to `stop_listening` first.
2. `get_transcript` (whole meeting) and `get_meeting_notes`. Apply the glossary
   where the context fits.
3. For each discussed change, search the repository for the code it would
   likely touch (keep it brief).
4. Search the tracker (read-only) for possible duplicates of each draft ticket.

## Output
```
## Summary
<3–6 sentences>

## Decisions
- ...

## Action items
- [owner or "unassigned"] <action> (due: <if said>)

## Code likely affected
- <change>: path/to/file.py (why)

## Draft tickets
### <title>
Description: ...
Acceptance criteria:
- ...
Estimate: <range> (basis: ...)
Possible duplicates: <ticket ids or "none found">
```
`Me` is the user. Others' names are only known if they were spoken; otherwise
write "unassigned" rather than guessing. Mark anything inferred as such.

5. Offer to save the decisions and action items as notes (`add_note`). Save
   only if the user agrees.
