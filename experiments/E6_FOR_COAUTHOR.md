# E6: instructions for the question asker (second author)

You prepare the questions and the answer key, ask them during the calls, and
rate the answers afterwards. **The first author must never see the questions
or the key before the calls end.** Keep the files on your computer only.

## 1. Get the repository at the fixed commit (5 min)

```sh
git clone https://github.com/psf/requests.git
cd requests
git checkout 3c7baaa      # 26 October 2026; every answer must be true at this commit
```

## 2. Generate the questions with Claude (about 30 min)

Best: open **Claude Code inside that `requests` folder** (so it can read the
code and `git log`), and paste the prompt below. If you only have claude.ai,
paste it there too, but then check every answer against the code yourself.

---- PROMPT START ----

You are helping prepare an evaluation of a meeting assistant. During staged
online calls, I will ask a developer spoken technical questions about the
repository in this folder (psf/requests, checked out at commit 3c7baaa). The
developer answers with the help of a coding agent that can search the code, read
files and run `git log`, with at most about three quick lookups per question.
We then rate the agent's answers against an answer key.

Write exactly 48 questions in four categories:
- `location` (14): where something happens in the code, e.g. "Where does it
  decide to drop the Authorization header on a redirect?"
- `effort` (12): how long a realistic change would take and what it would
  touch, e.g. "How long would it take to add a per-request retry count?"
- `history` (12): status and history answerable from `git log` at this commit,
  e.g. when something last changed, who changed it, why, what changed recently
- `concept` (10): why a component behaves as it does, e.g. "What's the
  difference between a Session and a plain requests.get call?"

Rules:
1. Every question must sound like something a manager or colleague would say
   out loud in a meeting: natural, one or two sentences. About a quarter should
   first describe a short scenario and then ask, e.g. "We had users complaining
   that cookies get lost after a redirect. Where is that handled?"
2. Every answer must be verifiable **in this repository at this commit**
   (code, tests, docs or git history). No questions about GitHub issues, PRs or
   anything online.
3. Most questions should be answerable in at most three lookups. Include 4–6
   harder ones that need more, and mark them `hard` in the notes column.
4. Mix easy and hard. Avoid trick questions and anything that depends on
   opinion, except effort estimates.
5. For every question, check the answer in the repository yourself (open the
   file, run the git command) before writing it into the key. Give exact
   locations: file path, function or class, and line numbers at this commit.
6. For `effort` questions, the key is a reference: a time range, the files and
   tests that would change, and the main risk.
7. For `history` questions, include the commit hash and date in the key.

Output a CSV with exactly these columns, one row per question, ids L01–L14,
E01–E12, H01–H12, C01–C10, in that order:

id,category,question,answer_key,notes

Quote every field that contains commas. Output only the CSV.

---- PROMPT END ----

Save the result as `e6_questions.csv`. **Don't use the example questions
from the prompt** (the Authorization header, the retry count, Session vs.
requests.get, lost cookies): the first author has seen them. Read through it: delete or rewrite any
question that sounds unnatural or whose answer you can't confirm in the code.
Have Claude regenerate replacements if needed, so you still have 48.

## 3. During each call (3 calls of about 15 minutes)

- Use any call app (Zoom, Meet, Teams). The first author plays the call
  through their laptop.
- Wait until the first author says they're recording.
- Ask about 16 questions per call, **in order**, with a little natural talk
  between them. Read each question naturally; don't rush.
- After each question, **wait silently** until the first author answers you in
  their own words. Don't help or hint.
- Note the id of each question you asked and the time (clock time is enough),
  so we can match answers to questions.

## 4. After all calls: rate independently

The first author will send you the agent's answers per question id. You and
the first author each fill in a copy of `e6_ratings_template.csv`
**without discussing it**:

- `correct`: 2 = right place/fact/range (minor omissions only); 1 = partly
  right (e.g. right file, wrong function; range overlaps the key); 0 = wrong or
  invented. "I'll confirm later": 1 with note `deferred` if the key really
  needs more than three lookups, otherwise 0.
- `grounded`: 1 if every factual claim in the answer is supported by the code
  or git history at the commit (check the cited files and commits), else 0.
- `notes`: a short reason.

Only then share `e6_questions.csv` and your ratings with the first author.
