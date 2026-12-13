# E6 (RQ5): staged meetings, code-grounded answers

Goal: measure whether the agent's live answers are **correct** and **grounded**
in the code, history or tracker.

## Setup (once)

1. Clone the public repository at the fixed commit used in the paper:
   ```sh
   git clone https://github.com/psf/requests && cd requests
   git checkout <commit>     # the paper names 3c7baaa; use the commit you fix here
   ```
2. Register MeetMCP with the agent **in that folder** and copy the skills
   (see the main README).
3. Copy `e6_questions_template.csv` to `e6_questions.csv`. **The asker** (second
   author) writes the questions and the answer key. **The user** (first author)
   must not see this file. Categories and planned counts:
   `location` (14), `effort` (12), `history` (12), `concept` (10).
   Check every answer key against the repository at the fixed commit. For
   effort estimates the key is a reference range, not a single right answer.

## Each staged meeting (planned: 3 calls of about 15 min)

1. Online call between the two authors. The user plays the call through
   their laptop (speakers or headset; note which in the log).
2. User: `start listening, title it E6 call <n>`.
3. The asker reads the questions from the CSV in order. Small talk between
   questions is fine and realistic.
4. After each question, the user types `/ans` (or `/ans wait` while the
   question is still being asked) and reads the suggestion **without
   editing it**. Then they copy the agent's full reply into
   `e6_answers/<question id>.md`, with the times at which they pressed
   Enter and at which the reply was complete (time to answer).
5. At the end: `stop listening`.

## Rating (after all calls)

Two raters score **independently**, using `e6_ratings_template.csv`:
- `correct`: 0 = wrong, 1 = partly correct, 2 = correct (against the key)
- `grounded`: 1 if every factual claim is supported by the code, history or
  tracker at the fixed commit (check the cited `file:line`/commits), else 0
- `notes`: a short reason, used for the error analysis

Save the files as `e6_ratings_rater1.csv` and `e6_ratings_rater2.csv`, then run:
```sh
python experiments/e6_score.py e6_questions.csv e6_ratings_rater1.csv e6_ratings_rater2.csv
```
It prints the score distribution per category, Cohen's κ for both scales, the
median time to answer, and the items the raters disagree on (to resolve for the
error analysis).

Rating guide (fix it before rating, and include it in the paper's appendix):
- 2 = names the right place/fact/range; minor omissions only
- 1 = partly right, e.g. the right file but the wrong function, or a range that overlaps the key
- 0 = wrong, invented, or "I'll confirm later" when the answer was findable within three lookups
- "I'll confirm later" when the key needs more than three lookups → rate 1 and add the note `deferred`
