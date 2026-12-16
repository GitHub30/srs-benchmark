# Instructions given to each predicting agent

Four agents each received one task file (`tasks_1.md` … `tasks_4.md`, 150 items) and this prompt:

> You are the predictor in a small forecasting test. Read the file `tasks_N.md` (all of it). It
> holds 150 items. Each item describes one Anki flashcard review just before the user answered;
> the file's header explains the format. In the "now" line, "lapses" counts only failures after
> a gap of a day or more.
>
> For every item, give your own probability (0.01–0.99) that the user recalled the card (rating
> 2, 3 or 4). You will be scored by log loss and AUC against the real outcomes, so be well
> calibrated: the per-user and per-interval retention figures in each item are real running
> statistics and are a sensible anchor, which you should then adjust using the card's own
> history (failures, how the current gap compares with earlier gaps, same-day relearning, how
> the day is going, etc.).
>
> Rules, so the test measures your judgment:
> - Judge each item yourself by reading it. Do not write or run a program, formula script or
>   statistical model that computes the predictions, and do not train anything.
> - Do not open any file other than the tasks file, and do not look for the underlying dataset
>   or the outcomes anywhere.
> - Items of one user are in time order, but treat each on its own; do not go back and revise
>   earlier answers.
>
> Write the result to `pred_N.json` as one JSON object mapping every item id to its probability.

Each agent reported that the only command it ran was a check that its output file parses.

# Question put to the decision model

`decisions_api.py` sends every item on its own to the Gemini Decisions API (`gemini-decision-2`,
which returns a probability for a yes/no question and generates no text). The shared input is the
format explanation from the head of the tasks file followed by the one item; the question is

> Did the user recall the card at this review (rating 2, 3 or 4, as opposed to 1 = Again)? The
> per-user and per-interval retention figures in the item are real running statistics and are a
> sensible anchor; adjust them using the card's own history (failures, how the current gap
> compares with earlier gaps, same-day relearning, how the day is going).

(`gemini_decision_2.json`), and in a second run only its first sentence
(`gemini_decision_2_plain.json`). Both wordings were fixed before any answer was scored and
neither was changed afterwards. Unlike the reading agent, the decision model sees one item at a
time, never the other items of the same user.
