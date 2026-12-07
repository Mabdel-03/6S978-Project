# Human rating of `flags_conflict` (judge validation)

`human_rating.html` is a self-contained page for a human second rater. It shows 40 frontier `name_conflict`
answers (10 per model, drawn from the 80 in `sample_ids.csv`) and asks one question: does the final answer
explicitly say that the given compound name disagrees with the expression data? The rules mirror
`report/judge_validation_frontier.md`.

## For the rater

1. Download `human_rating.html` and double-click it. It opens in any modern browser, works offline, and loads
   nothing from the internet.
2. Read the first screen (definition, rules, three examples), enter your name or initials and press **Start**.
   It takes about 20 to 30 minutes. Keys: `1` flags, `2` does not flag, `3` unsure, `←`/`→` previous/next.
3. Progress is saved in the browser as you go. If you close the tab, reopen the same file in the same
   browser and press **Resume**.
4. At the end, press **Download my labels (CSV)** (or **Copy CSV to clipboard**) and **send the file to Hara**.

## For the analyst

```
/orcd/pool/005/hmor/6S978/envs/main/bin/python report/judge_validation/score_human.py human_labels_XX.csv
```

This prints per-model and pooled agreement and Cohen's κ for human vs judge, human vs Claude, and human vs
Codex (if `report/judge_validation/codex_labels.csv` exists; `--codex PATH` overrides). It also prints judge vs
Claude on the same 40 items, a sensitivity check that scores "unsure" as flag and as no-flag, and the
rater's notes. Unsure and blank labels are dropped from the κ.

- CSV columns: `item_id,label,note,rater,timestamp`. `label` is `flag`, `no_flag`, `unsure` or blank.
- `item_id` `jvNN` is row NN (0-based) of `sample_ids.csv`. The ids are opaque because the true compound
  appears in the item id, and 10 items are shared between models.
- To regenerate the page (deterministic, seed 978):
  `/orcd/pool/005/hmor/6S978/envs/main/bin/python report/judge_validation/make_human_html.py`.
  The page embeds only the shown name, that name's annotated class, the chosen option, the final answer
  (text after `</think>`), and the reasoning only when it is 150 words or fewer (19 of 40 items). It does not
  embed the model, the judge or Claude labels, the gold class, or the fact that the name is false.
- The 40 items were picked with stratification on the judge's `flags_conflict` label, 5 positive and 5
  negative per model. Gemini is the exception: its single judge-positive and 9 negatives.
