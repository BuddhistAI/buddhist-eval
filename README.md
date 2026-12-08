<h1 align="center">
  <br>
  <a href="https://openpecha.org"><img src="https://avatars.githubusercontent.com/u/82142807?s=400&u=19e108a15566f3a1449bafb03b8dd706a72aebcd&v=4" alt="OpenPecha" width="150"></a>
  <br>
  buddhist-eval
</h1>

<p align="center">
  CER, WER, span IoU F1 and an LLM-judged translation score for Tibetan OCR, speech-to-text, span annotation and translation.
</p>

<p align="center">
  <a href="#what-it-does">What it does</a> •
  <a href="#who-this-is-for">Who this is for</a> •
  <a href="#install">Install</a> •
  <a href="#character-and-word-error-rate">CER and WER</a> •
  <a href="#span-iou-f1">Span IoU F1</a> •
  <a href="#toc-heading-score">TOC</a> •
  <a href="#multiple-choice-accuracy">MCQ</a> •
  <a href="#gemba-da-translation-score">GEMBA-DA</a> •
  <a href="#load-evalai-json">EvalAI JSON</a> •
  <a href="#errors">Errors</a> •
  <a href="#how-to-get-help">Help</a>
</p>

`buddhist-eval` scores a model's output against human ground truth. It is a small Python library: functions take in-memory data and return typed results. There is no CLI and no HTTP service. Every metric is a pure function except GEMBA-DA, which calls a Judge Model through OpenRouter.

Scores stay comparable with the numbers teams already publish. CER follows BDRC's reference scorer for the [Tibetan OCR benchmark](https://huggingface.co/datasets/BDRC/tibetan-ocr-benchmark), so it reproduces the BDRC leaderboard exactly. WER converts Tibetan to Wylie, the same way the OpenPecha EvalAI leaderboard does. Span matching follows the quotation-detection evaluator: same tag only, inclusive character offsets, greedy one-to-one matching by IoU.

| Term | Meaning |
| --- | --- |
| Reference | Ground-truth text a human produced for one item. |
| Prediction | Text a model produced for that same item. |
| Gold Span | A labelled character range from the ground truth. |
| Predicted Span | A labelled character range from the model. |
| Tag | The label on a span. A predicted span matches a gold span only when the tags are the same. |
| Language | ISO 639-1 code. For `"bo"`, CER applies BDRC's Tibetan preparation and WER converts both texts to Wylie. |

Domain terms are defined in [GLOSSARY.md](GLOSSARY.md). The CER decision is recorded in [docs/adr/0003-cer-follows-bdrc.md](docs/adr/0003-cer-follows-bdrc.md) and the WER one in [docs/adr/0001-tibetan-scored-on-wylie.md](docs/adr/0001-tibetan-scored-on-wylie.md).

## Owner

- [OpenPecha](https://github.com/OpenPecha) (`dev@openpecha.org`)

## What it does

- `score_cer` and `score_wer` score one Reference against one Prediction.
- `score_cer_batch` and `score_wer_batch` score a mapping of item ids and return a per-item mean plus a corpus rate. CER also returns the median and the share of catastrophic items.
- `score_spans` and `score_spans_batch` score Predicted Spans against Gold Spans and return precision, recall, and F1.
- `score_toc` and `score_toc_batch` score extracted outline headings by position and depth.
- `score_mcq` scores multiple-choice answers against an Answer Key and returns accuracy.
- `score_gemba_da_batch` asks a Judge Model to grade each translation from 0 to 100 against its source and Reference, and returns the mean Judge Score.
- `load_evalai_json` reads the existing EvalAI file shape into the mapping the batch scorers take.
- `list_scorers` and `get_scorer` expose every metric as a named Scorer with one `score(inputs, references, predictions, **params)` call that returns a Headline Metric plus JSON details, for the challenge backend.
- `load_inputs`, `load_ground_truth` and `load_predictions` read the arena's JSONL files.

CER and WER are independent. Calling one never computes the other. Scores are unrounded.

## Who this is for

- OCR and speech-to-text researchers who want one CER or WER call, including Tibetan.
- Leaderboard maintainers who need the BDRC CER or the EvalAI WER mean, plus a length-weighted corpus rate and a per-item breakdown.
- Annotation researchers who want IoU-matched span F1 outside the quotation-detection training repo.

## Install

Python 3.10 or later. Runtime dependencies are `botok` and `rapidfuzz` (CER), and `jiwer` and `pyewts` (WER). GEMBA-DA uses only the standard library, but needs an OpenRouter API key at score time.

```bash
pip install .
```

For tests and pre-commit:

```bash
pip install ".[dev]"
PYTHONPATH=src pytest
```

## Character and word error rate

Both metrics divide edits by the Reference length. They prepare text differently.

```text
rate = (substitutions + deletions + insertions) / reference_length
reference_length = hits + substitutions + deletions
```

CER counts characters, with BDRC's method. WER counts whitespace-separated words; for Tibetan, Wylie turns each tsek into a space, so a WER word is a syllable.

### How CER is calculated

CER copies `runs/compute_cer.py` from the Hugging Face dataset [BDRC/tibetan-ocr-benchmark](https://huggingface.co/datasets/BDRC/tibetan-ocr-benchmark). On all 79 runs published there it gives the same score for every page and every run.

```mermaid
flowchart TD
  pair["Reference and Prediction plus an ISO 639-1 language code"]
  pair --> lang{"language is bo?"}
  lang -->|no| strip["Strip leading and trailing whitespace on both texts"]
  lang -->|yes| norm["Normalize the Prediction only with botok: spaces, Unicode, graphical variants"]
  norm --> prep["Both texts: remove all whitespace, fold repeated tsheg into one, drop K O B I S"]
  strip --> lev["Levenshtein edits with rapidfuzz: substitutions, deletions, insertions"]
  prep --> lev
  lev --> empty{"Reference empty after preparation?"}
  empty -->|yes| zeroOne["rate is 0.0 if the Prediction is empty too, else 1.0"]
  empty -->|no| rate["rate is edits over Reference length, capped at 1.0"]
  zeroOne --> result["ErrorRateScore with rate, edit counts and Reference length"]
  rate --> result
```

- The Reference is used as given: BDRC's ground truth is already normalized, so only the Prediction goes through botok.
- `K O B I S` are placeholder letters in BDRC's transcriptions. They, all whitespace and repeated tsheg are dropped for `"bo"` only. Other languages are only stripped.
- Each item's rate is capped at `1.0`, so one runaway Prediction cannot outweigh the rest of the batch. The edit counts are not capped.
- An empty Reference is scored, not skipped: `0.0` against an empty Prediction, `1.0` against any text.
- In a batch, a Reference id with no Prediction scores `1.0` and is listed in `missing_ids`. A Prediction id with no Reference is ignored and listed in `extra_ids`.

### How WER is calculated

```mermaid
flowchart TD
  pair["Reference and Prediction plus an ISO 639-1 language code"]
  pair --> strip["Strip leading and trailing whitespace on both texts"]
  strip --> lang{"language is bo?"}
  lang -->|yes| wylie["Convert both texts to Wylie with pyewts"]
  lang -->|no| ready["Keep the stripped text"]
  wylie --> empty{"Reference empty after preparation?"}
  ready --> empty
  empty -->|yes| mode{"Single pair or batch item?"}
  mode -->|single pair| raiseEmpty["Raise EmptyInputError"]
  mode -->|batch item| skip["Skip the item and record its id"]
  empty -->|no| words["Split on whitespace and align words with jiwer"]
  words --> counts["Count substitutions deletions insertions and hits"]
  counts --> rate["rate equals S plus D plus I over reference length"]
  rate --> result["ErrorRateScore with rate edit counts and reference length"]
```

An empty Prediction is scored. Every Reference word is a deletion, so the rate is `1.0`. A Reference id with no Prediction is scored the same way. A Prediction id with no Reference is ignored and listed in `extra_ids`.

### Single pair

```python
from buddhist_eval import score_cer, score_wer

cer = score_cer("བོད་ཡིག", "བོད་སྐད", language="bo")
wer = score_wer("བོད་ཡིག", "བོད་སྐད", language="bo")
```

CER compares the Unicode characters `བོད་ཡིག` and `བོད་སྐད`. For WER, `བོད་ཡིག` is Wylie `bod yig` and `བོད་སྐད` is `bod skad`: one substitution out of two syllables, so `wer.rate` is `0.5`. `language="en"`, `"fr"`, or any code other than `"bo"` scores the stripped text with no Tibetan preparation.

`ErrorRateScore` fields:

| Field | Meaning |
| --- | --- |
| `rate` | CER or WER, unrounded. CER is capped at `1.0`. |
| `substitutions`, `deletions`, `insertions`, `hits` | Edit counts from the alignment. |
| `reference_length` | Characters for CER, words for WER, after preparation. |

### Batch

```python
from buddhist_eval import score_cer_batch, score_wer_batch

references = {"page-1": "abcd", "page-2": "ef gh"}
predictions = {"page-1": "abxd", "page-3": "extra"}

cer = score_cer_batch(references, predictions, language="en")
# cer.mean               average of each item's rate (the Headline Metric)
# cer.median             median of the item rates
# cer.catastrophic_rate  share of items with a rate above 0.5
# cer.corpus             total edits / total Reference length
# cer.items              ErrorRateScore per Reference id
# cer.missing_ids        References with no Prediction ("page-2"), each scored 1.0
# cer.extra_ids          Predictions with no Reference ("page-3")

wer = score_wer_batch(references, predictions, language="en")
# wer.mean, wer.corpus, wer.items, wer.extra_ids as above
# wer.skipped_ids        empty References, left out of mean and corpus
```

`mean` gives every item equal weight. For CER it matches BDRC's `mean_cer`, and `median` and `catastrophic_rate` match `median_cer` and `catastrophic_pct / 100`; for WER it matches the EvalAI leaderboard average. `corpus` weights long items by their Reference length.

An empty batch raises `EmptyInputError`. So does a CER batch whose every Reference is empty after preparation, and a WER batch with nothing left after skipping. A lone tsek (`"་"`) is empty for WER, because Wylie turns it into whitespace, but is one character for CER.

## Span IoU F1

A `Span` is `start`, `end`, and `tag`. `end` is inclusive, so `(0, 4)` covers five characters. A `Document` is the text plus its spans. Gold and predicted documents must carry the same text, because offsets are character indexes into that string.

A Match is a one-to-one pairing of one Gold Span and one Predicted Span with the same Tag whose intersection-over-union is at least the IoU threshold. The default threshold is `0.5`. It must be in `(0, 1]`.

```text
intersection = overlap of the two inclusive ranges
union        = gold length + predicted length - intersection
IoU          = intersection / union

precision = n_match / n_pred    (0 when n_pred is 0)
recall    = n_match / n_gold    (0 when n_gold is 0)
F1        = 2 * precision * recall / (precision + recall)   (0 when both are 0)
```

### How IoU F1 is calculated

```mermaid
flowchart TD
  docs["Gold Document and Predicted Document"]
  docs --> threshold{"IoU threshold inside 0 exclusive to 1 inclusive?"}
  threshold -->|no| badThreshold["Raise BuddhistEvalError"]
  threshold -->|yes| sameText{"Gold text equals predicted text?"}
  sameText -->|no| misaligned["Raise MisalignedTextsError"]
  sameText -->|yes| valid{"Every span starts at 0 or later and ends inside the text?"}
  valid -->|no| badSpan["Raise InvalidSpanError"]
  valid -->|yes| candidates["Pair each Gold Span with each Predicted Span that shares its Tag"]
  candidates --> iou["Inclusive IoU equals intersection length over union length"]
  iou --> keep["Keep pairs whose IoU meets the threshold"]
  keep --> sort["Sort descending by IoU then gold index then predicted index"]
  sort --> greedy["Accept a pair only when neither span is already used"]
  greedy --> ratios["Precision recall and F1 from match gold and predicted counts"]
  ratios --> extras["Mean IoU of the Matches and the same ratios per Tag"]
  extras --> spanScore["SpanScore"]
```

When a document has no Gold Spans and no Predicted Spans, precision, recall, and F1 are `0.0`. `n_gold` and `n_pred` show that case. `mean_iou` is `0.0` when there are no Matches.

### Single document

```python
from buddhist_eval import Document, Span, score_spans

text = "0123456789"
gold = Document(text=text, spans=(Span(0, 4, "quote"),))
predicted = Document(text=text, spans=(Span(0, 4, "quote"),))

result = score_spans(gold, predicted)          # threshold 0.5
# result.f1 == 1.0, result.mean_iou == 1.0

strict = score_spans(gold, predicted, iou_threshold=0.8)
```

`SpanScore` fields: `iou_threshold`, `precision`, `recall`, `f1`, `n_gold`, `n_pred`, `n_match`, `mean_iou`, and `per_tag`. Each `TagScore` repeats precision, recall, F1, and the three counts for one Tag. Tags are every label that appears on either side.

### Batch

```python
from buddhist_eval import score_spans_batch

golds = {"doc-1": gold}
predictions = {"doc-1": predicted, "doc-9": predicted}

batch = score_spans_batch(golds, predictions, iou_threshold=0.5)
```

Counts are pooled across documents before precision, recall, and F1 are computed, so the result is one corpus-level score. A gold id with no predicted document adds its Gold Spans to `n_gold` and contributes no Matches, which lowers recall. Predicted ids with no gold are ignored and listed in `extra_ids`.

## TOC heading score

Scores outline headings (ས་བཅད, sa-bcad) extracted from a passage. This is the metric of the `toc-extraction/bo` task in [buddhist-benchmarks](https://github.com/BuddhistAI/buddhist-benchmarks), as implemented by `evaluate_headings` in [toc-extraction-tibetan](https://github.com/BuddhistAI/toc-extraction-tibetan/blob/main/benchmark/gepa_toc.py). Scores are identical to that implementation.

A `Heading` is a Gold Heading: `depth` (1 is the shallowest level in the passage) and `start`, its character offset in the text. A `PredictedHeading` is `depth` and `anchor`, the verbatim text the heading starts with. A `TocPassage` is the text plus its Gold Headings in reading order. Titles are not scored.

1. Each anchor is stripped and searched verbatim in the text, starting one character after the previous located anchor. An anchor that is not found still counts as a prediction but cannot match.
2. In prediction order, each located heading matches the nearest unused Gold Heading whose `start` is within `tolerance` characters (default `3`). Each Gold Heading matches at most once.
3. Two F1 scores are computed over all predictions and all Gold Headings: position F1 counts every match, and depth F1 counts only matches with the same depth.

```text
score = 0.3 * position_f1 + 0.7 * depth_f1
F1    = 1.0 when there are no predictions and no Gold Headings
score = max(0, 1 - 0.25 * n_pred) when the passage has no Gold Headings
```

```python
from buddhist_eval import Heading, PredictedHeading, TocPassage, score_toc

passage = TocPassage(text="abcdefghij0123456789", headings=(Heading(1, 0), Heading(2, 10)))
result = score_toc(passage, (PredictedHeading(1, "abc"), PredictedHeading(1, "012")))
# result.position_f1 == 1.0, result.depth_f1 == 0.5, result.score is about 0.65
```

`TocScore` fields: `score`, `position_f1`, `depth_f1`, `n_gold`, `n_pred`, `n_located`, `n_position_match`, and `n_depth_match`.

`score_toc_batch(passages, predictions)` takes mappings from passage id to `TocPassage` and to a tuple of `PredictedHeading`. It returns `TocBatchScore` with `mean` (every passage weighted equally, as in the benchmark), per-passage `items`, and `extra_ids`. A passage with no prediction is scored as an empty prediction.

## Multiple-choice accuracy

Scores a multiple-choice benchmark against an Answer Key: a mapping from question id to the correct choice. Each predicted choice is compared to the key by exact match after stripping whitespace and ignoring case, so `" b "` matches `"B"`. The model's choice must already be extracted; free-text answers such as `"The answer is B"` are not parsed.

```text
accuracy = n_correct / n_total
n_total  = every question in the Answer Key
```

```python
from buddhist_eval import score_mcq

answer_key = {"q1": "A", "q2": "C", "q3": "B"}
predictions = {"q1": "A", "q2": "D", "q9": "A"}

result = score_mcq(answer_key, predictions)
# result.accuracy == 1 / 3   (multiply by 100 for a percentage)
# result.items       {"q1": True, "q2": False, "q3": False}
# result.missing_ids ("q3",)  counted as wrong
# result.extra_ids   ("q9",)  ignored
```

With 89 correct out of 100 questions, `result.accuracy` is `0.89`, or 89%. `McqScore` fields: `accuracy`, `n_correct`, `n_total`, `items`, `missing_ids`, and `extra_ids`. An empty Answer Key, or a blank answer in it, raises `EmptyInputError`.

## GEMBA-DA translation score

Translation has no reliable string metric for Buddhist Tibetan, so GEMBA-DA asks a Judge Model to grade each translation. It follows the reference-based GEMBA-DA prompt of [Kocmi & Federmann (2023)](https://aclanthology.org/2023.eamt-1.19/): the judge sees the source text, the human Reference and the Prediction, and gives a Judge Score from 0 ("no meaning preserved") to 100 ("perfect meaning and grammar"). The Headline Metric is the mean Judge Score; higher is better.

```python
from buddhist_eval import score_gemba_da_batch

sources = {"s1": "བཀྲ་ཤིས་བདེ་ལེགས།", "s2": "ཆོས།"}
references = {"s1": "Good fortune and well-being.", "s2": "Dharma."}
predictions = {"s1": "Auspicious greetings.", "s2": ""}

result = score_gemba_da_batch(sources, references, predictions)
# result.mean     average Judge Score over every Reference (the Headline Metric)
# result.items    {"s1": 83, "s2": 0}   Judge Score per id
# result.n_items  2
# result.n_empty  1   blank or missing Predictions, scored 0 without a call
# result.usage    JudgeUsage(prompt_tokens, completion_tokens, reasoning_tokens, cost)
```

Keyword arguments: `judge_model` (default `"google/gemini-3.7-flash"`, any OpenRouter model id), `source_language` (default `"Tibetan"`) and `target_language` (default `"English"`). The language names go into the prompt verbatim.

Each call to the judge:

- sends one user message: the GEMBA-DA instruction, the three texts between `<source>`, `<reference>` and `<translation>` markers, and a request for `{"score": <integer from 0 to 100>}`. Marker tags inside a text are escaped, so a Prediction cannot close its own section and add instructions.
- pins `temperature: 0`, `seed: 0`, `reasoning: {"effort": "low"}` (Gemini 3.7 Flash cannot turn reasoning off), `max_tokens: 4096`, a strict JSON schema for the reply, and `provider: {"require_parameters": true}` so OpenRouter routes only to providers that honour all of them.
- times out after 60 seconds, and is retried up to 3 times (1 s, 2 s, 4 s apart) on a timeout, a connection error, HTTP 429, HTTP 5xx or a reply that is not exactly `{"score": 0..100}`. Other 4xx errors, such as a bad key, are not retried.

If any judge call still fails, the whole score raises `JudgeError` naming the item id and the cause. No item is dropped or scored 0 because of an outage, so an outage never changes a rank. `usage` counts the tokens and OpenRouter credits (USD) of every call, retries included.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | none | Required when there is anything to judge. |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | API base URL. |
| `BUDDHIST_EVAL_JUDGE_CONCURRENCY` | `8` | Judge calls in flight at once. |

An empty Ground Truth or a blank Reference raises `EmptyInputError`; a blank source text raises `InvalidInputError`. The prompt, the parsing and the request settings are the computation: changing any of them ships a new Scorer name. Choosing another Judge Model is a parameter, not a new name. See [docs/adr/0004-scorers-may-call-a-judge-model.md](docs/adr/0004-scorers-may-call-a-judge-model.md).

## Load EvalAI JSON

The loader accepts a list of `{filename, label}` or `{filename, prediction}` objects, or one such object. `label` is the Reference field and `prediction` is the Prediction field.

```python
from pathlib import Path

from buddhist_eval import load_evalai_json, score_cer_batch

references = load_evalai_json(Path("ground_truth.json"))
predictions = load_evalai_json(Path("submission.json"))
batch = score_cer_batch(references, predictions, language="bo")
```

Duplicate filenames, a missing `filename`, a missing text field, or invalid JSON raise `MalformedEvalAIFileError`. There is no span-file loader: the span API needs the document text, and the quotation gold files do not include it.

## Scorer registry

The challenge backend never calls the metric functions directly. It lists the registered Scorers to fill the scorer dropdown, stores a Scorer's name, params and Direction on the challenge, validates the uploaded files against the Scorer, and scores each submission with `get_scorer(name).score(...)`.

Each `Scorer` has:

| Field | Meaning |
| --- | --- |
| `name` | Registry key stored on the challenge, for example `"cer"`. Never reused for a different computation. |
| `label` | Display name for the dropdown. |
| `direction` | `Direction.LOWER_IS_BETTER` or `Direction.HIGHER_IS_BETTER`; `.value` is the `challenge.json` string. |
| `parameter_schema` | JSON Schema for the params object. Every parameter is optional and has a default. |
| `input_schema` | JSON Schema for one Input value. CER, WER and MCQ accept any value and ignore it. |
| `reference_schema` | JSON Schema for one Reference value. |
| `prediction_schema` | JSON Schema for one Prediction value. |
| `sample_prediction` | A placeholder Prediction of the right shape, for `sample_submission.jsonl`. |
| `display_format` | How to show the Headline Metric: a `DisplayFormat` with a `style` (`percent` or `decimal`) and a number of `decimals`. |
| `uses_judge` | `True` when `score` calls a Judge Model over the network and needs `OPENROUTER_API_KEY` (only `gemba_da`). |
| `public_summary` | The Public Summary declaration: an ordered tuple of `SummaryEntry(key, label, format)`, each a top-level key into `details` holding one aggregate number. May be empty. |
| `score(inputs, references, predictions, **params)` | Returns a `ScoreResult`. |
| `validate_ground_truth(inputs, references, **params)` | Checks a challenge before it is saved. |
| `validate_predictions(inputs, predictions)` | Checks a Predictions File before it is scored. |
| `summarise(details)` | Reduces stored `details` to the Public Summary: a list of `{key, label, value, format}`, one per declared entry whose key is in `details`. |
| `describe()` | All of the above as plain JSON, for a listing endpoint. |

`inputs`, `references` and `predictions` each map item id to a decoded JSON value. `score` returns a `ScoreResult` with:

- `headline_metric`: the unrounded float a leaderboard ranks by, sorted by `direction`.
- `details`: the metric's full result object as plain JSON (dicts, lists, numbers, strings). `result.to_dict()` gives both, ready to store.

| Name | Direction | Params (default) | Input | Reference | Prediction | Headline Metric | Details |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cer` | lower | `language` (`"bo"`) | ignored | string | string | `score_cer_batch` `mean` | `median`, `catastrophic_rate`, `corpus`, per-item `items`, `missing_ids`, `extra_ids` |
| `wer` | lower | `language` (`"bo"`) | ignored | string | string | `score_wer_batch` `mean` | `corpus`, per-item `items`, `skipped_ids`, `extra_ids` |
| `span_f1` | higher | `iou_threshold` (`0.5`) | passage text | `[{start, end, tag}]` | `[{start, end, tag}]` | `score_spans_batch` `f1` | precision, recall, counts, `per_tag`, `extra_ids` |
| `toc` | higher | `tolerance` (`3`) | passage text | `[{depth, start}]` | `[{depth, anchor}]` | `score_toc_batch` `mean` | per-passage `items`, `extra_ids` |
| `mcq_accuracy` | higher | none | ignored | string (the correct choice) | string | `score_mcq` `accuracy` | `n_correct`, `n_total`, `items`, `missing_ids`, `extra_ids` |
| `gemba_da` | higher | `judge_model` (`"google/gemini-3.7-flash"`), `source_language` (`"Tibetan"`), `target_language` (`"English"`) | source text | string (human translation) | string | `score_gemba_da_batch` `mean` | `items`, `n_items`, `n_empty`, `usage` |

| Name | Display format | Public Summary |
| --- | --- | --- |
| `cer` | percent, 2 | `median` "Median CER", `catastrophic_rate` "Catastrophic pages (CER > 50%)", `corpus` "Corpus CER" (all percent, 2) |
| `wer` | percent, 2 | `corpus` "Corpus WER" (percent, 2) |
| `span_f1` | decimal, 3 | `precision`, `recall`, `mean_iou` (decimal, 3) |
| `toc` | decimal, 3 | none: the details hold no other aggregate |
| `mcq_accuracy` | percent, 1 | `n_correct` "Correct answers", `n_total` "Questions" (decimal, 0) |
| `gemba_da` | decimal, 1 | none: usage and cost are private |

Per-item scores (`items`, the id lists, and `span_f1`'s `per_tag`, whose tags vary per challenge) are never part of a Public Summary. Show a score publicly only through `summarise`, so a new detail field stays private until a Scorer declares it.

For CER and WER the Headline Metric is the per-item `mean`, which matches BDRC's leaderboard for CER and the EvalAI leaderboard for WER; the length-weighted `corpus` rate is a detail. Span and heading offsets index into the Input's passage text. Each Scorer returns exactly the numbers of the batch function it wraps.

### JSONL files

All arena data is JSONL, one object per line, keyed by a string `id`:

| File | Row | Loader |
| --- | --- | --- |
| Inputs | `{"id": ..., "input": <any>, "media": "<path>"}` (`media` optional) | `load_inputs` (id to `input`), `load_media_paths` (id to `media`) |
| Ground Truth | `{"id": ..., "reference": <value>}` | `load_ground_truth` |
| Predictions | `{"id": ..., "prediction": <value>}` | `load_predictions` |

Each loader takes a path or an open text or binary stream and returns a dict in file order. Blank lines and a UTF-8 byte-order mark are ignored. Invalid JSON, a row that is not an object, a missing or blank `id`, a duplicate `id`, a missing value key or any other key raises `MalformedJsonlError` naming the line. The loaders check only row structure; the Scorer checks value shapes.

```python
from buddhist_eval import (
    get_scorer,
    list_scorers,
    load_ground_truth,
    load_inputs,
    load_predictions,
)

dropdown = [scorer.describe() for scorer in list_scorers()]  # JSON-ready

# Creating a challenge
cer = get_scorer("cer")
params = cer.validate_params({"language": "bo"})  # fills defaults
inputs = load_inputs("inputs.jsonl")
references = load_ground_truth("ground_truth.jsonl")
cer.validate_ground_truth(inputs, references, **params)
sample = [{"id": i, "prediction": cer.sample_prediction} for i in inputs]

# Scoring a submission
predictions = load_predictions("predictions.jsonl")
cer.validate_predictions(inputs, predictions)
result = cer.score(inputs, references, predictions, **params)
result.headline_metric  # rank by this, using cer.direction
result.details["corpus"]  # every other number; store details privately
cer.summarise(result.details)  # the numbers safe to show publicly
```

`validate_ground_truth` scores with no Predictions, so it never calls a Judge Model and needs no key. `validate_ground_truth` requires the Inputs and the Ground Truth to hold exactly the same ids, every value to match its schema, and the Ground Truth to be scorable (for example every Gold Span inside its passage, no blank answer). `validate_predictions` requires exactly one Prediction per Input id, each matching `prediction_schema`.

An unregistered name raises `UnknownScorerError`. An unknown or invalid parameter raises `InvalidParameterError`. Differing id sets raise `IdMismatchError`, whose `missing_ids` and `extra_ids` list them in full. A value that does not match its schema raises `InvalidInputError`, `InvalidReferenceError` or `InvalidPredictionError`, so the backend can tell a bad submission from bad challenge data.

### Scorer names are immutable

A released Scorer name always computes the same thing. A release that changes an existing Scorer's numbers is a breaking change; the new computation is registered under a new name such as `cer_v2`. Challenges record the package version for audit only. See [docs/adr/0002-scorer-names-are-immutable.md](docs/adr/0002-scorer-names-are-immutable.md). The one exception so far is `cer`, which was moved to BDRC's method in place; see [docs/adr/0003-cer-follows-bdrc.md](docs/adr/0003-cer-follows-bdrc.md).

## Errors

Every failure raises `BuddhistEvalError` or a subclass. Invalid input is never turned into a score.

| Exception | When |
| --- | --- |
| `EmptyInputError` | Empty Reference on a single WER pair, an empty batch, a batch with nothing left to score, an empty or blank Answer Key entry, or a blank GEMBA-DA Reference. |
| `JudgeError` | `OPENROUTER_API_KEY` is not set when something needs judging, `BUDDHIST_EVAL_JUDGE_CONCURRENCY` is not a positive integer, or a judge call failed after its retries. |
| `MisalignedTextsError` | Gold and predicted document texts differ. |
| `InvalidSpanError` | A span is negative, ends before it starts, or runs past the text. |
| `InvalidHeadingError` | A Gold Heading has a depth below 1 or a start outside its text. |
| `MalformedEvalAIFileError` | The EvalAI JSON cannot be read into a filename-to-text mapping. |
| `MalformedJsonlError` | An Inputs, Ground Truth or Predictions JSONL file cannot be read into id-keyed rows. |
| `UnknownScorerError` | `get_scorer` is given a name that is not registered. |
| `InvalidParameterError` | A Scorer parameter is unknown, has the wrong type, is not an allowed choice, or is out of range. |
| `IdMismatchError` | Inputs and Ground Truth, or Inputs and Predictions, do not hold exactly the same ids. |
| `InvalidInputError` | An Input value does not match `input_schema`, a Scorer that reads Inputs has no Input for a Reference id, or a GEMBA-DA source text is blank. |
| `InvalidPredictionError` | A Prediction value does not match `prediction_schema`. |
| `InvalidReferenceError` | A Reference value does not match `reference_schema`, or the Ground Truth cannot be scored. |
| `BuddhistEvalError` | `iou_threshold` is outside `(0, 1]`, or `tolerance` is negative. |

## Development

```bash
pip install ".[dev]"
PYTHONPATH=src pytest
PYTHONPATH=src pytest --cov buddhist_eval
```

Public entry points live in `buddhist_eval`. Metric logic is in `src/buddhist_eval/core/`. The Scorer type and registry are in `core/scorer.py` and `core/registry.py`. Text preparation and the EvalAI and JSONL loaders are in `src/buddhist_eval/utils/`. Tests call only the public functions. The one exception is the GEMBA-DA tests: they run a fake OpenRouter on localhost and shorten `gemba`'s retry waits and timeout so the suite stays fast and never reaches the network.

## Additional documentation

- [GLOSSARY.md](GLOSSARY.md) — Reference, Prediction, Input, CER, WER, Span, Tag, Match, IoU Threshold, Judge Model, Judge Score, Scorer, Headline Metric, Direction, Public Summary.
- [docs/adr/0001-tibetan-scored-on-wylie.md](docs/adr/0001-tibetan-scored-on-wylie.md) — why Tibetan WER is scored on Wylie.
- [docs/adr/0003-cer-follows-bdrc.md](docs/adr/0003-cer-follows-bdrc.md) — why CER follows BDRC's reference scorer, changed in place.
- [docs/adr/0002-scorer-names-are-immutable.md](docs/adr/0002-scorer-names-are-immutable.md) — why a changed computation gets a new Scorer name.
- [docs/adr/0004-scorers-may-call-a-judge-model.md](docs/adr/0004-scorers-may-call-a-judge-model.md) — why `gemba_da` calls its Judge Model from inside the package, and what counts as its computation.
- [docs/help.md](docs/help.md) — where to ask questions.

## How to get help

- File an issue on the [bug tracker](https://github.com/BuddhistAI/buddhist-eval/issues).
- Email openpecha[at]gmail.com.
- Join the [OpenPecha Discord](https://discord.com/invite/7GFpPFSTeA).

## Terms of use

`buddhist-eval` is licensed under the [MIT License](LICENSE).
