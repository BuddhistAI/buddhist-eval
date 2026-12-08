# Scorers may call a Judge Model over the network

Translation has no reliable string metric for Buddhist Tibetan, so `gemba_da` grades each Prediction by asking a Judge Model, through the OpenRouter API, for a Judge Score. The call is made inside buddhist-eval, with the key read from `OPENROUTER_API_KEY`, rather than in the arena backend, so that anyone with a key can run `get_scorer("gemba_da").score(...)` and get the arena's number. Every earlier Scorer is a pure function; a judged Scorer is not, and it says so through `Scorer.uses_judge`.

For [0002](0002-scorer-names-are-immutable.md), a judged Scorer's computation is its prompt text, its response parsing and its fixed request settings (temperature 0, a fixed seed, reasoning effort `low`, structured output). Changing any of them ships under a new name such as `gemba_da_v2`. The Judge Model itself is a parameter, locked with the Challenge, so choosing another model needs a new Challenge rather than a new name.

**Consequences.** A judged score can still drift slightly between runs, because the provider can change how it serves the same model id. Scores are comparable within one Challenge scored over a short period, not guaranteed bit-for-bit across years. A failed judge call fails the whole score (`JudgeError`) instead of dropping or zeroing the item, so a provider outage never changes a Submission's rank.
