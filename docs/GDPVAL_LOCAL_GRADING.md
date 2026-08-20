# GDPval Local Grading Contract

## What Is Official

- The 220 gold tasks, reference files, expert deliverables, and public rubric
  items are official OpenAI GDPval dataset artifacts.
- GDPval's primary metric is blinded, occupation-expert pairwise preference.
- OpenAI also describes `evals.openai.com` as an experimental automated
  pairwise grader. Its result is a preference in `{0, 0.5, 1}`.

## What Is Local

`GDPvalLocalRubricGrader` is a project-local proxy. It uses the public rubric
items and Qwen3.5, but it is not OpenAI's grader and is not the primary GDPval
metric. Every result therefore contains:

```json
{
  "metric_namespace": "gdpval_local_rubric_proxy",
  "is_official": false,
  "primary_gdpval_metric": false,
  "official_preference": null
}
```

An imported result from the public OpenAI grader must use a separate namespace
and may only contain `0`, `0.5`, or `1`. Local scores and official preferences
must never be averaged together.

## Local Judge Input

For each submitted deliverable, the local judge receives:

1. The task request.
2. A bounded structural/content inspection of all reference files.
3. A bounded structural/content inspection of all submitted artifact files.
4. A chunk of at most 20 official public rubric items, including IDs and
   positive or negative point weights.

The inspector extracts spreadsheet sheets/cells/formulas/errors, DOCX text and
tables, PPTX slide text, PDF text and rendered pages, image dimensions, text,
notebooks, ZIP manifests, and media metadata when the required runtime exists.
Unsupported or genuinely visual evidence is reported as unknown rather than
guessed.

## Local Judge Output

Each rubric item returns:

```json
{
  "rubric_item_id": "...",
  "verdict": "met | not_met | unknown",
  "confidence": 0.0,
  "evidence": ["file/sheet/cell/page-specific evidence"],
  "inspection_method": "...",
  "weight": 2.0,
  "earned_points": 2.0
}
```

Positive points and triggered negative penalties are aggregated. The local
proxy is `clip(raw_points / positive_points_available, 0, 1)`. A score is only
published when the submitted artifact is valid and at least 80% of absolute
rubric weight has a known verdict. Otherwise `local_proxy_score` is null and
the unqualified value is retained only as `provisional_local_proxy_score`.

Malformed model output is retried three times. A still-invalid rubric chunk is
recorded as unknown with a warning; it does not abort the task or experiment.
