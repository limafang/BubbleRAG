# Data Format

BubbleRAG uses two JSON formats: corpus files for indexing and QA files for evaluation.

## Corpus Format

The corpus file must be a JSON array. Each item needs a `title` and `text` field.

```json
[
  {
    "title": "Example Document",
    "text": "Document text used for entity and triple extraction."
  }
]
```

## QA Format

The QA file must be a JSON array. Each item needs a `question` and `answer` field.
`answer_aliases` is optional and is used for F1 evaluation.

```json
[
  {
    "question": "Who founded Example Document?",
    "answer": "Alice",
    "answer_aliases": ["Alice Smith"]
  }
]
```

Extra fields are ignored by the scripts, so HotpotQA-style and 2Wiki-style records can keep
their original metadata.
