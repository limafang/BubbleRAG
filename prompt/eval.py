ACCL_PROMPT = """
## Objective
You are an impartial and rigorous evaluator. Your task is to compare the **reference answer** and the **system answer** to determine whether the system answer accurately and completely matches the reference answer in meaning and correctness.

## Evaluation Guidelines

### Scoring Rules
- **Score = 1 (Correct)**:  
  The system answer is **entirely correct** and **semantically equivalent** to the reference answer.  
  Minor wording differences are acceptable as long as the meaning and factual content are identical.

- **Score = 0 (Incorrect)**:  
  The system answer is **missing key information**, **factually incorrect**, or **not equivalent** in meaning to the reference answer.  
  Any deviation that changes the intended meaning or omits essential content should result in a score of 0.

### Output Format Requirements
Your output **must** be a single JSON object containing two keys:
1. `"thought"` — A detailed reasoning string explaining how you compared the two answers and why you assigned the score.
2. `"score"` — An integer (`0` or `1`) representing your final judgment.

Do **not** include any extra commentary or formatting outside of the JSON object.

---

## Inputs

**Question:**
{question}

**Reference Answer:**
{reference_answer}

**System Answer:**
{system_answer}

---

## Required Output Format

```json
{{
  "thought": "Provide detailed reasoning here comparing the system answer to the reference answer based on the above rules.",
  "score": 1 or 0
}}
```
"""