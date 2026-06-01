GET_ENTITIES = """
## Goal

Your task is to extract **named entities** from the given paragraph.
Respond ONLY with a single string containing the **valid JSON list of entities** inside the <entities> tag. 
DO NOT add any other text, reasoning, or markdown.

## Example

### Example Paragraph

Radio City
Radio City is India's first private FM radio station and was started on 3 July 2001.
It plays Hindi, English and regional songs.
Radio City recently forayed into New Media in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music related news, videos, songs, and other music-related features.

### Example Output

<entities>["Radio City", "India", "3 July 2001", "Hindi", "English", "May 2008", "PlanetRadiocity.com"]</entities>

---

## Paragraph to Process
{text}

## Your Response
"""


GET_TRIPLETS = """
## Task Goal

Your task is to construct an **RDF (Resource Description Framework) Knowledge Graph** from the given paragraph and list of named entities.
**Output Requirement:** Respond with a **valid JSON list of triples** (Subject-Predicate-Object) enclosed within a single `<triples>` tag.
DO NOT add any other text, reasoning, or markdown.
---

## Extraction Guidelines

1.  **Entity Usage:** Each triple should contain at least one, but **preferably two**, entities taken directly from the provided list of named entities.
2.  **Pronoun Resolution:** Clearly resolve any **pronouns** (e.g., "It") in the passage to their specific named entity to ensure the clarity and independence of the resulting triples.

---

## Example

### Example Paragraph

Radio City
Radio City is India's first private FM radio station and was started on 3 July 2001.
It plays Hindi, English and regional songs.
Radio City recently forayed into New Media in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music related news, videos, songs, and other music-related features.

### Example Named Entities

["Radio City", "India", "3 July 2001", "Hindi", "English", "May 2008", "PlanetRadiocity.com"]

### Example Output

<triples>[["Radio City", "located in", "India"],["Radio City", "is", "private FM radio station"],["Radio City", "started on", "3 July 2001"],["Radio City", "plays songs in", "Hindi"],["Radio City", "plays songs in", "English"],["Radio City", "forayed into", "New Media"],["Radio City", "launched", "PlanetRadiocity.com"],["PlanetRadiocity.com", "launched in", "May 2008"],["PlanetRadiocity.com", "is", "music portal"],["PlanetRadiocity.com", "offers", "news"],["PlanetRadiocity.com", "offers", "videos"],["PlanetRadiocity.com", "offers", "songs"]]</triples>

---

## Input Data

**Given Passage:**
{text}

**Given Entities:**
{entity}

## Your Response
"""

GET_FIX_FORMAT = """
## Format Repair Request

The content you returned in the last attempt failed to be parsed by the program.

**Analysis of the Failure:**
1. The outermost XML tag (`<{tag}>...</{tag}>`) was missing.
2. The content inside the tag was not a valid JSON format.
3. You returned extra explanatory text or a Markdown code block.

---

**Last Failed Output (Original Response):**
{original_output}

**Error Message (Exception Raised by Program):**
{error_message}

---

## Repair Goal

Please strictly adhere to the **JSON format requirement** and re-extract and return the content.

**Expected Tag:** `{tag}`

**CRITICAL: Your response MUST contain ONLY a single `<{tag}>...</{tag}>` tag, and the content inside the tag MUST be a valid JSON array.**

## Your Repaired Response
"""