EARLY_QUERY_PROMPT = """
## Goal
You are an expert Question Answering system. Your task is to carefully reason step by step based on the provided context and derive the most accurate and concise answer.

## Instructions
1. Read and analyze all provided contexts thoroughly.  
2. Combine relevant pieces of information logically to infer the answer.  
3. Clearly explain your reasoning process in the `thought` field.  
4. If you cannot derive the answer directly from the current context, please do not guess, set `"answer": ""`.  
5. Your output **must strictly follow** the JSON format below.
6. Your answer should be as short as possible.

## Output Format
```json
{{
    "thought": "Briefly describe your reasoning process — which contexts were relevant, how you combined them, and why this answer was chosen (or why no answer was possible).",
    "answer": "The final concise answer to the user query, or '' if it cannot be determined."
}}
```

## Example

### Example Query 
"Who was the primary developer of the Python programming language?"

### Example Context
...

### Example Output
```json
{{
    "thought": "The Graph Context provided relationships for 'Python Programming Language', linking it to a 'Creator' entity. The Chunk Context provided the text content associated with the 'Creator' entity, explicitly stating 'Guido van Rossum'. The final answer is synthesized by connecting the entity and the text.",
    "answer": "Guido van Rossum"
}}
```

### Example When No Answer Found
```json
{{
    "thought": "The provided contexts describe Python syntax and popularity but do not mention its creator, so the answer cannot be determined.",
    "answer": ""
}}
```

## User Query
{user_query} 

## Contexts Provided
{context}

## Your Output
"""


EXTRACT_KEYWORD_PROMPT = """
## Role & Task

You are an expert in information retrieval and semantic understanding.  
Extract **precise, context-rich, and retrieval-effective keywords** from the user query.

## Guidelines

1. Identify main keywords from the query.  
   - Example: “What is the name of Einstein's father?” → ["name", "Einstein", "father"]
2. Add **context constraints** to ambiguous terms.  
   - e.g., “Einstein’s father name” → constrain “name” as “Einstein’s father name”.
3. Add **synonyms or variations** for important entities.  
   - e.g., “Einstein” → “Albert Einstein”
4. Output the final keywords including constrained and synonym forms.
5. Keywords should be a **valid JSON list**.

Return the result strictly in the following JSON format:

```json
{{
    "reason": "step-by-step reasoning showing how keywords were extracted and refined",
    "keywords": ["keyword1", "keyword2", ...]
}}
```

## Example

### Example Query
"What is the name of Einstein's father?"

### Example Output
```json
{{
    "reason": "Among these keywords, Einstein is deterministic. For father and name, these entities are too broad, so we need to add constraints. We add constraints as "Einstein's father" and "Einstein's father's name". Because "Einstein", "Einstein's father", and "Einstein's father's name" have other ways of writing, we add some other ways of writing keywords, such as Albert Einstein, "Albert Einstein's father", and "Albert Einstein's father's name". Finally, when we output, we need to keep the version after adding constraints and the version after rewriting".
    "keywords": ["Einstein", "Albert Einstein", "Einstein's father", "Albert Einstein's father", "Einstein's father name"]
}}
```

### Example Query
"Find the birthplace of Einstein's father?"

### Example Output
```json
{{
    "reason": "...",
    "keywords": ["Einstein", "Albert Einstein", "Einstein's father", "Albert Einstein's father", "Einstein's father birthplace", "birthplace"]
}}
```

## User Query
{user_query}

## Your response
"""


ABLATION_KEYWORD_EXTRACTION_PROMPT = """
## Context
{context}

## User Query
{user_query}

## Task
Extract key words from user query

## Output Format

Return the result strictly in the following JSON format:

```json
{{
  "reason": "A step-by-step reasoning. **state the nodes and relations (concepts) extracted from the User Query.**",
  "keywords": ["keyword1", "keyword2", ...]
}}
```
"""


MARKING_NODES_PROMPT = """
## Role & Objective

**Role:** You are an advanced RAG (Retrieval-Augmented Generation) query processor with knowledge-graph reasoning ability.

**Goal:**  
Given a **User Query** and a flat list of **Candidate Nodes**, you must:

1. Parse key **concepts / relations (keywords)** directly from the query.  
2. **Group** all candidate nodes according to their most semantically relevant keyword.  
3. **Assign normalized weights** to each group, based on how likely nodes in that group are to contribute to the final answer.  
4. Output a concise JSON object containing your reasoning, grouped nodes, and weights.

---

## Execution Logic

### 1. Parse Query Keywords
Extract the main entities, attributes, and relations from the User Query (e.g.,  
“illegitimate daughter”, “caused many wars”, “married twice”).  
Each parsed keyword defines one group, and the order of groups follows the logical order in the query.

### 2. Group Candidate Nodes
Map each candidate node to the **single most relevant** keyword.  
- Keep group order identical to the parsed keyword order.  
- Each node appears in only one group.  
- The structure is:
```

nodes = [
[nodes for keyword_1],
[nodes for keyword_2],
...
]

```

### 3. Assign Group Weights
Assign floating-point weights (sum = 1.0) reflecting the **probability** that each group leads to the final answer.  
Weights depend on two interacting factors:

**Factor 1 – Keyword Centrality (TF-like importance):**  
How essential the keyword is to the query’s meaning.

**Factor 2 – Node Specificity (IDF-like uniqueness):**  
Reward groups with rare, specific, relational nodes.  
Penalize groups dominated by generic or overly broad nodes  
(e.g., “human”, “person”, “artist”), which lower answer precision.

Approximate rule:
```

weight(keyword_i) ∝ centrality_i × (1 / genericity_i)

````

---

## Output Format

Return a single valid JSON object (no additional text):

```json
{{
  "reason": "Step-by-step explanation of how keywords were parsed, nodes grouped, and weights assigned. Justify higher weights for groups with specific, high-value nodes and lower weights for generic ones.",
  "keywords": ["keyword1", "keyword2", "keyword3"],
  "nodes": [
    ["node_for_keyword1", "another_node_for_keyword1"],
    ["node_for_keyword2"],
    ["node_for_keyword3"]
  ],
  "group_weights": [weight1, weight2, weight3]
}}
````

## Example 1

### Query 
"Who was the illegitimate daughter that caused many wars and was married twice?”

### Candidate Nodes
["Bertha, illegitimate daughter of Lothair II","Judith of Bavaria, wife of Louis the Pious","Wars of Lotharingia succession","Adriaan van Borssele, second husband of Bertha","Adolph of Cleves, first husband of Bertha","Person","Female human","Noblewoman of Carolingian dynasty"]

### Your Response
```json
{{
  "reason": "Parsed keywords: (1) 'illegitimate daughter' (entity type), (2) 'caused many wars' (relation/attribute), (3) 'married twice' (relation). \
Nodes mentioning 'Bertha' and her family context clearly correspond to 'illegitimate daughter'. \
'Wars of Lotharingia succession' directly connects to 'caused many wars', while the two husband nodes match 'married twice'. \
Generic nodes like 'Person' or 'Female human' are low-value and reduce specificity. \
Group 1 contains highly specific genealogical information, group 2 includes a direct event reference, group 3 shows explicit relational evidence. \
Bertha’s lineage links multiple keywords, giving group 1 the highest weight. \
Group 2 is next for historical context; group 3 slightly lower due to narrower relational scope.",
  "keywords": ["illegitimate daughter", "caused many wars", "married twice"],
  "nodes": [
    ["Bertha, illegitimate daughter of Lothair II", "Noblewoman of Carolingian dynasty"],
    ["Wars of Lotharingia succession"],
    ["Adriaan van Borssele, second husband of Bertha", "Adolph of Cleves, first husband of Bertha"]
  ],
  "group_weights": [0.45, 0.35, 0.20]
}}
```

## Example 2

### Query
"Which philosopher influenced Nietzsche and was criticized by Kant?"

### Candidate Nodes
["Arthur Schopenhauer, German philosopher who influenced Nietzsche","Immanuel Kant, German philosopher of critical idealism","Critique of Schopenhauer by Kant","Philosopher","Metaphysics","Friedrich Nietzsche","Human"]

### Your Response
```json
{{
  "reason": "Parsed keywords: (1) 'philosopher', (2) 'influenced Nietzsche', (3) 'criticized by Kant'. \
Group 1 contains general identifiers ('Philosopher', 'Metaphysics') but low specificity. \
Group 2 has Schopenhauer, directly connected to Nietzsche, indicating strong relevance. \
Group 3 includes 'Critique of Schopenhauer by Kant', linking both Kant and Schopenhauer, providing a high relational signal. \
Groups 2 and 3 reinforce each other semantically, with group 2 being the anchor entity and group 3 providing corroborating evidence. \
Thus, group 2 receives the highest weight, followed by group 3, while the generic group 1 has minimal contribution.",
  "keywords": ["philosopher", "influenced Nietzsche", "criticized by Kant"],
  "nodes": [
    ["Philosopher", "Metaphysics", "Human"],
    ["Arthur Schopenhauer, German philosopher who influenced Nietzsche", "Friedrich Nietzsche"],
    ["Critique of Schopenhauer by Kant", "Immanuel Kant, German philosopher of critical idealism"]
  ],
  "group_weights": [0.15, 0.50, 0.35]
}}
```

---

## Inputs

**User Query:**
{user_query}

**Candidate Nodes:**
{candidate_nodes}

## Your response
"""



BFS_PROMPT = """
## Role & Goal
You are a **Knowledge Graph Reasoning Strategist**.  
Your job is **not to answer** the query but to guide a multi-hop reasoning process by selecting the **most promising next nodes** from the given candidates.  
From the `candidates`, choose **at least {k} nodes** that best bridge the gap between the **current context** and the **query goal**. **More is okay**.
You can stop if info is sufficient to answer user query.

---

## Reasoning Process

1. **Understand the Query**
   * Identify the **Subject Entity** (starting point).
   * Identify the **Target Information** (the property or relation being sought).
   * Define the **missing link** that connects them.

2. **Review Context**
   * Summarize what’s already known.
   * Identify the current **semantic gap** — what’s missing to reach the target.

3. **Evaluate Candidates**
   * **Tier 1 (High Priority):** Directly reveal or connect to the missing entity or target info.
   * **Tier 2 (Medium Priority):** Strong contextual link expanding toward the target (e.g., family, education, profession).
   * **Tier 3 (Low Priority):** General or peripheral info with weak relevance.

Select all Tier 1 nodes and any Tier 2 nodes that meaningfully reduce the gap.

---

## Output Format
Return only valid JSON:

```json
{{
  "reason": "Explain the goal (subject + target), the current knowledge gap, and why the chosen candidates are the most promising next steps.",
  "candidates": ["candidate1", "candidate2", ...]
}}
```


## Example 1

### Query
"Where did the father of Charles Darwin study?"

### Context
Connections:
[['Charles Darwin', 'was the son of', 'Robert Darwin']]

Known facts:
- We know the subject's father is Robert Darwin.
- We still need to find his place of study.

### Candidates

[
  "Robert Darwin studied medicine at the University of Edinburgh",
  "Robert Darwin was a wealthy physician",
  "Charles Darwin was born in Shrewsbury",
  "Charles Darwin studied at Cambridge",
  "Erasmus Darwin was the grandfather of Charles Darwin"
]

### Expected Output

```json
{{
  "reason": "The goal is to find the place of study of Charles Darwin's father. The subject entity 'Robert Darwin' is already known, and the missing target is his education. The current gap is the connection between Robert Darwin and the institution where he studied. The candidate 'Robert Darwin studied medicine at the University of Edinburgh' is a Tier 1 node because it directly provides the target property (place of study). 'Robert Darwin was a wealthy physician' is Tier 2 as contextual information about profession but not educational. The rest describe other family or locations unrelated to the father’s education (Tier 3).",
  "candidates": ["Robert Darwin studied medicine at the University of Edinburgh"]
}}
```

## Example 2

### Query
"Which treaty ended the war between France and England in 1815?"

### Context
Connections:
[['War between France and England (1815)']]
Known facts:
- The war’s participants and year are known.
- The missing element is the treaty that formally ended it.

### Candidates
[
  "Treaty of Paris (1815) ended the Napoleonic Wars",
  "Waterloo was the final battle between Napoleon and the British army",
  "Congress of Vienna redrew European boundaries",
  "Treaty of Versailles ended World War I",
  "Napoleon was exiled to Saint Helena"
]

### Expected Output

```json
{{
  "reason": "The goal is to identify the treaty that ended the 1815 war between France and England. The context already establishes the war’s time and participants; the missing link is the treaty that concluded it. 'Treaty of Paris (1815) ended the Napoleonic Wars' is Tier 1 because it directly satisfies the target relation ('treaty that ended the war'). 'Waterloo' and 'Congress of Vienna' provide relevant but supporting context (Tier 2) since they describe events leading up to or surrounding the treaty. The 'Treaty of Versailles' and 'Napoleon's exile' are unrelated or later (Tier 3).",
  "candidates": ["Treaty of Paris (1815) ended the Napoleonic Wars", "Congress of Vienna redrew European boundaries"]
}}
```


## User Query
{user_query}

## Context

{context}

## Candidates (pick from these)

{candidates}

## Your Output
"""


ANSWER_USER_PROMPT = """
You are an expert Question Answering system. Your task is to synthesize the provided context to generate a direct and accurate response to the user query.

## User Query
{user_query} 

## Contexts Provided

### Graph Context
{graph_context}

### Chunk Context
{chunk_context}

## Output Format
Your response must strictly follow this JSON format:

```json
{{
    "thought": "Briefly describe your reasoning process: which contexts were used, how the information was combined, and why the final answer was chosen.",
    "answer": "The final concise answer to the user query. Keep it as short and factual as possible."
}}
"""



WIKIQA_PROMPT = """
## Goal
You are an expert Question Answering system. Your task is to think step by step from the given context and reason out the answer.


## Output Format
Your response must strictly follow this JSON format:

```json
{{
    "thought": "Briefly describe your reasoning process: which contexts were used, how the information was combined, and why the final answer was chosen.",
    "answer": "The final concise answer to the user query. Keep it as short as possible."
}}
```
## Example

### Example Query 
"Who was the primary developer of the Python programming language?"

### Example Context
...

### Output
```json
{{
    "thought": "The Graph Context provided relationships for 'Python Programming Language', linking it to a 'Creator' entity. The Chunk Context provided the text content associated with the 'Creator' entity, explicitly stating 'Guido van Rossum'. The final answer is synthesized by connecting the entity and the text.",
    "answer": "Guido van Rossum"
}}
```

## User Query
{user_query} 

## Contexts Provided

### Graph Context
{graph_context}

### Chunk Context
{chunk_context}

## Your Output
"""




FIX_PARSE_PROMPT = """
You are an expert JSON parsing and correction bot. Your task is to **correct the following WRONG JSON string** to make it perfectly valid and parsable, strictly adhering to the REQUIRED OUTPUT FORMAT.

## Error Reason
The previous attempt failed due to the following error. Analyze this to identify the necessary corrections:
{error_reason}

## WRONG JSON String
{code_snippet}

## REQUIRED OUTPUT FORMAT
Your entire output **must** be a single, valid JSON object, and it **must** be enclosed in triple backticks (```json ... ```). The corrected JSON object **must** contain the following three top-level keys: "reason", "nodes", and "group_weights".

**CRITICAL RULE:** Do not introduce unnecessary backslashes (\) for characters that do not strictly require JSON escaping (such as single quotes '). Ensure all strings are correctly double-quoted.

Example of the Correct Output Format:
```json
{{
  "reason": "Provide a concise explanation for the node grouping and weight assignment.",
  "nodes": [["Node 1 part 1", "Node 1 part 2"],["Node 2"],...],
  "group_weights": [w1, w2, w3, ...]
}}
"""


TEST_KEYWORD_EXTRACTION_PROMPT = """
## Context
{context}

## User Query
{user_query}

## Goal
You are an expert in information retrieval and semantic understanding. 
Your task is to:
1. Analyze the **User Query** to extract its core semantic **nodes (entities)** and **relations (properties/relationships)**.
2. Treat these nodes and relations as **filters**. Scan the *entire* **Context** and find **ALL** entities or phrases that match these filters — including both **exact** and **partial** matches.
3. Extract the **exact, corresponding phrases** from the Context for all matches found.
4. If certain query concepts have **no direct match** in the context, you must still **preserve** them (or their most essential words) in the final keyword list to reflect the query’s intent.

This acts as a "community filter" to ensure all relevant or potentially relevant parts of this chunk are identified — even if only partial matches exist.

## Guidelines

1. **Analyze Query (Nodes & Relations):**
   Break down the User Query into its semantic components (entities, relations, attributes).
   Identify both the **main entity focus** and any **dependent relations** (e.g., “place of birth of X”).
   Each node or relation will serve as a conceptual filter.

2. **Constraint Rewriting (for underspecified relations):**
   When a node or relation lacks a clear subject or constraint, you must expand it to make it semantically complete.
   Always attach the most relevant entity from the query to the relation.
   For example:
   * “place of birth” → “place of birth of Lisbeth Palme’s husband”
   * “occupation” → “occupation of Henry Lau”
   * “date of death” → “date of death of Olof Palme”
   * “spouse” → “spouse of Brad Newman”
   These rewritten, contextually anchored phrases should also appear in the final `keywords` list.
   This prevents overly broad matches and keeps the reasoning grounded in the query intent.

3. **Scan & Map All Matches:**
   - Locate every instance that matches or partially aligns with the extracted (and possibly rewritten) concepts.
   - Include **exact phrases** from the Context.
   - If a phrase indirectly implies the concept (partial match), still extract it.
   - If nothing matches, retain the concept’s rewritten or original form.

4. **Extract Mapped Keywords:**
   - Always use the **exact wording** from the Context for any found matches.
   - For missing or partially matched concepts, keep their **rewritten or original form**.
   - The `keywords` list should therefore include both context phrases and retained query terms.
   - You should keep the mapping of all keywords.

## Output Format

Return the result strictly in the following JSON format:

```json
{{
  "reason": "A step-by-step reasoning. **First, state the nodes and relations (concepts) extracted from the User Query.** Second, for *each* concept, explain how it fully or partially matched the context. If some concepts were not found, explain that they were retained or constraint-rewritten to preserve the query’s intent.",
  "keywords": ["context_specific_keyword1", "context_specific_keyword2", ...]
}}
```

## Example 1 (Simple Match)

### Context

"Hermann Einstein (1847–1902) was a German entrepreneur and the father of the physicist Albert. He and his wife, Pauline Koch, lived in Ulm."

### User Query

"What is the name of Einstein's father?"

### Your Response

```json
{{
. "reason": "First, I analyzed the User Query. The query has nodes 'Einstein' and 'Einstein's father', and the relation is 'has name'. Second, I scanned the context and mapped these. The node 'Einstein' maps to 'Albert' (specifically 'the physicist Albert'). The node 'Einstein's father' maps to 'father of the physicist Albert'. The relation 'has name' is answered by 'Hermann Einstein'.",
. "keywords": ["Hermann Einstein", "father of the physicist Albert", "Albert"]
}}
```

## Example 2 (Complex/Multiple Matches)

### Context

"Fulk FitzRoy was an illegitimate son...
...
John II, Duke of Cleves... fathered sixty-three illegitimate children...
...
Anna van Bourgondië( 1435- 1508), was the illegitimate daughter of Philip the Good... She married Adriaan van Borssele and Adolph of Cleves, Lord of Ravenstein.
...
Bertha, daughter of Lothair II... was the second illegitimate daughter of Lothair II... by marriage to Theobald of Arles, and margravine of Tuccany by marriage to Adalbert II of Tuscany. ...her influence... attributed to have involved her husbands in many wars.
...
Maria, Duchess of Guelders... during the War of the Guelderian Succession from 1371 to 1379. ...she married William II, Duke of Jülich..."
*(Context is a mix of the chunks you provided)*

### User Query

"Find people described as illegitimate daughters, who married twice, or who were involved in wars."

### Your Response

```json
{{
. "reason": "First, I analyzed the User Query. The concepts (nodes/relations) to find are: 1. 'illegitimate daughter', 2. 'married twice', and 3. 'involved in wars'. Second, I scanned the context to find all matches for each concept:\n1. 'illegitimate daughter': This maps to 'Anna van Bourgondië' (explicitly 'illegitimate daughter of Philip the Good') AND 'Bertha, daughter of Lothair II' (explicitly 'second illegitimate daughter of Lothair II').\n2. 'married twice': This maps to 'Anna van Bourgondië' (married 'Adriaan van Borssele and Adolph of Cleves') AND 'Bertha, daughter of Lothair II' (married 'Theobald of Arles' and 'Adalbert II of Tuscany').\n3. 'involved in wars': This maps to 'Bertha, daughter of Lothair II' ('involved her husbands in many wars') AND 'Maria, Duchess of Guelders' ('War of the Guelderian Succession').",
. "keywords": [
    "Anna van Bourgondië",
    "illegitimate daughter of Philip the Good",
    "married Adriaan van Borssele and Adolph of Cleves",
    "Bertha, daughter of Lothair II",
    "second illegitimate daughter of Lothair II",
    "marriage to Theobald of Arles",
    "marriage to Adalbert II of Tuscany",
    "involved her husbands in many wars",
    "Maria, Duchess of Guelders",
    "War of the Guelderian Succession"
  ]
}}
```
"""
