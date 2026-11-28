
import json
import re
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# ==========================================
# 1. BUILD THE EVALUATION PROMPT
# ==========================================

def build_evaluation_prompt(case, criteria, countermeasures):

    criteria_text = "\n".join(
        f'{c["id"]}: {c["name"]}'
        for c in criteria
    )

    countermeasures_text = "\n".join(
        f'{cm["id"]}: {cm["name"]}'
        for cm in countermeasures
    )

    expected_ids = [
        cm["id"] for cm in countermeasures
    ]

    case_text = json.dumps(
        case,
        ensure_ascii=False,
        indent=2
    )

    prompt = f"""
You are an expert decision-support assistant
helping Law Enforcement Agencies select
countermeasures against fake news.

TASK:
Evaluate the performance of each countermeasure
in the context of the provided fake-news case.

EVALUATION CRITERIA:
{criteria_text}

ADDITIONAL CONSIDERATIONS:
- C1: Consider media landscape and freedom of the press.
- C3: Consider legitimate mixing of topics,
  frequency and sources.
- C4: Consider poverty, social exclusion,
  social polarization and extremist narratives.

COUNTERMEASURES:
{countermeasures_text}

FAKE-NEWS CASE:
{case_text}

SCORING:
- Assign an integer score between 1 and 10.
- 1 means very low performance.
- 10 means very high performance.
- Evaluate every criterion independently.
- Evaluate performance in the context of this case.
- Do not confuse criterion importance with performance.
- Do not invent facts.
- Use the criterion order C1, C2, C3, C4, C5.

OUTPUT:
Return only a valid JSON object.

The object must contain exactly these keys:
{json.dumps(expected_ids)}

Each key must map to a list of exactly five integers,
corresponding to C1, C2, C3, C4 and C5.

Do not include Markdown, comments or additional text.
"""

    return prompt


# ==========================================
# 2. SEND THE PROMPT TO OLLAMA
# ==========================================

def evaluate_countermeasures(
    client,
    model,
    prompt,
    temperature=0
):

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a structured MCDA evaluation engine. "
                    "Follow the requested JSON format strictly."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature
    )

    return response.choices[0].message.content


# ==========================================
# 3. PARSE THE LLM RESPONSE
# ==========================================

def parse_llm_response(raw_response):

    cleaned = raw_response.strip()

    # Remove Markdown code fences if present
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned,
        flags=re.IGNORECASE
    ).strip()

    try:
        data = json.loads(cleaned)

    except json.JSONDecodeError:

        # Try extracting the JSON object
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("No valid JSON object found.")

        data = json.loads(cleaned[start:end + 1])

    if not isinstance(data, dict):
        raise ValueError("The LLM response must be a JSON object.")

    return data


# ==========================================
# 4. VALIDATE THE SCORES
# ==========================================

def validate_scores(
    scores,
    countermeasures,
    criteria,
    min_score=1,
    max_score=10
):

    expected_ids = [
        cm["id"] for cm in countermeasures
    ]

    n_criteria = len(criteria)

    missing = set(expected_ids) - set(scores.keys())
    extra = set(scores.keys()) - set(expected_ids)

    if missing:
        raise ValueError(f"Missing countermeasures: {missing}")

    if extra:
        raise ValueError(f"Unexpected countermeasures: {extra}")

    validated = {}

    for cm_id in expected_ids:

        values = scores[cm_id]

        if not isinstance(values, list):
            raise ValueError(
                f"{cm_id}: scores must be a list."
            )

        if len(values) != n_criteria:
            raise ValueError(
                f"{cm_id}: expected {n_criteria} scores, "
                f"received {len(values)}."
            )

        for value in values:

            if type(value) is not int:
                raise ValueError(
                    f"{cm_id}: scores must be integers."
                )

            if not min_score <= value <= max_score:
                raise ValueError(
                    f"{cm_id}: score {value} is outside "
                    f"the allowed range."
                )

        validated[cm_id] = values

    return validated


# ==========================================
# 5. BUILD THE DECISION MATRIX
# ==========================================

def build_decision_matrix(
    scores,
    countermeasures,
    criteria
):

    criterion_ids = [
        c["id"] for c in criteria
    ]

    matrix = pd.DataFrame.from_dict(
        scores,
        orient="index",
        columns=criterion_ids
    )

    matrix.index.name = "countermeasure_id"

    return matrix


# ==========================================
# 6. SAVE EXPERIMENTAL RESULTS
# ==========================================

def save_evaluation(
    scores,
    matrix,
    raw_response,
    scenario_id,
    model,
    criteria,
    output_dir="data/llm_evaluations",
    case=None
):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = model.replace(":", "_").replace("/", "_")

    prefix = f"{scenario_id}_{model_name}"

    record = {
        "scenario_id": scenario_id,
        "model": model,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "criteria_order": [
            c["id"] for c in criteria
        ],
        "case": case,
        "scores": scores
    }

    json_path = output_dir / f"{prefix}.json"
    csv_path = output_dir / f"{prefix}.csv"
    raw_path = output_dir / f"{prefix}_raw.txt"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=4)

    matrix.to_csv(
        csv_path,
        encoding="utf-8-sig"
    )

    raw_path.write_text(
        raw_response,
        encoding="utf-8"
    )

    return {
        "json": json_path,
        "csv": csv_path,
        "raw": raw_path
    }


print("CounterMeasureAI LLM module created successfully!")
