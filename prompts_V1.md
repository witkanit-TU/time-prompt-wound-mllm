# Prompts V1 — TIME-structured vs zero-shot (2026-12-03)

Design rule: both prompts share the same image, system role and **identical output schema**.
The only manipulated factor is the TIME step-by-step assessment, so any difference is not
attributable to structured output alone.

`run_pilot_V1.py` reads the fenced blocks below by their markers. Edit text inside the
fences only; keep the `<!-- ... -->` markers. `{SCHEMA}` is replaced with the schema block.

## System role (shared)
<!-- SYSTEM -->
```text
You are assisting a wound care specialist with assessment of a wound photograph for a research study. The image is de-identified. Base your answer only on what is visible in the image.
```

## Prompt A — zero-shot
<!-- PROMPT:zero_shot -->
```text
Look at this wound photograph.
Determine whether necrotic tissue (black/brown eschar or dry necrosis) and/or slough (yellow/white/grey fibrinous non-viable tissue) is present in the wound bed, and whether debridement is indicated.
Respond ONLY with valid JSON matching the schema below. Set "time_assessment" to null. Do not add any other text.
{SCHEMA}
```

## Prompt B — TIME-structured
<!-- PROMPT:time_structured -->
```text
Look at this wound photograph.
Before answering, assess the wound systematically using the TIME framework of wound bed preparation:
T - Tissue: identify each tissue type in the wound bed (granulation, slough, necrosis/eschar, epithelial, other) and estimate its percentage of the wound area (the five values must sum to 100).
I - Infection/inflammation: note visible signs (erythema, purulence, friable granulation); odour cannot be assessed from a photograph.
M - Moisture: dry, moist, or excessive exudate.
E - Edge: advancing, rolled/epibole, undermined, macerated, or not assessable.
Then, based on T, determine whether necrotic tissue and/or slough is present and whether debridement is indicated.
Respond ONLY with valid JSON matching the schema below. Fill in "time_assessment". Do not add any other text.
{SCHEMA}
```

## Output schema (shared)
<!-- SCHEMA -->
```text
{
  "time_assessment": {
    "tissue_percent": {"granulation": 0, "slough": 0, "necrosis": 0, "epithelial": 0, "other": 0},
    "infection_signs": "string",
    "moisture": "dry | moist | excessive | not_assessable",
    "edge": "string"
  },
  "necrosis_present": true or false,
  "slough_present": true or false,
  "debridement_indicated": true or false,
  "debridement_type": "none | autolytic_or_enzymatic | sharp_or_surgical",
  "confidence": integer 0-100
}
```

## Notes
- `nonviable_present` = necrosis_present OR slough_present is derived in the analysis script, not asked of the model.
- Record exact model IDs, run dates and settings (config_V1.yaml + raw log) for TRIPOD-LLM reporting.
- Freeze this file before the main study; any change after the pilot = new version (V2).
