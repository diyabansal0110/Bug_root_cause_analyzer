import json
import random
from collections import Counter

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)
from peft import PeftModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_MODEL = "./bug-model-v4"
DATA_PATH = "data/bugs.json"

SEED = 42
TEST_RATIO = 0.15

CATEGORIES = [
    "backend",
    "frontend",
    "performance",
    "compatibility",
    "data",
    "authentication",
    "other",
]


# ============================================================
# DEVICE
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DTYPE = (
    torch.float16
    if DEVICE == "cuda"
    else torch.float32
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("BUG ROOT CAUSE MODEL EVALUATION")
print("=" * 70)

print("\nLoading dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    original_data = json.load(f)


# ============================================================
# CLEAN DATA
# IMPORTANT:
# This must match train.py exactly.
# ============================================================

clean_data = []

for example in original_data:
    if not isinstance(example, dict):
        continue

    title = str(example.get("title", "")).strip()
    body = str(example.get("body", "")).strip()
    category = str(example.get("category", "")).strip().lower()

    if category not in CATEGORIES:
        continue

    if not title and not body:
        continue

    clean_data.append(
        {
            "title": title,
            "body": body,
            "category": category,
        }
    )

print(f"Total valid examples: {len(clean_data)}")


# ============================================================
# RECREATE EXACT SAME TEST SPLIT AS train.py
# ============================================================

random.seed(SEED)

by_category = {
    category: []
    for category in CATEGORIES
}

for example in clean_data:
    by_category[example["category"]].append(example)


train_examples = []
test_examples = []

print("\nCreating stratified split...")

for category in CATEGORIES:

    examples = list(by_category[category])

    # MUST be exactly the same as train.py
    random.shuffle(examples)

    total = len(examples)

    test_count = max(
        5,
        int(total * TEST_RATIO)
    )

    if test_count >= total:
        test_count = total - 1

    category_test = examples[:test_count]
    category_train = examples[test_count:]

    test_examples.extend(category_test)
    train_examples.extend(category_train)


# Same final shuffling as train.py
random.shuffle(train_examples)
random.shuffle(test_examples)


print(f"Training examples: {len(train_examples)}")
print(f"Test examples:     {len(test_examples)}")


# ============================================================
# TEST DISTRIBUTION
# ============================================================

test_counts = Counter(
    x["category"]
    for x in test_examples
)

print("\nTest distribution:")

for category in CATEGORIES:
    print(
        f"{category:20s}: "
        f"{test_counts.get(category, 0)}"
    )


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# ============================================================
# LOAD BASE MODEL
# ============================================================

print("Loading base model...")

try:
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=DTYPE,
    )
except TypeError:
    # Compatibility with older transformers versions
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=DTYPE,
    )


# ============================================================
# LOAD LORA ADAPTER
# ============================================================

print("Loading LoRA adapter...")

model = PeftModel.from_pretrained(
    model,
    LORA_MODEL,
)

model = model.to(DEVICE)
model.eval()

print(f"Model loaded on: {DEVICE}")


# ============================================================
# BUILD PROMPT
#
# CRITICAL:
# This is intentionally the SAME format used in train.py.
#
# Do NOT use apply_chat_template() here.
# The previous evaluate.py used a different prompt format,
# which means the model was evaluated on a prompt different
# from the one it was trained on.
# ============================================================

def build_prompt(example):

    bug_report = (
        str(example["title"])
        + "\n\n"
        + str(example["body"])
    )

    prompt = f"""### Instruction:
Classify the following software bug into exactly ONE category.

Available categories:
backend
frontend
performance
compatibility
data
authentication
other

Return ONLY the category name.
Do not provide an explanation.

### Bug Report:
{bug_report[:4000]}

### Category:
"""

    return prompt


# ============================================================
# SCORE ONE CATEGORY
#
# We calculate:
# P(category | exact training prompt)
#
# This is better aligned with the SFT training format.
# ============================================================

def score_category(example, category):

    prompt = build_prompt(example)

    # Prompt must NOT include the answer.
    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0].to(DEVICE)

    # Candidate answer.
    category_ids = tokenizer(
        category,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0].to(DEVICE)

    if category_ids.numel() == 0:
        return float("-inf")

    full_ids = torch.cat(
        [prompt_ids, category_ids],
        dim=0,
    ).unsqueeze(0)

    attention_mask = torch.ones_like(full_ids)

    with torch.no_grad():
        outputs = model(
            input_ids=full_ids,
            attention_mask=attention_mask,
        )

    logits = outputs.logits

    prompt_length = prompt_ids.shape[0]
    category_length = category_ids.shape[0]

    total_log_probability = 0.0

    for i in range(category_length):

        # Causal LM predicts token i from the previous token.
        position = prompt_length + i - 1

        token_logits = logits[
            0,
            position,
            :
        ]

        log_probs = torch.log_softmax(
            token_logits,
            dim=-1,
        )

        target_token = category_ids[i]

        total_log_probability += (
            log_probs[target_token].item()
        )

    # Normalize so multi-token category names are not
    # automatically penalized.
    return total_log_probability / category_length


# ============================================================
# PREDICT ONE EXAMPLE
# ============================================================

def predict(example):

    scores = {}

    for category in CATEGORIES:
        scores[category] = score_category(
            example,
            category,
        )

    prediction = max(
        scores,
        key=scores.get,
    )

    return prediction, scores


# ============================================================
# EVALUATE
# ============================================================

print("\n")
print("=" * 70)
print(
    f"EVALUATING {len(test_examples)} HELD-OUT EXAMPLES"
)
print("=" * 70)

confusion = {
    actual: {
        predicted: 0
        for predicted in CATEGORIES
    }
    for actual in CATEGORIES
}

correct = 0
results = []


for index, example in enumerate(
    test_examples,
    start=1,
):

    prediction, scores = predict(example)

    actual = example["category"]

    is_correct = prediction == actual

    if is_correct:
        correct += 1

    confusion[actual][prediction] += 1

    results.append(
        {
            "actual": actual,
            "prediction": prediction,
            "title": example["title"],
            "body": example["body"],
            "scores": scores,
        }
    )

    print(
        f"[{index:02d}/{len(test_examples)}] "
        f"Actual={actual:16s} "
        f"Predicted={prediction:16s} "
        f"{'✓' if is_correct else '✗'}"
    )


# ============================================================
# OVERALL ACCURACY
# ============================================================

accuracy = (
    correct / len(test_examples)
    if test_examples
    else 0.0
)

print("\n")
print("=" * 70)
print("OVERALL RESULT")
print("=" * 70)

print(
    f"\nCorrect:  {correct}/{len(test_examples)}"
)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n")
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

column_width = 14

header = (
    f"{'Actual':20s}"
    + "".join(
        f"{category[:10]:>{column_width}s}"
        for category in CATEGORIES
    )
)

print("\n" + header)
print("-" * len(header))

for actual in CATEGORIES:

    row = f"{actual:20s}"

    for predicted in CATEGORIES:
        row += (
            f"{confusion[actual][predicted]:{column_width}d}"
        )

    print(row)


# ============================================================
# PER-CATEGORY METRICS
# ============================================================

print("\n")
print("=" * 70)
print("PER-CATEGORY METRICS")
print("=" * 70)

metric_rows = []

for category in CATEGORIES:

    true_positive = confusion[category][category]

    actual_total = sum(
        confusion[category].values()
    )

    predicted_total = sum(
        confusion[actual][category]
        for actual in CATEGORIES
    )

    if predicted_total > 0:
        precision = (
            true_positive / predicted_total
        )
    else:
        precision = 0.0

    if actual_total > 0:
        recall = (
            true_positive / actual_total
        )
    else:
        recall = 0.0

    if precision + recall > 0:
        f1 = (
            2
            * precision
            * recall
            / (precision + recall)
        )
    else:
        f1 = 0.0

    metric_rows.append(
        {
            "category": category,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    )

    print(f"\n{category.upper()}")
    print(
        f"  Precision: {precision * 100:.2f}%"
    )
    print(
        f"  Recall:    {recall * 100:.2f}%"
    )
    print(
        f"  F1:        {f1 * 100:.2f}%"
    )


# ============================================================
# MACRO / WEIGHTED METRICS
# ============================================================

macro_precision = (
    sum(x["precision"] for x in metric_rows)
    / len(metric_rows)
)

macro_recall = (
    sum(x["recall"] for x in metric_rows)
    / len(metric_rows)
)

macro_f1 = (
    sum(x["f1"] for x in metric_rows)
    / len(metric_rows)
)

print("\n")
print("=" * 70)
print("MACRO AVERAGE")
print("=" * 70)

print(
    f"Precision: {macro_precision * 100:.2f}%"
)
print(
    f"Recall:    {macro_recall * 100:.2f}%"
)
print(
    f"F1:        {macro_f1 * 100:.2f}%"
)


# ============================================================
# WRONG PREDICTIONS
# ============================================================

wrong = [
    result
    for result in results
    if result["actual"] != result["prediction"]
]

print("\n")
print("=" * 70)
print(
    f"WRONG PREDICTIONS: {len(wrong)}"
)
print("=" * 70)


for index, result in enumerate(
    wrong,
    start=1,
):

    print("\n")
    print(
        f"{index}. {result['title']}"
    )

    print(
        f"   Actual:    {result['actual']}"
    )

    print(
        f"   Predicted: {result['prediction']}"
    )

    sorted_scores = sorted(
        result["scores"].items(),
        key=lambda x: x[1],
        reverse=True,
    )

    print("   Scores:")

    for category, score in sorted_scores:

        marker = (
            " <-- predicted"
            if category == result["prediction"]
            else ""
        )

        print(
            f"      {category:16s}: "
            f"{score:.4f}"
            f"{marker}"
        )


# ============================================================
# DONE
# ============================================================

print("\n")
print("=" * 70)
print("EVALUATION FINISHED")
print("=" * 70)