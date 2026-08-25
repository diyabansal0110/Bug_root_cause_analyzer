import json
import random
from collections import Counter

import torch

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
)

from peft import LoraConfig

from trl import SFTTrainer


# ============================================================
# SETTINGS
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

OUTPUT_DIR = "./bug-model-v4"

DATA_PATH = "data/bugs.json"

SEED = 42

TEST_RATIO = 0.15


# ============================================================
# CATEGORIES
# ============================================================

CATEGORIES = [
    "backend",
    "frontend",
    "performance",
    "compatibility",
    "data",
    "authentication",
    "other",
]


random.seed(SEED)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("Loading bug dataset...")
print("=" * 60)

with open(
    DATA_PATH,
    "r",
    encoding="utf-8"
) as f:

    original_data = json.load(f)


print(
    f"\nOriginal examples: {len(original_data)}"
)


# ============================================================
# CLEAN DATA
# ============================================================

clean_data = []

for example in original_data:

    if not isinstance(example, dict):
        continue

    title = str(
        example.get("title", "")
    ).strip()

    body = str(
        example.get("body", "")
    ).strip()

    category = str(
        example.get("category", "")
    ).strip().lower()

    if category not in CATEGORIES:
        continue

    if not title and not body:
        continue

    clean_data.append(
        {
            "title": title,
            "body": body,
            "category": category,
            "source": example.get(
                "source",
                "unknown"
            ),
        }
    )


print(
    f"Valid examples: {len(clean_data)}"
)


# ============================================================
# CATEGORY COUNTS
# ============================================================

counts = Counter(
    x["category"]
    for x in clean_data
)

print("\nCategory distribution:")

for category in CATEGORIES:

    print(
        f"{category:20s}: "
        f"{counts.get(category, 0)}"
    )


# ============================================================
# GROUP BY CATEGORY
# ============================================================

by_category = {
    category: []
    for category in CATEGORIES
}

for example in clean_data:

    by_category[
        example["category"]
    ].append(example)


# ============================================================
# STRATIFIED TRAIN / TEST SPLIT
# ============================================================

train_examples = []

test_examples = []

print("\nCreating stratified split...")


for category in CATEGORIES:

    examples = list(
        by_category[category]
    )

    random.shuffle(examples)

    total = len(examples)

    test_count = max(
        5,
        int(total * TEST_RATIO)
    )

    # Never remove all training examples
    if test_count >= total:
        test_count = total - 1

    category_test = examples[
        :test_count
    ]

    category_train = examples[
        test_count:
    ]

    train_examples.extend(
        category_train
    )

    test_examples.extend(
        category_test
    )

    print(
        f"{category:20s} "
        f"train={len(category_train):2d} "
        f"test={len(category_test):2d}"
    )


# ============================================================
# SHUFFLE
# ============================================================

random.shuffle(
    train_examples
)

random.shuffle(
    test_examples
)


print(
    f"\nTraining examples: {len(train_examples)}"
)

print(
    f"Test examples:     {len(test_examples)}"
)


# ============================================================
# IMPORTANT:
# NO OVERSAMPLING
#
# Your prepare_data.py already creates a balanced
# dataset with 40 examples per category.
#
# We do NOT duplicate examples here.
# ============================================================


# ============================================================
# FORMAT FOR QWEN INSTRUCT
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


if tokenizer.pad_token is None:

    tokenizer.pad_token = (
        tokenizer.eos_token
    )


def make_prompt(example):

    bug_text = (
        f"Bug Title:\n"
        f"{example['title']}\n\n"
        f"Bug Description:\n"
        f"{example['body']}"
    )

    messages = [

        {
            "role": "system",
            "content": (
                "You are a software bug "
                "root-cause classifier. "
                "Classify each bug into "
                "exactly one category."
            ),
        },

        {
            "role": "user",
            "content": (
                "Choose exactly ONE category "
                "from this list:\n\n"
                "backend\n"
                "frontend\n"
                "performance\n"
                "compatibility\n"
                "data\n"
                "authentication\n"
                "other\n\n"

                "Category definitions:\n\n"

                "backend = server-side logic, "
                "API, database, HTTP server, "
                "or backend processing.\n\n"

                "frontend = browser, UI, "
                "buttons, forms, pages, "
                "rendering, JavaScript, "
                "or user interaction.\n\n"

                "performance = slow execution, "
                "latency, timeout caused by "
                "slowness, high CPU, memory "
                "usage, or resource problems.\n\n"

                "compatibility = version conflicts, "
                "dependency incompatibility, "
                "OS compatibility, upgrade/"
                "downgrade problems, or "
                "backward compatibility.\n\n"

                "data = datasets, CSV, JSON, "
                "Parquet, schema, columns, "
                "dataframes, data types, "
                "missing records, or incorrect data.\n\n"

                "authentication = login, logout, "
                "passwords, credentials, tokens, "
                "JWT, OAuth, sessions, "
                "authorization, or access control.\n\n"

                "other = documentation, README, "
                "typos, usage instructions, "
                "or issues that do not fit "
                "the categories above.\n\n"

                "IMPORTANT:\n"
                "Return ONLY the category name. "
                "Do not explain your answer.\n\n"

                f"{bug_text[:4000]}"
            ),
        },

        {
            "role": "assistant",
            "content": example["category"],
        },
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


# ============================================================
# CREATE DATASETS
# ============================================================

train_texts = [
    make_prompt(x)
    for x in train_examples
]

test_texts = [
    make_prompt(x)
    for x in test_examples
]


train_dataset = Dataset.from_dict(
    {
        "text": train_texts
    }
)


test_dataset = Dataset.from_dict(
    {
        "text": test_texts
    }
)


# ============================================================
# SHOW ONE TRAINING EXAMPLE
# ============================================================

print("\n")
print("=" * 60)
print("SAMPLE TRAINING EXAMPLE")
print("=" * 60)

print(
    train_dataset[0]["text"]
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\n")
print("=" * 60)
print("Loading model...")
print("=" * 60)


dtype = (
    torch.float16
    if torch.cuda.is_available()
    else torch.float32
)


model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=dtype,
)


# ============================================================
# LORA
# ============================================================

lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ],
    bias="none",
    task_type="CAUSAL_LM"
)


# ============================================================
# TRAINING ARGUMENTS
# ============================================================

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    num_train_epochs=5,

    per_device_train_batch_size=2,

    gradient_accumulation_steps=4,

    learning_rate=2e-5,

    weight_decay=0.01,

    logging_steps=10,

    save_strategy="epoch",

    save_total_limit=2,

    report_to="none",

    fp16=torch.cuda.is_available(),

    seed=SEED,

    dataloader_pin_memory=False,

    warmup_steps=20,
)


# ============================================================
# TRAINER
# ============================================================

trainer = SFTTrainer(

    model=model,

    train_dataset=train_dataset,

    peft_config=lora_config,

    processing_class=tokenizer,

    args=training_args,

)


# ============================================================
# TRAIN
# ============================================================

print("\n")
print("=" * 60)
print("STARTING FINE-TUNING")
print("=" * 60)
print("\n")


trainer.train()


# ============================================================
# SAVE
# ============================================================

print("\n")
print("=" * 60)
print("Saving model...")
print("=" * 60)


trainer.save_model(
    OUTPUT_DIR
)


tokenizer.save_pretrained(
    OUTPUT_DIR
)


# ============================================================
# FINISHED
# ============================================================

print("\n")
print("=" * 60)
print("TRAINING FINISHED")
print("=" * 60)

print(
    f"Model saved to: {OUTPUT_DIR}"
)

print(
    f"Training examples: {len(train_examples)}"
)

print(
    f"Test examples: {len(test_examples)}"
)

print("=" * 60)