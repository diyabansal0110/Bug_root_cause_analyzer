import streamlit as st
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_MODEL = "./bug-model-v4"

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
# PAGE
# ============================================================

st.set_page_config(
    page_title="Bug Root Cause Analyzer",
    page_icon="🐛",
    layout="centered",
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

DTYPE = (
    torch.float16
    if DEVICE == "cuda"
    else torch.float32
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=DTYPE,
    )

    model = PeftModel.from_pretrained(
        model,
        LORA_MODEL,
    )

    model = model.to(DEVICE)

    model.eval()

    return tokenizer, model


# ============================================================
# LOAD
# ============================================================

try:

    tokenizer, model = load_model()

    st.sidebar.success(
        f"Model loaded successfully\n\n"
        f"Device: {DEVICE}"
    )

except Exception as e:

    st.error("Failed to load model.")
    st.exception(e)
    st.stop()


# ============================================================
# TITLE
# ============================================================

st.title("🐛 Bug Root Cause Analyzer")

st.write(
    "Enter a software bug report and the "
    "fine-tuned Qwen + LoRA model will "
    "predict its root-cause category."
)


# ============================================================
# INPUT
# ============================================================

title = st.text_input(
    "Bug Title",
    placeholder="Example: Dataset loading fails after upgrade",
)

body = st.text_area(
    "Bug Description",
    height=300,
    placeholder=(
        "Describe the bug, error message, "
        "steps to reproduce, expected result, "
        "actual result, environment, etc."
    ),
)


# ============================================================
# CATEGORY SCORING FUNCTION
# ============================================================

def get_category_scores(bug_text):

    system_message = (
        "You are a software bug root-cause classifier. "
        "Return exactly one category."
    )

    user_message = f"""
Classify this software bug into exactly ONE category.

Available categories:

backend
frontend
performance
compatibility
data
authentication
other

Definitions:

backend:
Server-side logic, APIs, database operations,
HTTP server errors, backend services,
or server processing.

frontend:
User interface, browser rendering, buttons,
forms, pages, visual components, JavaScript,
or client-side interaction.

performance:
Slow execution, latency, timeouts caused by
slowness, high CPU, high memory usage,
memory leaks, or resource problems.

compatibility:
Version conflicts, dependency incompatibility,
operating-system compatibility, Python/Node
version problems, upgrades, downgrades,
or backward compatibility.

data:
Dataset loading, CSV, JSON, Parquet,
schema, columns, dataframe problems,
data types, missing records,
or incorrect data.

authentication:
Login, logout, passwords, credentials,
tokens, JWT, OAuth, sessions,
authorization, or access control.

other:
Documentation, README, configuration,
typos, usage instructions, or issues
that do not fit the categories above.

Bug report:

{bug_text}

Choose one category.
""".strip()


    messages = [
        {
            "role": "system",
            "content": system_message,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]


    # --------------------------------------------------------
    # Create prompt WITHOUT generating an answer
    # --------------------------------------------------------

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }


    # --------------------------------------------------------
    # Score each category
    # --------------------------------------------------------

    scores = {}

    with torch.no_grad():

        base_outputs = model(
            **inputs
        )

        logits = base_outputs.logits

        # Probability of the NEXT token
        next_token_logits = logits[
            0,
            -1,
            :
        ]

        log_probs = torch.log_softmax(
            next_token_logits,
            dim=-1,
        )


    # --------------------------------------------------------
    # Get probability of each category
    # --------------------------------------------------------

    for category in CATEGORIES:

        token_ids = tokenizer.encode(
            category,
            add_special_tokens=False,
        )

        if len(token_ids) == 0:
            scores[category] = 0.0
            continue

        # ----------------------------------------------------
        # Most categories are one token.
        # For multi-token categories, score the first token.
        # ----------------------------------------------------

        first_token = token_ids[0]

        score = log_probs[first_token].item()

        scores[category] = score


    # --------------------------------------------------------
    # Convert logits to relative probabilities
    # --------------------------------------------------------

    score_tensor = torch.tensor(
        list(scores.values())
    )

    probabilities = torch.softmax(
        score_tensor,
        dim=0,
    )


    probabilities = probabilities.tolist()


    probability_dict = {}

    for category, probability in zip(
        CATEGORIES,
        probabilities,
    ):

        probability_dict[
            category
        ] = probability


    # --------------------------------------------------------
    # Best category
    # --------------------------------------------------------

    predicted_category = max(
        probability_dict,
        key=probability_dict.get,
    )


    return (
        predicted_category,
        probability_dict,
    )


# ============================================================
# ANALYZE BUTTON
# ============================================================

if st.button(
    "🔍 Analyze Bug",
    type="primary",
):

    if not title.strip() and not body.strip():

        st.warning(
            "Please enter a bug title or description."
        )

        st.stop()


    # --------------------------------------------------------
    # Combine input
    # --------------------------------------------------------

    bug_text = (
        f"Bug Title:\n"
        f"{title.strip()}\n\n"
        f"Bug Description:\n"
        f"{body.strip()}"
    )

    bug_text = bug_text[:6000]


    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    with st.spinner(
        "Analyzing bug..."
    ):

        category, probabilities = (
            get_category_scores(
                bug_text
            )
        )


    # ========================================================
    # RESULT
    # ========================================================

    st.divider()

    st.subheader(
        "🎯 Prediction"
    )

    st.success(
        category.upper()
    )


    # ========================================================
    # CATEGORY SCORES
    # ========================================================

    st.subheader(
        "📊 Category Scores"
    )

    sorted_scores = sorted(
        probabilities.items(),
        key=lambda x: x[1],
        reverse=True,
    )


    for name, probability in sorted_scores:

        st.write(
            f"**{name.upper()}** — "
            f"{probability * 100:.2f}%"
        )

        st.progress(
            float(probability)
        )


    # ========================================================
    # DEBUG INFORMATION
    # ========================================================

    with st.expander(
        "Show debugging information"
    ):

        st.write(
            "Model:"
        )

        st.code(
            LORA_MODEL
        )

        st.write(
            "Device:"
        )

        st.code(
            DEVICE
        )

        st.write(
            "Input:"
        )

        st.code(
            bug_text
        )