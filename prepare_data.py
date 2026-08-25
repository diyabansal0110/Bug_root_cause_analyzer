from datasets import load_dataset
import json
import os
import random
from collections import Counter

TARGET_PER_CATEGORY = 40

CATEGORIES = [
    "backend",
    "frontend",
    "performance",
    "compatibility",
    "data",
    "authentication",
    "other",
]

random.seed(42)


print("=" * 60)
print("LOADING HUGGING FACE DATASET")
print("=" * 60)

ds = load_dataset("lewtun/github-issues")

issues = ds["train"].filter(
    lambda x: (
        not x["is_pull_request"]
        and any(
            label["name"].lower() in ["bug", "dataset bug"]
            for label in x["labels"]
        )
    )
)

print(f"Found {len(issues)} bug reports")


def clean_text(value):
    if value is None:
        return ""
    return str(value).strip()


def get_text(title, body):
    return f"{clean_text(title)} {clean_text(body)}".lower()


def get_category(title, body):

    text = get_text(title, body)

    # ========================================================
    # AUTHENTICATION
    # ========================================================

    authentication = [
        "login failed",
        "login failure",
        "unable to login",
        "cannot login",
        "can't login",
        "log in failed",
        "authentication failed",
        "authentication error",
        "authenticated user",
        "unauthorized",
        "authorization failed",
        "access denied",
        "invalid credentials",
        "wrong password",
        "password reset",
        "jwt",
        "oauth",
        "oauth2",
        "access token",
        "refresh token",
        "bearer token",
        "session expired",
        "session authentication",
    ]

    if any(x in text for x in authentication):
        return "authentication"


    # ========================================================
    # COMPATIBILITY
    # ========================================================

    compatibility = [
        "incompatible",
        "incompatibility",
        "not compatible",
        "compatibility issue",
        "compatibility problem",
        "breaking change",
        "version conflict",
        "version mismatch",
        "dependency conflict",
        "dependency incompatible",
        "package conflict",
        "upgrade failed",
        "after upgrading",
        "after upgrade",
        "after downgrading",
        "after downgrade",
        "downgrade failed",
        "python version",
        "node version",
        "requires python",
        "requires node",
        "requires version",
        "different version",
        "older version",
        "newer version",
        "unsupported version",
    ]

    if any(x in text for x in compatibility):
        return "compatibility"


    # ========================================================
    # PERFORMANCE
    # ========================================================

    performance = [
        "too slow",
        "very slow",
        "extremely slow",
        "slow performance",
        "performance issue",
        "performance problem",
        "performance regression",
        "high latency",
        "latency issue",
        "response time",
        "takes too long",
        "taking too long",
        "slow execution",
        "slow processing",
        "hangs",
        "hang",
        "freezes",
        "freeze",
        "becomes unresponsive",
        "stuck",
        "cpu usage",
        "high cpu",
        "memory usage",
        "high memory",
        "memory leak",
        "out of memory",
        "oom",
        "resource usage",
        "timeout",
        "timed out",
        "execution time",
    ]

    if any(x in text for x in performance):
        return "performance"


    # ========================================================
    # FRONTEND
    # ========================================================

    frontend = [
        "frontend",
        "front-end",
        "user interface",
        "ui issue",
        "ui bug",
        "ui error",
        "browser",
        "web browser",
        "web page",
        "page is blank",
        "blank page",
        "button does not",
        "button is not",
        "button not",
        "dropdown",
        "menu does not",
        "modal",
        "dialog",
        "form submission",
        "form cannot",
        "css",
        "javascript error",
        "client-side",
        "react",
        "vue",
        "html",
        "not rendered",
        "rendering issue",
        "display issue",
        "displayed incorrectly",
        "not displaying",
        "screen",
        "clicking the button",
    ]

    if any(x in text for x in frontend):
        return "frontend"


    # ========================================================
    # DATA
    # ========================================================

    data = [
        "dataset",
        "datasets",
        "load_dataset",
        "load dataset",
        "dataframe",
        "data frame",
        "csv",
        "json",
        "parquet",
        "arrow dataset",
        "arrow datasets",
        "column",
        "columns",
        "schema",
        "data type",
        "datatype",
        "missing data",
        "missing records",
        "incorrect data",
        "wrong data",
        "data loading",
        "load data",
        "data loader",
        "data format",
        "data parsing",
        "parse csv",
        "parse json",
        "dataset loading",
        "dataset column",
        "dataset schema",
    ]

    if any(x in text for x in data):
        return "data"


    # ========================================================
    # BACKEND
    # ========================================================

    backend = [
        "server error",
        "server-side",
        "server side",
        "backend",
        "backend error",
        "backend service",
        "api error",
        "api endpoint",
        "api request",
        "rest api",
        "http 500",
        "http 502",
        "http 503",
        "internal server error",
        "database error",
        "database connection",
        "database query",
        "sql error",
        "connection refused",
        "connection reset",
        "connection error",
        "request failed",
        "request error",
        "endpoint failed",
        "server crashes",
        "server exception",
    ]

    if any(x in text for x in backend):
        return "backend"


    # ========================================================
    # OTHER
    # ========================================================

    return "other"
    

github_bugs = []

for issue in issues:

    title = clean_text(issue["title"])
    body = clean_text(issue["body"])

    if not title and not body:
        continue

    category = get_category(title, body)

    github_bugs.append({
        "id": issue["id"],
        "title": title,
        "body": body,
        "category": category,
        "source": "github",
    })


print("\nGITHUB CATEGORY COUNTS")

github_counts = Counter(
    x["category"] for x in github_bugs
)

for category in CATEGORIES:
    print(
        f"{category:<18}: "
        f"{github_counts.get(category, 0)}"
    )


# ============================================================
# DIVERSE SYNTHETIC DATA
# ============================================================

synthetic_examples = {

"backend": [
("API returns 500", "The server returns HTTP 500 when processing a request."),
("Database connection fails", "The backend cannot connect to the database."),
("Server crashes", "The server crashes while processing a request."),
("API request fails", "A REST API request fails on the server."),
("Backend exception", "An exception occurs in server-side processing."),
("Endpoint unavailable", "The backend endpoint is unavailable."),
("Database query fails", "A SQL query executed by the server fails."),
("Server processing error", "Server-side processing produces an unexpected error."),
("API service failure", "The API service fails to process requests."),
("Backend request error", "The backend reports an error while handling a request."),
],

"frontend": [
("Button does not respond", "Clicking the button in the browser does nothing."),
("Page is blank", "The web page appears completely blank in the browser."),
("UI component not rendered", "A frontend component is not rendered on the page."),
("Dropdown does not open", "The dropdown menu does not open when clicked."),
("Form submission broken", "The browser form cannot be submitted."),
("Modal not displayed", "The modal dialog is not displayed after clicking the button."),
("Browser rendering issue", "The browser renders the interface incorrectly."),
("JavaScript UI error", "A client-side JavaScript error breaks the interface."),
("CSS display problem", "A CSS issue causes the UI element to display incorrectly."),
("Screen shows incorrect content", "The application screen displays the wrong visual component."),
],

"performance": [
("Application is slow", "Normal operations take much longer than expected."),
("High CPU usage", "The application consumes excessive CPU resources."),
("High memory usage", "Memory consumption becomes unusually high."),
("Memory leak", "Memory usage continuously increases during execution."),
("Request timeout", "The request takes too long and eventually times out."),
("Application freezes", "The application becomes unresponsive during processing."),
("Slow processing", "Data processing takes an unusually long time."),
("Performance regression", "A new version makes an existing operation slower."),
("High resource usage", "The application consumes excessive system resources."),
("Execution latency", "The operation has unexpectedly high latency."),
],

"compatibility": [
("Package version conflict", "Two packages require incompatible dependency versions."),
("Python version unsupported", "The application does not support the installed Python version."),
("Node version conflict", "The application fails with the installed Node version."),
("Dependency incompatibility", "A dependency is incompatible with another package."),
("Upgrade breaks application", "The application stops working after a package upgrade."),
("Downgrade failure", "The application fails after downgrading a dependency."),
("Version mismatch", "The installed library version does not match the required version."),
("Breaking change", "A breaking change causes the existing application to fail."),
("Unsupported dependency", "The required dependency version is not supported."),
("Backward compatibility issue", "Previously working functionality breaks after an upgrade."),
],

"data": [
("CSV cannot be loaded", "The application cannot load a CSV file."),
("Dataset loading fails", "Loading the dataset produces an error."),
("Missing dataset column", "An expected column is missing from the dataset."),
("Parquet schema error", "The Parquet dataset has an incorrect schema."),
("Malformed JSON", "The application cannot parse the JSON data."),
("Wrong dataframe type", "A dataframe column has the wrong data type."),
("Missing records", "Expected records are missing from the dataset."),
("Incorrect dataset values", "Loaded dataset values do not match the source."),
("Dataset schema mismatch", "The dataset schema does not match the expected schema."),
("CSV parsing error", "Parsing the CSV data fails."),
],

"authentication": [
("Login fails", "The user cannot log in with valid credentials."),
("Invalid password", "The application rejects the correct password."),
("JWT rejected", "The server rejects a valid JWT token."),
("OAuth login failure", "Authentication through OAuth fails."),
("Session expires", "The authenticated session expires unexpectedly."),
("Access token invalid", "The application reports an invalid access token."),
("Unauthorized request", "A protected request is rejected as unauthorized."),
("Authentication error", "The user cannot authenticate successfully."),
("Credential failure", "Valid credentials are rejected during login."),
("Token authentication fails", "Token-based authentication does not work."),
],

"other": [
("Documentation typo", "The README contains a spelling mistake."),
("README is outdated", "The documentation does not describe the current behavior."),
("Incorrect documentation", "The usage instructions contain an incorrect command."),
("Missing documentation", "A feature does not have documentation."),
("Configuration example wrong", "The example configuration contains an incorrect value."),
("Unclear instructions", "The documentation does not clearly explain usage."),
("README example incorrect", "A code example in the README is incorrect."),
("Documentation formatting issue", "The documentation formatting is incorrect."),
("Typo in README", "The project README contains a typo."),
("Usage guide issue", "The usage guide contains incorrect instructions."),
],
}


# ============================================================
# BUILD DATASET
# ============================================================

# ============================================================
# BUILD DATASET
# ============================================================

final_bugs = []

for category in CATEGORIES:

    # --------------------------------------------------------
    # Get real GitHub examples for this category
    # --------------------------------------------------------

    real = [
        x for x in github_bugs
        if x["category"] == category
    ]

    random.shuffle(real)

    # Keep at most TARGET_PER_CATEGORY real examples
    selected = real[:TARGET_PER_CATEGORY]

    final_bugs.extend(selected)

    # --------------------------------------------------------
    # Fill remaining examples with synthetic data
    # --------------------------------------------------------

    needed = TARGET_PER_CATEGORY - len(selected)

    templates = synthetic_examples[category]

    for i in range(needed):

        title, body = templates[i % len(templates)]

        final_bugs.append({
            "id": f"synthetic-{category}-{i}",
            "title": title,
            "body": body,
            "category": category,
            "source": "synthetic",
        })


# ============================================================
# SHUFFLE FINAL DATASET
# ============================================================

random.shuffle(final_bugs)


# ============================================================
# FINAL COUNTS
# ============================================================

final_counts = Counter(
    x["category"]
    for x in final_bugs
)

source_counts = Counter(
    x["source"]
    for x in final_bugs
)


print("\n" + "=" * 60)
print("FINAL DATASET")
print("=" * 60)

print(f"\nTotal examples: {len(final_bugs)}")

print("\nCategory counts:")

for category in CATEGORIES:
    print(
        f"{category:<18}: "
        f"{final_counts.get(category, 0):>3}"
    )

print("\nSource counts:")

for source in ["github", "synthetic"]:
    print(
        f"{source:<18}: "
        f"{source_counts.get(source, 0):>3}"
    )


# ============================================================
# VERIFY DATASET
# ============================================================

print("\nVerification:")

dataset_ok = True

if len(final_bugs) != TARGET_PER_CATEGORY * len(CATEGORIES):
    print(
        f"ERROR: Expected "
        f"{TARGET_PER_CATEGORY * len(CATEGORIES)} examples, "
        f"got {len(final_bugs)}"
    )
    dataset_ok = False

for category in CATEGORIES:

    count = final_counts.get(category, 0)

    if count != TARGET_PER_CATEGORY:
        print(
            f"ERROR: {category} has {count} "
            f"instead of {TARGET_PER_CATEGORY}"
        )
        dataset_ok = False

if dataset_ok:
    print("Dataset verification: PASSED")


# ============================================================
# SAVE DATASET
# ============================================================

os.makedirs("data", exist_ok=True)

output_path = "data/bugs.json"

with open(
    output_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        final_bugs,
        f,
        indent=2,
        ensure_ascii=False
    )

print(f"\nDataset saved to: {output_path}")
print("=" * 60)