import pandas as pd
from transformers import pipeline

# -------------------------------
# Load dataset
# -------------------------------
df = pd.read_csv("data/small_dataset.csv")
df["text"] = (df["subject"] + " " + df["body"]).str.lower()

# -------------------------------
# Customer isolation tag list
# -------------------------------
customer_tags = {
    "CUST_A": ["access_issue", "workflow_issue", "status_bug"],
    "CUST_B": ["automation_bug", "tagging_issue", "billing"],
    "CUST_C": ["analytics_issue", "performance", "setup_help"],
    "CUST_D": ["mail_merge_issue", "user_management", "feature_request"]
}

# -------------------------------
# Guardrails (patterns)
# -------------------------------
def guardrail_rules(text):
    if "feature request" in text or "please consider" in text:
        return "feature_request"
    if any(w in text for w in ["billing", "invoice", "charged", "billed"]):
        return "billing"
    if any(w in text for w in ["missing", "not appearing"]):
        return "tagging_issue"
    if "csat" in text and "not" in text:
        return "analytics_issue"
    return None


# -------------------------------
# Manual keyword boosting (fixes errors)
# -------------------------------
def boosted_rules(text, allowed):
    boosts = {}

    # Workflow indicators
    workflow_words = ["rule", "auto-assign", "trigger", "workflow", "auto assignment"]
    if any(w in text for w in workflow_words):
        boosts["workflow_issue"] = boosts.get("workflow_issue", 0) + 3

    # Status bug indicators
    status_words = ["pending", "stuck", "not resolving"]
    if any(w in text for w in status_words):
        boosts["status_bug"] = boosts.get("status_bug", 0) + 3

    # Performance
    if "slow" in text or "seconds" in text:
        boosts["performance"] = boosts.get("performance", 0) + 2

    # Setup help
    if "guide" in text or "setup" in text:
        boosts["setup_help"] = boosts.get("setup_help", 0) + 2

    # Return only allowed boosts
    return {k: v for k, v in boosts.items() if k in allowed}


# -------------------------------
# Zero-shot classifier (LLM)
# -------------------------------
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

def classify_llm(text, allowed_tags):
    result = classifier(text, candidate_labels=allowed_tags, multi_label=False)
    return result["labels"][0], {label: score for label, score in zip(result["labels"], result["scores"])}


# -------------------------------
# Final hybrid scoring
# -------------------------------
def hybrid_classifier(text, allowed):
    scores = {tag: 0 for tag in allowed}

    # 1. Boosted manual rules
    boosts = boosted_rules(text, allowed)
    for tag, val in boosts.items():
        scores[tag] += val

    # 2. LLM score
    llm_tag, llm_scores = classify_llm(text, allowed)
    for tag, val in llm_scores.items():
        scores[tag] += val

    # 3. Final selection
    best = max(scores, key=scores.get)
    return best, scores, boosts, llm_tag


# -------------------------------
# Run classification
# -------------------------------
rows = []

for _, row in df.iterrows():
    text = row["text"]
    cust = row["customer_id"]

    # Guardrail override
    g = guardrail_rules(text)
    if g:
        rows.append({
            "email_id": row["email_id"],
            "truth": row["tag"],
            "predicted": g,
            "source": "guardrail"
        })
        continue

    # Hybrid classifier
    pred, scores, boosts, llm_tag = hybrid_classifier(text, customer_tags[cust])

    rows.append({
        "email_id": row["email_id"],
        "truth": row["tag"],
        "predicted": pred,
        "source": "hybrid_llm"
    })

# Save
pd.DataFrame(rows).to_csv("part_a_results.csv", index=False)
print("\n✔ Improved Part A Completed → Saved part_a_results.csv")
