import pandas as pd
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

def flan_prompt(prompt_text):
    inputs = tokenizer(prompt_text, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=60,
        temperature=0.4
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

def convert_sent(label, score):
    if score < 0.65:
        return "neutral"
    if label == "POSITIVE":
        return "positive"
    return "negative"


def prompt_v1(email):
    return f"""
Identify the emotion expressed by the customer AND explain the cause in ONE clear sentence.

Email: {email}

Return ONLY the single explanation sentence.
"""

def prompt_v2(email):
    return f"""
Describe the customer's emotional state AND the reason for that emotion in EXACTLY one short sentence.

Focus on:
- the emotion (e.g., frustrated, upset, grateful, confused)
- the cause (e.g., crash, delay, billing mistake)

Email: {email}

Return ONLY one short sentence with no extra text.
"""

emails = [
    "The product crashed twice today. Please fix this asap.",
    "Thank you for the quick help, everything works great now!",
    "I'm not sure what's happening but the dashboard looks different.",
    "This is extremely frustrating. Nothing loads.",
    "Appreciate your team's support as always.",
    "Could you please guide me through the new update?",
    "Our billing seems incorrect again. Very disappointing.",
    "Great improvement in performance after the last release.",
    "Notifications are delayed but it's manageable.",
    "Your system deleted our work. This is unacceptable."
]

rows = []

for i, email in enumerate(emails, 1):

    sst = sentiment_model(email)[0]
    label = sst["label"]
    score = sst["score"]
    final_sentiment = convert_sent(label, score)

    reason1 = flan_prompt(prompt_v1(email))

    reason2 = flan_prompt(prompt_v2(email))

    rows.append({
        "email_id": i,
        "email": email,
        "sentiment": final_sentiment,
        "confidence": round(score * 100, 2),
        "v1_reasoning": reason1,
        "v2_reasoning": reason2
    })

pd.DataFrame(rows).to_csv("part_b_results.csv", index=False)
print("\n✔ Part B Completed → part_b_results.csv generated")
