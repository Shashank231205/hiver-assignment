import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def clean(text):
    text = text.lower().strip()
    text = text.replace("\n", " ")
    return " ".join(text.split())


def normalize(v):
    return v / (np.linalg.norm(v) + 1e-9)

embedder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")


tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

def generate_answer(prompt):
    tokens = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **tokens,
        max_new_tokens=180
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


KB_FOLDER = "data/kb_articles"

documents = []
doc_names = []

for file in os.listdir(KB_FOLDER):
    if file.endswith(".txt"):
        path = os.path.join(KB_FOLDER, file)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()

        
        boosted = file.replace(".txt", "").replace("_", " ") + " " + text
        documents.append(clean(boosted))
        doc_names.append(file)


doc_embeddings = embedder.encode(documents, convert_to_numpy=True)
doc_embeddings = np.array([normalize(e) for e in doc_embeddings])


def retrieve(query, k=3):
    q_emb = embedder.encode([clean(query)], convert_to_numpy=True)
    q_emb = normalize(q_emb)

    sims = []
    for i, doc_emb in enumerate(doc_embeddings):
        score = float(np.dot(doc_emb, q_emb.T)) 
        sims.append((i, score))

    
    sims = sorted(sims, key=lambda x: x[1], reverse=True)

    top_candidates = sims[:8]
    top_candidates = sorted(top_candidates, key=lambda x: x[1], reverse=True)

    top_k = top_candidates[:k]

    return [
        (doc_names[i], documents[i], float(score))
        for i, score in top_k
    ]

def answer_query(query):
    retrieved = retrieve(query, k=3)

    context = "\n\n".join(
        [f"{name}:\n{content}" for name, content, _ in retrieved]
    )

    prompt = f"""
You are a support assistant. Use ONLY the context from the following KB articles.

Knowledge Base:
{context}

User Query: {query}

Provide a helpful, concise answer for the customer.
"""

    answer = generate_answer(prompt)

    
    conf = round(sum([s for _, _, s in retrieved]) / len(retrieved), 3)

    return {
        "query": query,
        "retrieved": [
            {"file": name, "similarity": round(score, 3)}
            for name, _, score in retrieved
        ],
        "answer": answer,
        "confidence": conf
    }

q1 = "How do I configure automations in Hiver?"
q2 = "Why is CSAT not appearing?"

result1 = answer_query(q1)
result2 = answer_query(q2)

df = pd.DataFrame([result1, result2])
df.to_json("part_c_results.json", orient="records", indent=2)

print("\n✔ Part C Completed → part_c_results.json generated\n")
print("Query 1 Answer:\n", result1["answer"])
print("\nQuery 2 Answer:\n", result2["answer"])
