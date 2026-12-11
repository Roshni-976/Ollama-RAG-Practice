import pdfplumber,re
import requests 
from pathlib import Path

questions = []

if not Path("pdfs").glob("*.pdf"):
    raise FileNotFoundError("No PDF files found in the pdfs directory.")

for path in Path("pdfs").glob("*.pdf"):
    with pdfplumber.open(path) as pdf:
        text = ""
        for page in pdf.pages:
            text += (page.extract_text() or "") + '\n'

   # for words in text:
    lines = re.split(r"^\s*\d+\.\s*",text , flags=re.MULTILINE)
    lines.pop(0)

#append the id,body by making a dictionary
    for body in lines:
        questions.append({
            "id": len(questions) + 1,
            "source": path.name,
            "body": body.strip(),
        })

#source of embeddingss
def get_embeddings(text):
    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model":"snowflake-arctic-embed:110m",
            "input":text
            },
        timeout=120
    )
    data = response.json()
    return data["embeddings"][0]

#putting embeddings part in questions dictionary
for question in questions:
    question["embeddings"]=get_embeddings(question["body"])

query_text = "how do I delete a line from a file?"

query_embedding = get_embeddings(query_text)

import numpy as np

#finding out cosine similarity
cosine_sim = [(e["id"],e["body"],np.dot(query_embedding,e["embeddings"])/(np.linalg.norm(query_embedding)*np.linalg.norm(e["embeddings"]))) for e in questions]

cosine_sim.sort(key=lambda x: x[2], reverse=True)

top_matches = cosine_sim[:3]  # top 3 tuples after sorting
context = "\n\n".join([match[1] for match in top_matches])  # pull out just the body from each tuple

prompt = f"The context contains 3 numbered programming questions. Identify which one is most relevant and answer based on it. If the context does not contain the answer, say so.\n\nContext:\n{context}\n\nQuestion: {query_text}"

def gen_answer(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "gemma3:1b",
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )
    response.raise_for_status()
    data = response.json()
    return data["response"]


result = gen_answer(prompt)
print(result)