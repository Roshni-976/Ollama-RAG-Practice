import requests

response = requests.post(
    "http://localhost:11434/api/embed",
    json={"model": "snowflake-arctic-embed:110m", "input": "hello world"}
)
#print()

data = response.json()
print(len(data["embeddings"][0]))