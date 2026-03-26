import json
from main import build_pipeline, run_query
from sentence_transformers import SentenceTransformer, util
def keyword_match(expected, predicted):
    keywords = expected.lower().split()
    match_count = sum(1 for k in keywords if k in predicted.lower())
    return match_count / len(keywords)
# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load dataset
with open("eval_dataset.json", "r") as f:
    dataset = json.load(f)

retriever, bm25, chunks = build_pipeline()

correct = 0

for item in dataset:
    question = item["question"]
    expected = item["answer"]

    predicted = run_query(question, retriever, bm25, chunks)

    print("\nQ:", question)
    print("Expected:", expected)
    print("Predicted:", predicted)

    # 🔥 SEMANTIC SIMILARITY
    emb1 = model.encode(expected, convert_to_tensor=True)
    emb2 = model.encode(predicted, convert_to_tensor=True)

    score = util.cos_sim(emb1, emb2).item()

    print(f"Similarity Score: {score:.2f}")

    keyword_score = keyword_match(expected, predicted)

    if score > 0.5 or keyword_score > 0.5:
        correct += 1

accuracy = correct / len(dataset)
if accuracy < 0.7:
    raise Exception("❌ Accuracy dropped below threshold")
print(f"\n✅ Accuracy: {accuracy * 100:.2f}%")