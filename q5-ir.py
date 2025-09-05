import traceback
import pickle
import numpy as np
import torch
import datasets
assert datasets.__version__ <= "3.6.0", "Please install datasets version <= 3.6.0"
from datasets import Dataset, load_dataset
from elasticsearch import Elasticsearch


# Specify the file path where your embeddings were saved
doc_file = "data/scifact_evidence_embeddings.pkl"
claim_file = "data/scifact_claim_embeddings.pkl"

# Step 1: Load the pickled embeddings from disk
with open(doc_file, "rb") as f:
    docs = pickle.load(f)
with open(claim_file, "rb") as f:
    claims = pickle.load(f)

doc_ids = np.array([d[0] for d in docs.keys()])
# doc_embs = np.array([emb for emb in docs.values()])
doc_dataset = Dataset.from_dict({
    "abs": [d[1] for d in docs.keys()],
    "emb": [np.array(emb) for emb in docs.values()]
})
claim_embs = np.array([emb for emb in claims.values()])

# Load the dataset to get the label
claim_ids, claim_abs = zip(*claims.keys())
claim_dataset = load_dataset("allenai/scifact", "claims")
claim_labels = {}
for item in claim_dataset['train']:
    claim_labels[item['id']] = item['cited_doc_ids']
claim_labels = [claim_labels[cid] for cid in claim_ids] # list of list of int

# ---------------------------
# Step 3: Search engines
# ---------------------------
doc_dataset.add_faiss_index(column="emb", device=-1 if torch.cuda.is_available() else None)
try:
    doc_dataset.add_elasticsearch_index("abs",
        es_client=Elasticsearch("http://localhost:9200", api_key="S056b0Vwa0J4bG43ZEFkYl9NZDY6dnF4RnpoR0lYU2JXRXd5R2t1TXNUUQ==")
    )
except Exception:
    traceback.print_exc()
    print("\nMake sure you have Elasticsearch running locally. You can start it with the following command:")
    print("curl -fsSL https://elastic.co/start-local | sh -s -- --esonly")
    print("Remeber to set the API key in the code above.")
    print("More info: https://github.com/elastic/start-local")
    exit(1)
max_k = 50
es_neighbors = []
for query in claim_abs:
    neighbor = doc_dataset.get_index('abs').search(query, max_k)[1]  # search for top 50 neighbors
    if len(neighbor) < max_k:
        neighbor = neighbor + [0] * (max_k - len(neighbor))
    es_neighbors.append(neighbor)
es_neighbors = np.array(es_neighbors)
es_neighbors = doc_ids[es_neighbors]  # convert to doc ids

oai_neighbors = doc_dataset.get_index('emb').search_batch(claim_embs, max_k)[1]  # search for top 50 neighbors
oai_neighbors = doc_ids[oai_neighbors]  # convert to doc ids


# ---------------------------
# Step 4: Evaluation functions
# ---------------------------
def compute_mrr_at_k(neighbors, labels, k):
    """
    Compute Mean Reciprocal Rank at k
    neighbors: (num_claims, max_k) array of doc indices
    labels: list of list of true doc indices per claim
    k: cutoff
    """
    mrr_total = 0.0
    num_queries = len(labels)
    
    for i in range(num_queries):
        relevant_set = set(labels[i])
        for rank, doc_id in enumerate(neighbors[i, :k], start=1):
            if doc_id in relevant_set:
                mrr_total += 1.0 / rank
                break  # only first relevant counts
    return mrr_total / num_queries

def compute_map_at_k(neighbors, labels, k):
    """
    Compute Mean Average Precision at k
    neighbors: (num_claims, max_k) array of doc indices
    labels: list of list of true doc indices per claim
    k: cutoff
    """
    map_total = 0.0
    num_queries = len(labels)
    
    for i in range(num_queries):
        relevant_set = set(labels[i])
        if not relevant_set:
            continue  # skip if no relevant docs
        
        num_hits = 0
        avg_prec = 0.0
        for rank, doc_id in enumerate(neighbors[i, :k], start=1):
            if doc_id in relevant_set:
                num_hits += 1
                avg_prec += num_hits / rank
        if num_hits > 0:
            avg_prec /= len(relevant_set)
        map_total += avg_prec
    return map_total / num_queries

# ---------------------------
# Step 5: Compute metrics
# ---------------------------
ks = [1, 10, 50]
for neighbors, method in [(es_neighbors, "Elasticsearch"), (oai_neighbors, "OpenAI Embeddings")]:
    print(f"\nResults for {method}:")
    for k in ks:
        mrr = compute_mrr_at_k(neighbors, claim_labels, k)
        map_score = compute_map_at_k(neighbors, claim_labels, k)
        print(f"MRR@{k}: {mrr:.4f}, MAP@{k}: {map_score:.4f}")
