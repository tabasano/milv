from pymilvus import MilvusClient
import random
client = MilvusClient("./milvus_test.db")
client.load_collection("article_vectors") 

results = client.query(
    collection_name="article_vectors",
    filter="id >= 0",
    output_fields=["id", "text", "embedding"],
)

LI=128
for row in results:
    vec_preview = [round(x, 2) for x in row["embedding"][:LI]]  # 先頭8次元だけ表示
    print(f"id={row['id']}  text={row['text']}")
    print(f"  vector(先頭8次元): {vec_preview} ...")
    print()

pairs = [(random.randint(0,9), random.randint(0,9)) for _ in range(10)]
for a, b in pairs:
    res = client.search(
        collection_name="article_vectors",
        data=[results[a]["embedding"]],
        limit=10,
        output_fields=["id"],
    )
    dist = next(h["distance"] for h in res[0] if h["entity"]["id"] == results[b]["id"])
    print(f"id{a} <-> id{b}  distance={dist:.4f}")
