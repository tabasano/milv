from pymilvus import MilvusClient
client = MilvusClient("./lines.db")
client.load_collection("lines")

# filenameごとの件数を確認
rows = client.query("lines", filter="id >= 0", output_fields=["filename"])
from collections import Counter
for name, count in Counter(r["filename"] for r in rows).items():
    print(f"{count}件  {name}")
client.close()

