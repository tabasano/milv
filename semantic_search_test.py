"""
意味検索テスト: sentence-transformers + Milvus Lite
「果物」で検索 → バナナ関連が上位に来ることを確認
"""

from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient

# ── サンプルデータ ────────────────────────────────
DOCS = [
    # バナナ関連
    "バナナは甘くて黄色い果物で、熱帯地方で多く栽培されている",
    "バナナにはカリウムが豊富で、スポーツ後の栄養補給に最適だ",
    "バナナスムージーは牛乳とバナナを混ぜるだけで簡単に作れる",

    # ベンツ関連
    "メルセデス・ベンツはドイツの高級自動車メーカーで世界中で人気がある",
    "ベンツのEクラスは乗り心地がよく、ビジネスマンに人気の高級セダンだ",
    "新型ベンツはEVモデルも充実しており、最新の安全技術を搭載している",

    # 東京関連
    "東京は日本の首都で、世界有数の大都市として知られている",
    "東京の渋谷スクランブル交差点は世界で最も有名な交差点の一つだ",
    "東京ディズニーランドは千葉県にあるが、東京の観光スポットとして人気だ",
]

def main():
    print("モデル読み込み中...")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    # ベクトル生成
    print("ベクトル生成中...")
    vectors = model.encode(DOCS, normalize_embeddings=True).tolist()
    dim = len(vectors[0])
    print(f"次元数: {dim}")

    # Milvus セットアップ
    client = MilvusClient("./semantic_test.db")
    if client.has_collection("docs"):
        client.drop_collection("docs")
    client.create_collection(
        collection_name="docs",
        dimension=dim,
        metric_type="COSINE",
        vector_field_name="embedding",
    )

    # 挿入
    rows = [{"id": i, "embedding": vectors[i], "text": DOCS[i]} for i in range(len(DOCS))]
    client.insert("docs", rows)
    client.load_collection("docs")
    print(f"{len(DOCS)} 件を登録しました\n")

    # 検索テスト
    queries = ["果物", "ドイツ車", "日本の都市"]

    for q in queries:
        qvec = model.encode([q], normalize_embeddings=True).tolist()
        results = client.search("docs", data=qvec, limit=3, output_fields=["text"])
        print(f"検索: 「{q}」")
        print("─" * 50)
        for rank, hit in enumerate(results[0], 1):
            print(f"  {rank}位 (score={hit['distance']:.3f}) {hit['entity']['text']}")
        print()

    client.close()

if __name__ == "__main__":
    main()

