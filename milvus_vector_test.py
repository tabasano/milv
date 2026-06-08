"""
Milvus Vector Search テスト
- Milvus Lite（ローカル、サーバー不要）を使用
- 日本語テキストのダミーベクトルで動作確認
- コレクション作成 → データ挿入 → 類似検索 まで一通り実行
"""

import random
import time
from pymilvus import MilvusClient

# ── 設定 ─────────────────────────────────────────
DB_PATH   = "/tmp/milvus_test.db"   # Milvus Lite はファイル1つ
COL_NAME  = "article_vectors"
DIM       = 128                     # ベクトル次元数

# ── サンプルデータ（テキスト + ダミー埋め込みベクトル） ─────
DOCS = [
    "東京の桜は春に美しく咲き誇る",
    "機械学習はデータからパターンを学習する技術です",
    "ラーメンは日本で最も人気のある料理の一つ",
    "自然言語処理はテキストを理解するAI技術",
    "富士山は日本で最も高い山で標高3776メートル",
    "深層学習はニューラルネットワークを多層化した手法",
    "京都には多くの歴史的な神社仏閣がある",
    "ベクトル検索は意味的な類似性を捉える検索手法",
    "日本の四季はそれぞれ異なる美しさがある",
    "Transformerモデルは自然言語処理に革命をもたらした",
]

def make_vector(seed: int) -> list[float]:
    """再現性のあるダミーベクトルを生成（L2正規化済み）"""
    random.seed(seed)
    v = [random.gauss(0, 1) for _ in range(DIM)]
    norm = sum(x**2 for x in v) ** 0.5
    return [x / norm for x in v]

def main():
    print("=" * 55)
    print("  Milvus Lite  ベクトル検索テスト")
    print("=" * 55)

    # 1. 接続（Milvus Lite: ファイルDB）
    print("\n[1] Milvus Lite に接続中...")
    client = MilvusClient(DB_PATH)
    print(f"    DB: {DB_PATH}")

    # 2. コレクション作成（既存は削除して再作成）
    print(f"\n[2] コレクション '{COL_NAME}' を作成...")
    if client.has_collection(COL_NAME):
        client.drop_collection(COL_NAME)
        print("    既存コレクションを削除しました")

    client.create_collection(
        collection_name=COL_NAME,
        dimension=DIM,
        metric_type="COSINE",   # コサイン類似度
        id_field_name="id",
        vector_field_name="embedding",
    )
    print(f"    次元数: {DIM},  メトリクス: COSINE")

    # 3. データ挿入
    print(f"\n[3] {len(DOCS)} 件のドキュメントを挿入...")
    rows = [
        {"id": i, "embedding": make_vector(i), "text": text}
        for i, text in enumerate(DOCS)
    ]
    res = client.insert(collection_name=COL_NAME, data=rows)
    print(f"    挿入数: {res['insert_count']} 件")

    # 4. ベクトル検索
    print("\n[4] 類似ベクトル検索")
    queries = [
        ("AIと機械学習の技術", 2),   # seed=1 (機械学習) に近いはず
        ("日本の観光地と自然",   3),  # 東京/富士山/京都 に近いはず
    ]

    for query_text, seed in queries:
        query_vec = make_vector(seed)   # クエリもダミーベクトル
        t0 = time.perf_counter()
        results = client.search(
            collection_name=COL_NAME,
            data=[query_vec],
            limit=3,
            output_fields=["text"],
        )
        elapsed = (time.perf_counter() - t0) * 1000

        print(f"\n  クエリ : 「{query_text}」  ({elapsed:.1f} ms)")
        print("  ─" * 27)
        for rank, hit in enumerate(results[0], 1):
            score = hit["distance"]
            text  = hit["entity"]["text"]
            print(f"  {rank}位  score={score:.4f}  {text}")

    # 5. フィルタ付き検索（id が奇数のもののみ）
    print("\n[5] フィルタ付き検索（id が奇数のドキュメントのみ）")
    results_f = client.search(
        collection_name=COL_NAME,
        data=[make_vector(0)],
        limit=3,
        filter="id in [1, 3, 5, 7, 9]",
        output_fields=["id", "text"],
    )
    print(f"  クエリ: seed=0  →  id が奇数の上位3件")
    print("  ─" * 27)
    for rank, hit in enumerate(results_f[0], 1):
        print(f"  {rank}位  id={hit['entity']['id']}  score={hit['distance']:.4f}  {hit['entity']['text']}")

    # 6. 統計
    print("\n[6] コレクション統計")
    stats = client.get_collection_stats(COL_NAME)
    info  = client.describe_collection(COL_NAME)
    print(f"    総ドキュメント数: {stats['row_count']}")
    print(f"    フィールド      : {[f['name'] for f in info['fields']]}")

    client.close()
    print("\n✅  テスト完了!")
    print("=" * 55)

if __name__ == "__main__":
    main()
