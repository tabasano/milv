"""
register.py - ファイルを行単位でベクトル化してMilvusに登録
使い方:
  python3 register.py file1.txt
  python3 register.py file1.txt file2.txt
"""

import sys
from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient

DB_PATH    = "./lines.db"
COLLECTION = "lines"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
MIN_LENGTH = 5  # これ以下の文字数の行はスキップ

def get_next_id(client):
    if not client.has_collection(COLLECTION):
        return 0
    stats = client.get_collection_stats(COLLECTION)
    return int(stats["row_count"])

def get_existing_texts(client):
    """登録済みのテキストをセットで返す"""
    if not client.has_collection(COLLECTION):
        return set()
    stats = client.get_collection_stats(COLLECTION)
    if int(stats["row_count"]) == 0:
        return set()
    client.load_collection(COLLECTION)
    rows = client.query(COLLECTION, filter="id >= 0", output_fields=["text"])
    return {r["text"] for r in rows}

def main():
    if len(sys.argv) < 2:
        print("使い方: python3 register.py <file1> [file2 ...]")
        sys.exit(1)

    files = sys.argv[1:]

    print(f"モデル読み込み中: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    dim   = model.get_sentence_embedding_dimension()

    client = MilvusClient(DB_PATH)

    # コレクションがなければ作成
    if not client.has_collection(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            dimension=dim,
            metric_type="COSINE",
            vector_field_name="embedding",
        )
        print(f"コレクション作成: dim={dim}")

    # 登録済みテキストを取得
    print("登録済みテキストを確認中...")
    existing = get_existing_texts(client)
    print(f"登録済み: {len(existing)} 件")

    next_id = get_next_id(client)

    for filepath in files:
        print(f"\n登録中: {filepath}")
        try:
            with open(filepath, encoding="utf-8") as f:
                lines = f.readlines()
        except FileNotFoundError:
            print(f"  ファイルが見つかりません: {filepath}")
            continue

        # 空行・短行・重複をスキップ
        targets = []
        skipped = 0
        for lineno, line in enumerate(lines):
            text = line.strip()
            if len(text) < MIN_LENGTH:
                continue
            if text in existing:
                skipped += 1
                continue
            targets.append((lineno + 1, text))
            existing.add(text)  # 同一実行内での重複も防ぐ

        if skipped:
            print(f"  スキップ(重複): {skipped} 行")

        if not targets:
            print(f"  新規登録する行がありません")
            continue

        texts   = [t for _, t in targets]
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True).tolist()

        rows = [
            {
                "id":        next_id + i,
                "embedding": vectors[i],
                "text":      targets[i][1],
                "filename":  filepath,
                "line":      targets[i][0],
            }
            for i in range(len(targets))
        ]

        client.insert(COLLECTION, rows)
        next_id += len(rows)
        print(f"  {len(rows)} 行を登録しました")

    client.close()
    print(f"\n完了。総登録数: {next_id} 件")

if __name__ == "__main__":
    main()

