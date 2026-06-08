"""
search.py - プロンプトで検索キーを受け付けるループ
使い方:
  python3 search.py
  python3 search.py --limit 5
  python3 search.py --file file1.txt
終了: q または Ctrl+C
"""

import argparse
from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient

DB_PATH    = "./lines.db"
COLLECTION = "lines"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

def search(client, model, query, limit, file_filter):
    qvec        = model.encode([query], normalize_embeddings=True).tolist()
    filter_expr = f'filename == "{file_filter}"' if file_filter else ""
    results     = client.search(
        collection_name=COLLECTION,
        data=qvec,
        limit=limit,
        filter=filter_expr,
        output_fields=["text", "filename", "line"],
    )
    print(f"\n検索: 「{query}」")
    print("─" * 60)
    for rank, hit in enumerate(results[0], 1):
        e = hit["entity"]
        print(f"{rank}位 (score={hit['distance']:.3f}) {e['filename']}:L{e['line']}")
        print(f"     {e['text']}")
    print()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", "-n", type=int, default=5,  help="表示件数 (デフォルト5)")
    parser.add_argument("--file",  "-f", default=None,         help="特定ファイルに絞り込む")
    args = parser.parse_args()

    print(f"モデル読み込み中...")
    model  = SentenceTransformer(MODEL_NAME)
    client = MilvusClient(DB_PATH)
    client.load_collection(COLLECTION)
    print(f"準備完了。終了するには q を入力\n")

    while True:
        try:
            query = input("検索> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not query:
            continue
        if query.lower() == "q":
            break
        search(client, model, query, args.limit, args.file)

    client.close()
    print("終了")

if __name__ == "__main__":
    main()

