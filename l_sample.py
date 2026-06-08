"""
dump.py - ファイル名ごとに数件ずつダンプ
使い方:
  python3 dump.py          # 各ファイル3件ずつ
  python3 dump.py --n 5    # 各ファイル5件ずつ
"""

import argparse
from pymilvus import MilvusClient

DB_PATH    = "./lines.db"
COLLECTION = "lines"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3, help="ファイルごとの表示件数")
    args = parser.parse_args()

    client = MilvusClient(DB_PATH)
    client.load_collection(COLLECTION)

    # 全件取得（filename, line, text すべて）
    rows = client.query(
        COLLECTION,
        filter="id >= 0",
        output_fields=["filename", "line", "text"],
    )
    filenames = sorted(set(r["filename"] for r in rows))

    print(f"登録ファイル数: {len(filenames)}  総件数: {len(rows)}\n")

    for filename in filenames:
        file_rows = [r for r in rows if r["filename"] == filename]
        file_rows.sort(key=lambda r: r["line"])
        print(f"── {filename} （先頭{args.n}件）")
        for r in file_rows[:args.n]:
            print(f"  L{r['line']:>4}  {r['text']}")
        print()

    client.close()

if __name__ == "__main__":
    main()

