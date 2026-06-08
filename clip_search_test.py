"""
CLIPによる画像検索テスト: テキストで画像を検索（クロスモーダル）
- 適当な画像を数枚用意してimages/フォルダに置いてから実行
- テキストで検索すると意味的に近い画像がヒットする
"""

from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from pymilvus import MilvusClient
import torch, pathlib

IMAGE_DIR = "./images"   # 検索対象の画像フォルダ
DB_PATH   = "./clip_test.db"

def main():
    print("CLIPモデル読み込み中...")
    model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # 画像フォルダを確認
    image_paths = list(pathlib.Path(IMAGE_DIR).glob("*.jpg")) + \
                  list(pathlib.Path(IMAGE_DIR).glob("*.png"))
    if not image_paths:
        print(f"画像が見つかりません: {IMAGE_DIR} に .jpg/.png を置いてください")
        return
    print(f"{len(image_paths)} 枚の画像を検出")

    # 画像をベクトル化
    print("画像をベクトル化中...")
    vectors = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            vec = model.get_image_features(**inputs)
            vec = vec / vec.norm(dim=-1, keepdim=True)  # 正規化
        vectors.append(vec[0].tolist())

    dim = len(vectors[0])  # 512次元

    # Milvusに登録
    client = MilvusClient(DB_PATH)
    if client.has_collection("images"):
        client.drop_collection("images")
    client.create_collection("images", dimension=dim, metric_type="COSINE")

    rows = [{"id": i, "embedding": vectors[i], "filename": image_paths[i].name}
            for i in range(len(image_paths))]
    client.insert("images", rows)
    client.load_collection("images")
    print(f"{len(rows)} 件を登録しました\n")

    # テキストで画像を検索
    queries = ["a dog", "food", "city at night", "nature"]  # 英語で入れる

    for q in queries:
        inputs = processor(text=[q], return_tensors="pt", padding=True)
        with torch.no_grad():
            tvec = model.get_text_features(**inputs)
            tvec = tvec / tvec.norm(dim=-1, keepdim=True)

        results = client.search("images", data=tvec.tolist(), limit=3,
                                output_fields=["filename"])
        print(f"検索: 「{q}」")
        print("─" * 40)
        for rank, hit in enumerate(results[0], 1):
            print(f"  {rank}位 (score={hit['distance']:.3f}) {hit['entity']['filename']}")
        print()

    client.close()

if __name__ == "__main__":
    main()

