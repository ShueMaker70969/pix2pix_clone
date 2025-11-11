from PIL import Image
import sys
from pathlib import Path

CROP_W = 512
CROP_H = 256

def center_crop(img, crop_w, crop_h):
    w, h = img.size
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    right = left + crop_w
    bottom = top + crop_h
    return img.crop((left, top, right, bottom))

def main():
    if len(sys.argv) != 2:
        print("使い方: python center_crop_512x256.py path/to/image.png")
        sys.exit(1)

    in_path = Path(sys.argv[1])
    out_path = in_path.with_name(in_path.stem + "_centercrop.png")

    # 画像読み込み
    img = Image.open(in_path).convert("RGB")

    # 小さすぎる場合は拡大（縦も横も必要サイズ以上になるように等倍スケールアップ）
    w, h = img.size
    if w < CROP_W or h < CROP_H:
        scale = max(CROP_W / w, CROP_H / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)

    # 中心クロップ
    cropped = center_crop(img, CROP_W, CROP_H)

    # 保存
    cropped.save(out_path)
    print(f"保存しました: {out_path}")

if __name__ == "__main__":
    main()
