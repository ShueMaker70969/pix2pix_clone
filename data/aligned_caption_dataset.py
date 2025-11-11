import os
import json
from PIL import Image

from torchvision import transforms

from .base_dataset import BaseDataset


class AlignedCaptionDataset(BaseDataset):
    """
    Dataset for aligned image pairs with captions.

    - 画像は 256x512（左: A, 右: B）の連結画像
    - opt.dataroot 配下に画像と captions.jsonl があることを想定
    - captions.jsonl は 1 行 1 JSON:
        {"image_path": "0000001.png", "caption": "some text ..."}
    """

    def __init__(self, opt):
        """ pix2pix のフレームワークに合わせて、コンストラクタは (opt) だけ受け取る """
        super().__init__(opt)
        self.opt = opt
        self.root_dir = opt.dataroot

        # captions.jsonl のパス
        captions_path = os.path.join(self.root_dir, "captions.jsonl")

        self.entries = []
        with open(captions_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line.strip())
                # image_path がフルパスでない場合を想定して root_dir と結合
                img_rel_path = data["image_path"]
                img_path = os.path.join(self.root_dir, img_rel_path)
                caption = data["caption"]
                self.entries.append((img_path, caption))

        # 画像変換
        self.transform = transforms.Compose([
            transforms.Resize((256, 512)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        img_path, caption = self.entries[index]

        # 画像読み込み & 変換
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)  # [3, 256, 512]

        # 左右に分割
        A = image[:, :, :256]   # 左半分
        B = image[:, :, 256:]   # 右半分

        # pix2pix の他のコードに合わせたキー名
        sample = {
            "A": A,
            "B": B,
            "A_paths": img_path,
            "B_paths": img_path,
            "caption": caption,
        }
        return sample
