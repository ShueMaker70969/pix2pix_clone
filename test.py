# inference.py

import os
import torch
from PIL import Image
from torchvision import transforms

from options.test_options import TestOptions
from models import create_model
from util.util import init_ddp, cleanup_ddp


if __name__ == "__main__":
    # 1. オプションを読み込み（isTrain=False）
    opt = TestOptions().parse()
    opt.device = init_ddp()

    # テスト用にいくつか固定
    opt.num_threads = 0      # テスト時はマルチスレッド不要
    opt.batch_size = 1
    opt.serial_batches = True
    opt.no_flip = True

    # 念のため model / dataset_mode を指定（コマンドラインでも指定してOK）
    # ※ コマンドで --model pix2pix --dataset_mode aligned_caption を渡すならここは不要
    # opt.model = 'pix2pix'
    # opt.dataset_mode = 'aligned_caption'

    # 2. モデルを作成 & チェックポイント読み込み
    model = create_model(opt)   # Pix2PixModel が選ばれる
    model.setup(opt)            # 最新 or 指定 epoch の重みをロード
    model.eval()                # eval モードに切り替え

    # 3. 入力画像の読み込み＆前処理
    # 画像は 256x512 で、左半分が条件画像 A、右半分はダミー（使わない）
    transform = transforms.Compose([
        transforms.Resize((256, 512)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    image = Image.open(opt.image_path).convert("RGB")
    img_tensor = transform(image)           # [3, 256, 512]

    # 左半分だけ A として使う
    A = img_tensor[:, :, :256].unsqueeze(0).to(model.device)  # [1, 3, 256, 256]

    # 4. プロンプト（caption）は TestOptions から取得
    prompt = opt.prompt

    # 5. モデルに入力をセット
    # B は loss 用ダミーなのでテストでは A をそのまま入れておく
    input_dict = {
        "A": A,
        "B": A,
        "A_paths": opt.image_path,
        "B_paths": opt.image_path,
        "caption": [prompt],   # バッチサイズ1なので長さ1のリスト
    }
    model.set_input(input_dict)

    # 6. 推論実行
    with torch.no_grad():
        model.test()
    visuals = model.get_current_visuals()
    fake_B = visuals["fake_B"]  # [1, 3, 256, 256] (tensor)

    # 7. 画像として保存
    # [-1,1] → [0,1] に戻してから PIL Image に変換
    fake_B_tensor = fake_B[0].cpu() * 0.5 + 0.5  # clamp はお好みで
    fake_B_np = fake_B_tensor.numpy().transpose(1, 2, 0)  # [H,W,C]
    fake_B_img = (fake_B_np * 255).clip(0, 255).astype("uint8")
    fake_B_img = Image.fromarray(fake_B_img)

    out_dir = os.path.join("outputs", opt.name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "fake_B_from_prompt.png")
    fake_B_img.save(out_path)

    print(f"Saved result to: {out_path}")
    cleanup_ddp()