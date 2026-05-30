import torch, glob

for f in sorted(glob.glob('checkpoints/*.pth')):
    ckpt = torch.load(f, map_location='cpu')
    epoch = ckpt.get('epoch', '?')
    ncc   = ckpt.get('best_ncc', 0)
    print(f"{f}: epoch={epoch}, best_NCC={ncc:.4f}")