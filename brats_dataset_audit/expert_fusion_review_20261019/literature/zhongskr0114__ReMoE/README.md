# ReMoE: Region-Mixture Experts for Adversarially-Robust Vision Transformers
## Requirements
Run `pip install -r requirement.txt` to install all requrements!
## CIFAR10/CIFAR100
```python
CUDA_VISIBLE_DEVICES=0 python train.py --model "deit_tiny_patch16_224" --dataset 'cifar' --out-dir "./pgd_vanilla" --seed 6 --warm_up_epochs 2 --patch 4 --test --ema --pre_softmax --insert 6 10  --batch_size 256 --add_rate 1 3 1
```
You can use `--model` to select other ViT variants to train.
You can also use `--dataset` to choose the dataset you want to use.
## Imagenette/ImageNet
```python
CUDA_VISIBLE_DEVICES=0 python train.py --model "deit_tiny_patch16_224" --dataset 'imagenette' --out-dir "./pgd_vanilla" --seed 6 --warm_up_epochs 2 --patch 16 --test --ema --pre_softmax --insert 6 10  --batch_size 256 --add_rate 1 3 1
```
You can use `--model` to select other ViT variants to train.
You can also use `--dataset` to choose the dataset you want to use.


