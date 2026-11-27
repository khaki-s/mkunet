#!/usr/bin/env python3
"""CPU-only model construction and trusted local checkpoint metadata inspection."""
import gc
import json
from pathlib import Path

import torch
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from analyze_four_models import MODELS


def main():
    torch.set_num_threads(2)
    plans = PlansManager('/data02/chujingyi/data/nnUNet_preprocessed/Dataset137_BraTS2021/nnUNetPlans.json')
    config = plans.get_configuration('3d_fullres')
    root = Path(nnunetv2.__path__[0])/'training/nnUNetTrainer'
    base = Path('/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021')
    output = {}
    for name, short in MODELS.items():
        trainer = 'nnUNetTrainer_' + short
        cls = recursive_find_python_class(str(root), trainer, 'nnunetv2.training.nnUNetTrainer')
        assert cls is not None
        torch.manual_seed(0)
        model = cls.build_network_architecture(plans, config, 4, 3)
        output[name] = dict(total_parameters=sum(p.numel() for p in model.parameters()),
                            initial_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                            joint_parameters=sum(p.numel() for n,p in model.named_parameters()
                                                 if n.startswith(('encoder.', 'decoder.'))))
        if hasattr(model, 'semantic') and hasattr(model.semantic, 'experts'):
            output[name]['expert_module_count'] = len(model.semantic.experts)
            output[name]['expert_parameters'] = [sum(p.numel() for p in e.parameters()) for e in model.semantic.experts]
        del model
        gc.collect()
        checkpoint = base/f'{trainer}__nnUNetPlans__3d_fullres'/'fold_0/checkpoint_best.pth'
        data = torch.load(checkpoint, map_location='cpu', weights_only=False)
        output[name].update(checkpoint=str(checkpoint), checkpoint_stored_current_epoch=data['current_epoch'],
                            checkpoint_best_ema=float(data['_best_ema']), checkpoint_trainer=data.get('trainer_name'))
        del data
        gc.collect()
        print(name, output[name], flush=True)
    (Path(__file__).parent/'model_metadata.json').write_text(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
