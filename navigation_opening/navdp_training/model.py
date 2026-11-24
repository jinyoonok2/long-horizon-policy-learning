"""Pinned NavDP construction and a supervised diffusion objective."""
from pathlib import Path
import sys
import torch

def load(model_root,device='cpu'):
    root=Path(model_root).resolve()
    source=root/'source/bff5eb8857f50e082243fb455d312409daabc3aa/baselines/navdp'
    sys.path.insert(0,str(source))
    from policy_network import NavDP_Policy
    state=torch.load(root/'navdp_pretrain.ckpt',map_location='cpu',weights_only=True,mmap=True)
    depth=max(int(k.split('.')[2]) for k in state if k.startswith('decoder.layers.'))+1
    model=NavDP_Policy(temporal_depth=depth,device=device)
    # The public X-NavDP pretrain file retains two unused goal auxiliary heads.
    # Preserve those tensors explicitly, then require a completely strict load.
    extras=set(state)-set(model.state_dict())
    allowed={name+'.'+part for name in ('pixel_aux_head','image_aux_head') for part in ('weight','bias')}
    if extras!=allowed:raise ValueError('Unrecognized checkpoint/source differences: '+repr(extras))
    for name in ('pixel_aux_head','image_aux_head'):
        weight=state[name+'.weight'];bias=state[name+'.bias']
        if weight.ndim!=2 or bias.shape!=(weight.shape[0],):raise ValueError('Invalid auxiliary head')
        setattr(model,name,torch.nn.Linear(weight.shape[1],weight.shape[0]))
    model.load_state_dict(state,strict=True)
    model.to(device).eval()
    return model,dict(strict_load=True,decoder_layers=depth,preserved_unused_auxiliary_heads=sorted(extras),
        parameters=sum(p.numel() for p in model.parameters()))

def trainable(model):
    prefixes=('point_encoder.','decoder.','input_embed.','cond_pos_embed.','out_pos_embed.','layernorm.','action_head.')
    for name,p in model.named_parameters():p.requires_grad_(name.startswith(prefixes))
    model.rgbd_encoder.eval();model.pixel_encoder.eval();model.image_encoder.eval()
    return [p for p in model.parameters() if p.requires_grad]

def objective(model,memory,goal,actions,*,generator=None):
    if memory.ndim!=3 or goal.shape!=(len(memory),3) or actions.shape!=(len(memory),24,3):
        raise ValueError('Invalid diffusion batch')
    noise=torch.randn(actions.shape,device=actions.device,dtype=actions.dtype,generator=generator)
    timestep=torch.randint(0,model.noise_scheduler.config.num_train_timesteps,(1,),device=actions.device,generator=generator)
    noisy=model.noise_scheduler.add_noise(actions,noise,timestep)
    condition=model.point_encoder(goal).unsqueeze(1)
    predicted=model.predict_noise(noisy,timestep,condition,memory)
    return torch.nn.functional.mse_loss(predicted,noise)
