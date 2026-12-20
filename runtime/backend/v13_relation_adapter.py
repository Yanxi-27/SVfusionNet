"""Minimal V13 classification residual; 24D is provisional for engineering checks.

The backbone, original six-class head and geometry heads are preserved. The
adapter does not decide SV types through rules. It receives candidate-aligned
event relations from a separately versioned sidecar. Input schema is not yet
frozen; this module alone is not a trained V13 caller.
"""
from __future__ import annotations
import torch
from torch import nn

class RelationAdapter(nn.Module):
    def __init__(self, relation_dim:int, out_dim:int, hidden_dim:int=128,
                 layers:int=2, heads:int=4, ff_dim:int=256, dropout:float=.1):
        super().__init__()
        self.input_projection=nn.Linear(relation_dim,hidden_dim)
        self.cls=nn.Parameter(torch.zeros(1,1,hidden_dim))
        nn.init.normal_(self.cls,std=.02)
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,ff_dim,dropout,
            batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(hidden_dim)
        # Keep this projection nonzero at initialization so alpha receives gradient.
        self.output_projection=nn.Linear(hidden_dim,out_dim)

    def forward(self, relations:torch.Tensor, padding_mask:torch.Tensor|None=None)->torch.Tensor:
        if relations.ndim!=3:raise ValueError('relations must have shape [B,E,D]')
        if padding_mask is None:
            padding_mask=torch.zeros(relations.shape[:2],dtype=torch.bool,device=relations.device)
        if padding_mask.shape!=relations.shape[:2]:raise ValueError('relation mask shape mismatch')
        if padding_mask.dtype!=torch.bool:raise ValueError('relation mask must be bool (True=padding)')
        x=self.input_projection(relations)
        cls=self.cls.expand(x.shape[0],-1,-1)
        x=torch.cat((cls,x),dim=1)
        # CLS is always valid; empty evidence never creates all-masked attention.
        mask=torch.cat((torch.zeros(x.shape[0],1,dtype=torch.bool,device=x.device),padding_mask),dim=1)
        x=self.encoder(x,src_key_padding_mask=mask)
        return self.output_projection(self.norm(x[:,0]))

class V13Core(nn.Module):
    """One residual into the existing classifier, preserving original geometry.

    A short-lived pre-hook changes only fine_classifier's input. The original
    encoder and MultiTaskHeads execute once; geometry continues to receive the
    original fused features. Single-process/device forward is the pilot scope.
    """
    def __init__(self, backbone:nn.Module, relation_dim:int, d_model:int=256,
                 freeze_backbone:bool=True):
        super().__init__()
        self.backbone=backbone
        self.relation_adapter=RelationAdapter(relation_dim,d_model)
        self.alpha=nn.Parameter(torch.zeros(()))
        self.backbone_frozen=False
        self.set_backbone_frozen(freeze_backbone)

    def set_backbone_frozen(self,frozen:bool)->None:
        self.backbone_frozen=bool(frozen)
        for p in self.backbone.parameters():p.requires_grad_(not frozen)
        if frozen:self.backbone.eval()
        else:self.backbone.train(self.training)

    def train(self,mode:bool=True):
        super().train(mode)
        if self.backbone_frozen:self.backbone.eval()
        return self

    def forward(self,image:torch.Tensor,tokens:torch.Tensor,
                coverage_features:torch.Tensor|None=None,relations:torch.Tensor|None=None,
                relation_padding_mask:torch.Tensor|None=None,
                relation_available:torch.Tensor|None=None,**kwargs):
        if relations is None:
            return self.backbone(image,tokens,coverage_features=coverage_features,**kwargs)
        if relations.shape[0]!=image.shape[0]:raise ValueError('relation batch mismatch')
        delta=self.relation_adapter(relations,relation_padding_mask)
        if relation_available is not None:
            if relation_available.shape!=(image.shape[0],):raise ValueError('availability mask shape mismatch')
            delta=delta*relation_available.to(delta.dtype).unsqueeze(-1)
        def inject(_module,args):
            z=args[0]
            return (z+self.alpha.to(z.dtype)*delta.to(z.dtype),*args[1:])
        handle=self.backbone.heads.fine_classifier.register_forward_pre_hook(inject)
        try:
            return self.backbone(image,tokens,coverage_features=coverage_features,**kwargs)
        finally:
            handle.remove()
