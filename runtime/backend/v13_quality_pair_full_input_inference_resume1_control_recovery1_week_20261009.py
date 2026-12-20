"""CPU full-input inference for the audited 192-quality-entry paired experiment.

This module produces six-class probabilities only. Caller geometry MUST come
from the original immutable candidate trace. It never reads truth or trains.
The four-scene worker, typed support and complete benchmark audit still follow.
"""
import hashlib, json
from pathlib import Path
import torch
from torch import nn
from svfusionnet.models import SVFusionNet
from v13_relation_adapter import V13Core

ARMS = ('legacy_quality_control', 'residual_quality_treatment')
QUALITY_KEY = 'backbone.local_branch.stem_1d.0.weight'
ORIGINAL_CP_SHA = 'da12b18a2605fe3f833f8b51633a1ea592ce2ca244dce28473652503624c704a'
ORIGINAL_HEAD_SHA = '39177d512fdd9dd1125b8dcada255437d4563a0ced59a6d8f30e87d381a784f3'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def original_or_192_scope(original_state, state, torch_module=torch):
    """Reject changed native heads, geometry, buffers, or other21 input channels."""
    if set(state) != set(original_state):
        raise RuntimeError('Exact original complete state keys')
    for name, tensor in state.items():
        ref = original_state[name]
        if tensor.shape != ref.shape or tensor.dtype != ref.dtype:
            raise RuntimeError('Original tensor shape/dtype required')
        if name == QUALITY_KEY:
            if tuple(tensor.shape) != (64, 22, 3):
                raise RuntimeError('Exactly192 existing quality-channel entries')
            other = [k for k in range(22) if k != 12]
            if not torch_module.equal(tensor[:, other, :], ref[:, other, :]):
                raise RuntimeError('Every other21 convolution input channel frozen')
        elif not torch_module.equal(tensor, ref):
            raise RuntimeError('Every native/encoder/adapter/geometry/alpha/BN state bitwise frozen')

def cached_local_native(core, image, sequence, global_feature, context_feature, delta, available):
    """Recompute the whole local branch; never reuse an old fused classifier z."""
    b = core.backbone
    local = b.local_branch(image)
    aligned, _ = b.align(local, sequence, token_padding_mask=None)
    evidence = b.evidence_fusion(torch.cat([local, global_feature, aligned], -1))
    gate = torch.softmax(b.channel_gate(torch.cat([evidence, context_feature], -1)), -1)
    z = b.post_fusion(gate[:, 0:1] * evidence + gate[:, 1:2] * context_feature)
    return b.heads.fine_classifier(z + core.alpha * delta * available[:, None])

class FullInputQualityPair:
    def __init__(self, v13_root, training_run):
        self.V = Path(v13_root)
        from v13_quality_scene_stage_contract_resume1_control_recovery1_week_20261009 import formal_ready
        self.formal_lineage = formal_ready()
        if self.V != Path('/home/xlliu/SVFusionNet_work/v13'):
            raise RuntimeError('Explicit own V13 source only')
        if training_run != 'TRAIN_quality_full_paired_training_20261008_recovery1':
            raise RuntimeError('First full audited paired training source only')
        audit_run = 'TRAIN_quality_full_paired_training_integrity_20261008_recovery1'
        audit_guard = 'TRAIN_quality_full_paired_training_integrity_guard_20261008_recovery1'
        for name in [training_run, 'TRAIN_quality_full_paired_training_guard_20261008_recovery1', audit_run, audit_guard]:
            st = json.loads((self.V / 'logs' / name / 'state.json').read_text())
            if st['status'] != 'COMPLETED' or any((Path('/proc') / str(st[k])).exists() for k in ['pid', 'child_pid'] if st.get(k)):
                raise RuntimeError('Formal full train and independent scope audit complete and exited first')
        audit_path = self.V / 'features' / audit_run / 'independent_paired_training_integrity.json'
        audit = json.loads(audit_path.read_text())
        training_path = self.V / 'features' / training_run / 'full_paired_training_result.json'
        training = json.loads(training_path.read_text())
        if (not audit['all_checks_passed'] or audit['row_count'] != 171645 or audit['paired_steps'] != 10436
                or audit['physical_zero_loss_retained'] != 2620 or audit['source_training_result_SHA256'] != sha(training_path)
                or not training['all_checks_passed'] or training['paired_steps'] != 10436
                or training['row_count'] != 171645 or training['physical_zero_loss_retained'] != 2620):
            raise RuntimeError('All-source formal training and independent audited checkpoint identity')
        cp = self.V / 'checkpoints/pilot_full_train_20261007_parallel1/v13_epoch_04.pt'
        hp = self.V / 'checkpoints/auxiliary_relation_supervision_20261007_1/relation_direct_epoch_08.pt'
        if sha(cp) != ORIGINAL_CP_SHA or sha(hp) != ORIGINAL_HEAD_SHA:
            raise RuntimeError('Original retained models immutable')
        self.ck = torch.load(cp, map_location='cpu', weights_only=True)
        self.hc = torch.load(hp, map_location='cpu', weights_only=True)
        self.base = V13Core(SVFusionNet(**self.ck['config']['model']), 24, self.ck['config']['model']['d_model'])
        self.base.load_state_dict(self.ck['model_state'], strict=True)
        self.base.eval()
        self.old_head = nn.Linear(257, 6)
        self.old_head.load_state_dict(self.hc['readout_state'], strict=True)
        self.old_head.eval()
        self.models, self.heads, self.checkpoints = {}, {}, {}
        for arm in ARMS:
            info = training['formal_four_epoch_checkpoints'][arm]
            p = Path(info['path'])
            if not p.resolve().is_relative_to(self.V / 'checkpoints' / training_run) or sha(p) != info['SHA256']:
                raise RuntimeError('Exact independently audited final checkpoint only')
            saved = torch.load(p, map_location='cpu', weights_only=True)
            expected_formula = 'legacy_NM_reference_span' if arm == ARMS[0] else 'v13_read_alignment_residual_v1'
            if (saved['arm'] != arm or saved['epochs'] != 4 or saved['equal_updates'] != 10436
                    or saved['quality_scope'] != 'existing22D_column12_only192_weights' or saved['quality_formula'] != expected_formula
                    or saved['read_quality_column'] != 12 or saved['effective_core_trainable_entries'] != 192
                    or saved['native_classifier_updated'] or not saved['fixed_geometry_trace_must_be_original']
                    or not saved['no_new_labels'] or saved['HG002_used'] or saved['validation_used_for_gradient']
                    or saved['original_checkpoint_SHA256'] != ORIGINAL_CP_SHA or saved['original_readout_SHA256'] != ORIGINAL_HEAD_SHA):
                raise RuntimeError('Exact formal paired scientific scope')
            original_or_192_scope(self.ck['model_state'], saved['model_state'])
            if not torch.equal(saved['mu'], self.hc['mu']) or not torch.equal(saved['sd'], self.hc['sd']):
                raise RuntimeError('Original257 normalization unchanged')
            core = V13Core(SVFusionNet(**saved['config']['model']), 24, self.ck['config']['model']['d_model'])
            core.load_state_dict(saved['model_state'], strict=True)
            core.eval()
            head = nn.Linear(257, 6)
            head.load_state_dict(saved['relation_readout_state'], strict=True)
            head.eval()
            self.models[arm], self.heads[arm], self.checkpoints[arm] = core, head, {'path': str(p), 'SHA256': info['SHA256']}
        for module in [self.base, self.old_head, *self.models.values(), *self.heads.values()]:
            for p in module.parameters():
                p.requires_grad_(False)
                if p.device.type != 'cpu':
                    raise RuntimeError('All actual parameters CPU only')
        self.audit_SHA256 = sha(audit_path)
        self.training_SHA256 = sha(training_path)

    @torch.inference_mode()
    def predict_batch(self, original_image, corrected_image, tokens, coverage, relations, padding,
                      available, retained_native, retained_final, raw_relation_quality,
                      independent_full_forward=False):
        n = len(original_image)
        if not 0 < n <= 8:
            raise RuntimeError('Bounded full-input batch only')
        shapes = [(original_image,(n,128,22)),(corrected_image,(n,128,22)),(tokens,(n,1024,18)),
                  (coverage,(n,20)),(relations,(n,64,24)),(padding,(n,64)),(available,(n,)),
                  (retained_native,(n,6)),(retained_final,(n,6)),(raw_relation_quality,(n,257))]
        if any(t.device.type != 'cpu' or tuple(t.shape) != shape for t,shape in shapes):
            raise RuntimeError('Complete original CPU input dimensions')
        if padding.dtype != torch.bool or available.dtype != torch.bool:
            raise RuntimeError('Original boolean masks')
        if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t,shape in shapes if t.dtype != torch.bool):
            raise RuntimeError('All original finite float32 inputs and probabilities')
        other = [k for k in range(22) if k != 12]
        if not torch.equal(original_image[:,:,other],corrected_image[:,:,other]) or not torch.equal(corrected_image[original_image[:,:,21]==0],original_image[original_image[:,:,21]==0]):
            raise RuntimeError('Only quality12 changes; original selection/slot/geometry/padding exact')
        if torch.any(coverage[:,5:8] != 0):
            raise RuntimeError('Original context type echo exclusion')
        for p in [retained_native,retained_final]:
            if torch.any(p < 0) or torch.any(p > 1) or not torch.allclose(p.sum(1),torch.ones(n),atol=2e-5,rtol=0):
                raise RuntimeError('Complete retained normalized six-class probabilities')
        captures, deltas = [], []
        h1 = self.base.backbone.global_branch.register_forward_hook(lambda module,args,out:captures.append(out[0].detach().clone()))
        h2 = self.base.relation_adapter.register_forward_hook(lambda module,args,out:deltas.append(out.detach().clone()))
        try:
            original = self.base(original_image,tokens,coverage_features=coverage,relations=relations,relation_padding_mask=padding,relation_available=available)
        finally:
            h1.remove();h2.remove()
        if len(captures) != 1 or len(deltas) != 1:
            raise RuntimeError('Exactly one original global and relation forward')
        seq,delta = captures.pop(),deltas.pop()
        if seq.shape != (n,128,256) or delta.shape != (n,256) or not torch.isfinite(seq).all() or not torch.isfinite(delta).all():
            raise RuntimeError('Actual original sequence-first tuple and raw adapter dimensions')
        q = (raw_relation_quality - self.hc['mu']) / self.hc['sd']
        computed_raw = torch.cat([delta,(~padding).float().mean(1)[:,None]],1)
        native = torch.softmax(original['logits'],1)
        repro = torch.softmax(torch.log_softmax(original['logits'],1)+self.old_head(q)*available[:,None],1)
        repro = torch.where(available[:,None],repro,retained_final)
        cached = torch.softmax(cached_local_native(self.base,original_image,seq,original['global_feat'],original['context_feat'],delta,available),1)
        errors = {'original_native':float((native-retained_native).abs().max()),
                  'original_final':float((repro-retained_final).abs().max()),
                  'original_cached_component':float((cached-native).abs().max()),
                  'original_raw_quality':float((computed_raw-raw_relation_quality).abs().max()),
                  'original_normalized_quality':float((((computed_raw-self.hc['mu'])/self.hc['sd'])-q).abs().max())}
        if max(errors.values()) > 2e-4:
            raise RuntimeError('Original full input/retained probability/quality must reproduce2e-4')
        probs = {'retained':retained_final.clone()}
        raw_probs = {'retained':retained_final.clone()}
        for arm in ARMS:
            image = original_image if arm == ARMS[0] else corrected_image
            logits = cached_local_native(self.models[arm],image,seq,original['global_feat'],original['context_feat'],delta,available)
            pp = torch.softmax(torch.log_softmax(logits,1)+self.heads[arm](q)*available[:,None],1)
            raw_probs[arm] = pp.clone()
            probs[arm] = torch.where(available[:,None],pp,retained_final)
            if independent_full_forward:
                whole = self.models[arm](image,tokens,coverage_features=coverage,relations=relations,relation_padding_mask=padding,relation_available=available)
                direct = torch.softmax(torch.log_softmax(whole['logits'],1)+self.heads[arm](q)*available[:,None],1)
                errors[arm+'_whole_model'] = float((direct-pp).abs().max())
                if errors[arm+'_whole_model'] > 2e-4:
                    raise RuntimeError('New quality local inference must equal actual complete new-model forward')
            if not torch.equal(probs[arm][~available],retained_final[~available]) or not torch.isfinite(probs[arm]).all() or not torch.allclose(probs[arm].sum(1),torch.ones(n),atol=2e-5,rtol=0):
                raise RuntimeError('All six probabilities finite normalized; gate exterior exactly retained')
        return {'probabilities':probs,'raw_branch_probabilities':raw_probs,'errors':errors,
                'no_new_gradients_or_truth':True,'geometry_must_use_original_candidate_trace':True}
