"""Export must match the training normalizer, including near-constant channels."""
import importlib.util
from pathlib import Path
import torch
from rsl_rl.modules import EmpiricalNormalization

P=Path(__file__).resolve().parents[1]/'scripts/hw/export_onnx.py'
spec=importlib.util.spec_from_file_location('duck_export',P)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_export_matches_independent_training_normalizer(tmp_path):
    torch.manual_seed(12)
    norm=EmpiricalNormalization(107).eval()
    norm._mean.copy_(torch.randn(1,107))
    norm._std.copy_(torch.linspace(0,1,107).reshape(1,-1))
    norm._var.copy_(norm._std**2)
    linear=torch.nn.Linear(107,14)
    sd={f'obs_normalizer.{k}':v for k,v in norm.state_dict().items()}
    sd.update({'mlp.0.weight':linear.weight.detach(),'mlp.0.bias':linear.bias.detach()})
    ck=tmp_path/'model.pt';torch.save({'actor_state_dict':sd,'iter':5},ck)
    policy,*_=module.build(str(ck),'elu')
    x=norm._mean+torch.randn(32,107)*.01
    torch.testing.assert_close(policy(x),linear(norm(x)),rtol=1e-6,atol=1e-6)
    assert policy.normalization_eps==norm.eps==.01
    # This was the old formula: low-variance observations blow up.
    wrong=linear((x-norm._mean)/norm._std.clamp(min=1e-6))
    assert torch.max(torch.abs(policy(x)-wrong)).item()>1


def test_no_normalization_does_not_add_epsilon(tmp_path):
    linear=torch.nn.Linear(3,2)
    ck=tmp_path/'model.pt';torch.save({'actor_state_dict':{'mlp.0.weight':linear.weight.detach(),'mlp.0.bias':linear.bias.detach()}},ck)
    policy,*_=module.build(str(ck),'elu')
    x=torch.randn(4,3)
    torch.testing.assert_close(policy(x),linear(x))
