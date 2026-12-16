import json, math, os, random, time
from pathlib import Path
import numpy as np
import torch
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

ROBOTS = ('robot_1','robot_2','robot_3')
METHODS = ('reactive','dqn_local','ddqn_local','dueling_ddqn_local','ddqn_fedavg','ddqn_median','dueling_ddqn_fedavg','dueling_ddqn_median','ddqn_fedavg_fault','ddqn_median_fault','dueling_ddqn_fedavg_fault','dueling_ddqn_median_fault','ddqn_fedavg_dp','ddqn_median_dp','dueling_ddqn_fedavg_dp','dueling_ddqn_median_dp','dueling_ddqn_fedavg_cdp','dueling_ddqn_fedavg_secagg')
SCENARIOS = ('seen','unseen','dynamic_shift','sensor_noise')
MOTION_STEPS = 5
SECAGG_SCALE = 1_000_000

def privacy_mode(method):
    if method.endswith('_secagg'):
        return 'secure_aggregation'
    if method.endswith('_cdp'):
        return 'central_dp'
    if method.endswith('_dp'):
        return 'local_dp'
    return 'none'

def clip_client_update(weights, reference, clip_norm):
    if not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError('clip_norm must be finite and positive')
    if not weights or set(weights) != set(reference):
        raise ValueError('Incompatible client update')
    deltas={}
    squared_norm=0.0
    for key, weight in weights.items():
        base=reference[key]
        if weight.shape != base.shape or not torch.is_floating_point(weight) or not torch.is_floating_point(base):
            raise ValueError(f'Unsupported client update tensor: {key}')
        delta=weight.detach().cpu()-base.detach().cpu()
        if not torch.isfinite(delta).all():
            raise ValueError(f'Nonfinite client update tensor: {key}')
        deltas[key]=delta
        squared_norm+=float(delta.double().square().sum())
    norm=math.sqrt(squared_norm)
    scale=min(1.0, clip_norm/max(norm, 1e-12))
    return {key:delta*scale for key,delta in deltas.items()}

def gaussian_noise_like(tensor, std, rng):
    values=[rng.gauss(0.0,std) for _ in range(tensor.numel())]
    return torch.tensor(values,dtype=tensor.dtype).reshape(tensor.shape)

def local_dp_update(weights, reference, clip_norm, noise_multiplier, rng=None):
    if not math.isfinite(noise_multiplier) or noise_multiplier <= 0:
        raise ValueError('noise_multiplier must be finite and positive')
    deltas=clip_client_update(weights,reference,clip_norm)
    noise_std=2*clip_norm*noise_multiplier
    if not math.isfinite(noise_std):
        raise ValueError('Gaussian noise standard deviation must be finite')
    rng=rng or random.SystemRandom()
    result={}
    for key,delta in deltas.items():
        noise=gaussian_noise_like(delta,noise_std,rng)
        result[key]=reference[key].detach().cpu()+delta+noise
    return result

def central_dp_aggregate(models, counts, reference, clip_norm, noise_multiplier, rng=None):
    if len(models)!=len(ROBOTS) or len(counts)!=len(ROBOTS) or any(n<=0 for n in counts) or len(set(counts))!=1:
        raise ValueError('Central DP requires equal positive contributions from every robot')
    if not math.isfinite(noise_multiplier) or noise_multiplier <= 0:
        raise ValueError('noise_multiplier must be finite and positive')
    deltas=[clip_client_update(model,reference,clip_norm) for model in models]
    total=sum(counts)
    sensitivity=2*clip_norm*max(counts)/total
    noise_std=sensitivity*noise_multiplier
    if not math.isfinite(noise_std):
        raise ValueError('Gaussian noise standard deviation must be finite')
    rng=rng or random.SystemRandom()
    result={}
    for key in reference:
        mean_delta=sum(delta[key]*(count/total) for delta,count in zip(deltas,counts))
        result[key]=reference[key].detach().cpu()+mean_delta+gaussian_noise_like(mean_delta,noise_std,rng)
    return result

def _pairwise_mask(shared_secret, round_number, left, right, tensor_name, shape):
    context=f'ProjectLab/secagg/v1/{round_number}/{left}/{right}/{tensor_name}'.encode()
    key=HKDF(algorithm=hashes.SHA256(),length=32,salt=None,info=context).derive(shared_secret)
    encryptor=Cipher(algorithms.ChaCha20(key,bytes(16)),mode=None).encryptor()
    stream=encryptor.update(bytes(math.prod(shape)*8))
    return np.frombuffer(stream,dtype='<u8').copy().reshape(shape)

def mask_client_update(weights, reference, count, client_name, round_number, private_key, public_keys):
    if client_name not in ROBOTS or count<=0 or round_number<1 or set(public_keys)!=set(ROBOTS):
        raise ValueError('Invalid secure-aggregation participant configuration')
    masked={}
    for key,weight in weights.items():
        base=reference[key]
        if weight.shape!=base.shape or not torch.is_floating_point(weight) or not torch.is_floating_point(base):
            raise ValueError(f'Unsupported secure-aggregation tensor: {key}')
        delta=weight.detach().cpu()-base.detach().cpu()
        if not torch.isfinite(delta).all():
            raise ValueError(f'Nonfinite secure-aggregation tensor: {key}')
        scaled=np.rint(delta.contiguous().numpy().astype(np.float64)*count*SECAGG_SCALE)
        if not np.isfinite(scaled).all() or np.any(np.abs(scaled)>=2**60):
            raise ValueError(f'Secure-aggregation quantization overflow: {key}')
        encoded=scaled.astype(np.int64).view(np.uint64)
        for peer in ROBOTS:
            if peer==client_name:
                continue
            shared=private_key.exchange(X25519PublicKey.from_public_bytes(public_keys[peer]))
            left,right=sorted((client_name,peer))
            mask=_pairwise_mask(shared,round_number,left,right,key,encoded.shape)
            encoded=encoded+mask if client_name==left else encoded-mask
        masked[key]=torch.from_numpy(encoded.view(np.int64).copy())
    return masked

def secure_aggregate_masked(masked_models, counts, reference):
    if len(masked_models)!=len(ROBOTS) or len(counts)!=len(ROBOTS) or any(n<=0 for n in counts):
        raise ValueError('Secure aggregation requires one positive contribution per robot')
    if any(set(model)!=set(reference) for model in masked_models):
        raise ValueError('Incompatible secure-aggregation payloads')
    result={}
    for key,base in reference.items():
        total=np.zeros(tuple(base.shape),dtype=np.uint64)
        for model in masked_models:
            tensor=model[key]
            if tensor.dtype!=torch.int64 or tensor.shape!=base.shape:
                raise ValueError(f'Invalid secure-aggregation payload tensor: {key}')
            total+=tensor.detach().cpu().contiguous().numpy().view(np.uint64)
        summed=total.view(np.int64).copy()
        mean_delta=torch.from_numpy(summed).to(torch.float64)/(SECAGG_SCALE*sum(counts))
        result[key]=base.detach().cpu()+mean_delta.to(dtype=base.dtype)
        if not torch.isfinite(result[key]).all():
            raise ValueError(f'Nonfinite secure-aggregation result: {key}')
    return result

def local_dp_epsilon(rounds, noise_multiplier, delta):
    if rounds < 1 or not math.isfinite(noise_multiplier) or noise_multiplier <= 0:
        raise ValueError('rounds and noise_multiplier must be positive')
    if not math.isfinite(delta) or not 0 < delta < 1:
        raise ValueError('delta must be between zero and one')
    orders=(1.25,1.5,1.75,2,3,4,8,16,32,64,128,256,512)
    return min(
        rounds*order/(2*noise_multiplier**2)+math.log(1/delta)/(order-1)
        for order in orders
    )

def trainer_options(method):
    return {'double': method != 'dqn_local', 'dueling': method.startswith('dueling_ddqn_')}

def config():
    return json.loads(Path(os.environ['PROJECT_BENCH_CONFIG']).read_text())

def atomic_save(payload, path):
    path = Path(path); tmp = path.with_suffix('.tmp')
    torch.save(payload,tmp); os.replace(tmp,path)

def wait(paths, timeout=180):
    until=time.monotonic()+timeout
    while not all(p.is_file() for p in paths):
        if time.monotonic()>until:
            raise TimeoutError(f'Missing: {[str(p) for p in paths if not p.is_file()]}')
        time.sleep(.02)

def aggregate(models,counts,median=False):
    if len(models)!=3 or len(counts)!=3 or any(n<0 for n in counts) or sum(counts)<=0:
        raise ValueError('Invalid federation contributions')
    if any(set(m)!=set(models[0]) for m in models): raise ValueError('Incompatible weights')
    out={}
    for k in models[0]:
        stack=torch.stack([m[k] for m in models]);
        if not torch.isfinite(stack).all(): raise ValueError('Nonfinite weights')
        out[k]=stack.median(0).values if median else sum(m[k]*(n/sum(counts)) for m,n in zip(models,counts))
    return out

class Federation:
    def __init__(self, cfg, name, trainer):
        self.cfg=cfg; self.name=name; self.root=Path(cfg['phase_dir'])/'federation'
        self.round=0; self.prev={k:v.detach().cpu().clone() for k,v in trainer.online.state_dict().items()}; self.last_updates=0
        self.privacy=cfg.get('privacy',{})
        self.dp_rng=random.SystemRandom() if self.privacy.get('mode') in ('local_dp','central_dp') else None
    def sync(self, trainer):
        self.round+=1; folder=self.root/f'round_{self.round:05d}'; folder.mkdir(parents=True,exist_ok=True)
        weights={k:v.detach().cpu().clone() for k,v in trainer.online.state_dict().items()}
        faulty=self.cfg['method'].endswith('_fault') and self.name=='robot_3' and self.round>=self.cfg['fault_round']
        if faulty:
            # A single fixed, finite, amplified client update; not a general attack guarantee.
            weights={k:self.prev[k]+self.cfg['fault_scale']*(v-self.prev[k]) for k,v in weights.items()}
        count=trainer.training_steps-self.last_updates
        mode=self.privacy.get('mode','none')
        public_path=None
        if mode=='secure_aggregation':
            private_key=X25519PrivateKey.generate()
            public_path=folder/f'{self.name}.pub'
            public_path.write_bytes(private_key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw))
            public_paths=[folder/f'{robot}.pub' for robot in ROBOTS]
            wait(public_paths)
            public_keys={robot:(folder/f'{robot}.pub').read_bytes() for robot in ROBOTS}
            masked=mask_client_update(weights,self.prev,count,self.name,self.round,private_key,public_keys)
            payload={'masked_updates':masked,'count':count}
        else:
            if mode=='local_dp':
                weights=local_dp_update(weights,self.prev,self.privacy['clip_norm'],self.privacy['noise_multiplier'],self.dp_rng)
            payload={'weights':weights,'count':count,'faulty':faulty}
        atomic_save(payload,folder/f'{self.name}.pt')
        paths=[folder/f'{n}.pt' for n in ROBOTS]; glob=folder/'global.pt'
        if self.name==ROBOTS[0]:
            wait(paths); clients=[torch.load(p,map_location='cpu',weights_only=True) for p in paths]
            counts=[c['count'] for c in clients]
            if mode=='secure_aggregation':
                weights=secure_aggregate_masked([c['masked_updates'] for c in clients],counts,self.prev)
            elif mode=='central_dp':
                weights=central_dp_aggregate([c['weights'] for c in clients],counts,self.prev,self.privacy['clip_norm'],self.privacy['noise_multiplier'],self.dp_rng)
            else:
                weights=aggregate([c['weights'] for c in clients],counts,median='median' in self.cfg['method'])
            atomic_save(weights,glob)
        wait([glob]); weights=torch.load(glob,map_location='cpu',weights_only=True)
        trainer.online.load_state_dict(weights); trainer.target.load_state_dict(weights); trainer.optimizer.state.clear()
        self.prev={k:v.clone() for k,v in weights.items()}; self.last_updates=trainer.training_steps
        upload_bytes=(folder/f'{self.name}.pt').stat().st_size+(public_path.stat().st_size if public_path else 0)
        return self.round, upload_bytes, glob.stat().st_size
