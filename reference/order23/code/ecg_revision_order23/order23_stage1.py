"""Order 23: read-only canonical D2 audit and isolated five-split run plan.
No training, prediction, checkpoint writing, or waveform repacking is performed.
Use Python import (not %run) to call stage1().
"""
from pathlib import Path
import hashlib
import importlib
import json
import shutil
import sys
import numpy as np
import pandas as pd

BASE = Path('/content/drive/MyDrive/ecg_fl_revision_v3')
SOURCE = Path('/content/ecg_fl_revision_code/ecg_revision')
CANONICAL_ID = '9d68265b9e8940c9c1b1'
CANONICAL_CODE = '0b9f67ac5d30270b791053942be0ec09af31fafe6da585af5b9d4b5620a27cf1'
GROUPS = [[1,2,4,7,24,25,30],[11,12,13,17,23,29],
          [5,10,14,16,19,21,32],[6,8,9,18,27,31],[3,15,20,22,26,28]]
SCOPES = ('train','val','test')
METHODS = ('fedavg','fedavgm','fedprox','fedadam')
PHASE = 'order23_partition_sensitivity'
POLICIES = tuple(f'patient_group5_{i}' for i in range(5))
EXPECTED = {('PTB','train'):(34168,17084,14823),('PTB','val'):(4292,2146,1917),
            ('PTB','test'):(4316,2158,1877),('INCART','train'):(30888,44,19),
            ('INCART','val'):(10523,15,6),('INCART','test'):(11232,16,7)}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024**2), b''): h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def require(condition, message):
    if not condition: raise RuntimeError(message)


def freeze_bytes(path, data):
    path = Path(path)
    if path.exists():
        require(path.read_bytes() == data, f'Frozen artifact differs: {path}; STOP, do not overwrite')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name+'.partial')
        temp.write_bytes(data); temp.replace(path)


def freeze_json(path, obj):
    freeze_bytes(path, (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())


def freeze_csv(path, frame):
    freeze_bytes(path, frame.to_csv(index=False,lineterminator='\n').encode())


def replace_once(s, old, new):
    require(s.count(old)==1, 'Unexpected archived source; refusing patch: '+old)
    return s.replace(old,new,1)


def setup_fork(source, work):
    source, work = Path(source), Path(work)
    files = sorted(source.glob('*.py'))
    require(digest({p.name:sha(p) for p in files}) == CANONICAL_CODE,
            'Canonical source hash mismatch. Restore frozen v1.0.0 source or specify its directory.')
    target = work/'code'/'ecg_revision_order23'
    expected = {p.name:p.read_bytes() for p in files}
    s = expected['common.py'].decode()
    s = replace_once(s, 'assert self.split_policy in ("patient42", "recording42")',
        'assert self.split_policy in ("patient42", "recording42") or (self.phase == "order23_partition_sensitivity" and self.split_policy in tuple(f"patient_group5_{i}" for i in range(5)))')
    s = replace_once(s, 'if self.phase in ("report", "tuning"):',
        'if self.phase == "order23_partition_sensitivity":\n            assert self.split_policy in tuple(f"patient_group5_{i}" for i in range(5))\n        if self.phase in ("report", "tuning"):')
    expected['common.py'] = s.encode()
    s = expected['training.py'].decode()
    s = replace_once(s, 'origin="clean_patient_disjoint" if cfg.split_policy == "patient42" else "legacy_diagnostic"',
        'origin="patient_partition_sensitivity" if cfg.phase == "order23_partition_sensitivity" else ("clean_patient_disjoint" if cfg.split_policy == "patient42" else "legacy_diagnostic")')
    expected['training.py'] = s.encode()
    # Include this adapter and its audit logic in the fork's code fingerprint.
    expected['order23_stage1.py'] = Path(__file__).read_bytes()
    require(not target.exists() or set(p.name for p in target.glob('*.py')).issubset(expected), 'Unexpected fork files')
    for name, data in expected.items(): freeze_bytes(target/name,data)
    sys.path.insert(0,str(target.parent))
    importlib.invalidate_caches()
    common=importlib.import_module('ecg_revision_order23.common')
    training=importlib.import_module('ecg_revision_order23.training')
    require(Path(common.__file__).resolve().parent == target.resolve(), 'Stale fork import: restart runtime')
    require(common.code_hash()==digest({name:hashlib.sha256(data).hexdigest() for name,data in expected.items()}), 'Fork code fingerprint mismatch')
    return common,training


def read_canonical(base, common, verify_arrays=True):
    root=base/'data'; manifest=root/'manifests'/CANONICAL_ID
    records=pd.read_csv(manifest/'records.csv',dtype={'rid':str,'patient':str,'domain':str,'raw_rel':str})
    prov=json.loads((manifest/'provenance.json').read_text())
    require(prov['data_id']==CANONICAL_ID,'Canonical provenance mismatch')
    def data_id(frame):
        return common.fingerprint(dict(version=common.VERSION,records=frame.to_dict('records'),unknown_policy='exclude',preprocessing='native-butter4-pchip-zscore-v1'))[:20]
    require(data_id(records)==CANONICAL_ID,'Canonical records fingerprint mismatch')
    require(records.rid.is_unique,'Duplicate record IDs')
    tables=[]; arrays={}; metadata={}
    for j,scope in enumerate(SCOPES):
        folder=root/'d2'/CANONICAL_ID/scope
        m=json.loads((folder/'complete.json').read_text())
        require(m['data_id']==CANONICAL_ID and m['scope']==scope,'Pack identity mismatch')
        require(sha(folder/'index.csv')==m['index_sha256'],'Index SHA256 mismatch')
        if verify_arrays: require(sha(folder/'X.npy')==m['x_sha256'],'Array SHA256 mismatch')
        X=np.load(folder/'X.npy',mmap_mode='r',allow_pickle=False)
        f=pd.read_csv(folder/'index.csv',dtype={'rid':str,'patient':str,'domain':str})
        require(X.shape==(len(f),12,1024) and X.dtype==np.float32 and len(f)==m['n'],'Array/index size or type mismatch')
        require(set(f.y.unique())=={0,1},'Invalid label support')
        check=f.merge(records[['rid','patient','domain','split','client','label']],on='rid',suffixes=('','_manifest'),validate='many_to_one')
        require(len(check)==len(f) and (check.split==scope).all() and (check.patient==check.patient_manifest).all() and (check.domain==check.domain_manifest).all() and (check.client==check.client_manifest).all(),'Canonical index/manifest mismatch')
        inc=f.domain.eq('INCART'); ptb=~inc
        require(int(f.loc[inc,'y'].sum())=={'train':13214,'val':2846,'test':5339}[scope], 'Canonical INCART positive count mismatch')
        d=importlib.import_module('ecg_revision_order23.data')
        require(np.array_equal(d.labels_from_counts(f.loc[inc,'total'],f.loc[inc,'abnormal'],.05),f.loc[inc,'y']), 'INCART label mismatch')
        require((check.loc[ptb,'label']==f.loc[ptb,'y']).all(),'PTB label mismatch')
        for domain in ('PTB','INCART'):
            g=f[f.domain==domain]; r=records[(records.domain==domain)&(records.split==scope)]
            require((len(g),g.rid.nunique(),g.patient.nunique())==EXPECTED[(domain,scope)],'Unexpected canonical counts')
            require(set(g.rid)==set(r.rid),'Record coverage mismatch')
        f['_source']=j; f['_row']=np.arange(len(f)); tables.append(f); arrays[j]=X
        metadata[scope]=m
    all_index=pd.concat(tables,ignore_index=True)
    require(not all_index.duplicated(['rid','start']).any(),'Duplicate canonical windows')
    require(len(all_index)==95419,'Unexpected total canonical windows')
    # Audit provenance of source packs without modifying them.
    return records,all_index,arrays,metadata,data_id


class RoutedArray:
    """Read-only view over the existing canonical arrays, reindexed by patient split."""
    def __init__(self, arrays, source, rows):
        self.arrays=arrays; self.source=np.asarray(source,dtype=np.int8); self.rows=np.asarray(rows,dtype=np.int64)
        self.shape=(len(self.rows),12,1024); self.dtype=np.dtype('float32')
    def __len__(self): return len(self.rows)
    def __getitem__(self,key):
        ids=np.arange(len(self.rows))[key] if isinstance(key,slice) else np.asarray(key)
        if ids.ndim==0:
            i=int(ids); return self.arrays[int(self.source[i])][int(self.rows[i])]
        require(ids.ndim==1 and np.issubdtype(ids.dtype,np.integer),'Expected 1D integer indices')
        out=np.empty((len(ids),12,1024),dtype=np.float32)
        for src in np.unique(self.source[ids]):
            positions=np.flatnonzero(self.source[ids]==src)
            out[positions]=self.arrays[int(src)][self.rows[ids[positions]]]
        return out


class PartitionPack:
    def __init__(self, frame, arrays, metadata):
        self.X=RoutedArray(arrays,frame['_source'],frame['_row'])
        self.index=frame.drop(columns=['_source','_row']).reset_index(drop=True)
        self.metadata=metadata
    def view(self,mask=None,tau=.05):
        View=importlib.import_module('ecg_revision_order23.data').View
        ids=np.arange(len(self.index)) if mask is None else np.flatnonzero(np.asarray(mask))
        return View(self,ids,tau)


class PartitionStore:
    """Duck-typed Store for frozen D2 only; no download/preprocessing path."""
    def __init__(self, records, frames, arrays, data_id, policy):
        self.records=records; self.frames=frames; self.arrays=arrays; self.data_id=data_id
        self.split_policy=policy; self.unknown_policy='exclude'
    def select_records(self,scope):
        return self.records[self.records.split==scope]
    def pack(self,scope,fast_root=None):
        require(scope in SCOPES,'Only D2 train/val/test supported')
        return PartitionPack(self.frames[scope],self.arrays,dict(data_id=self.data_id,scope=scope,n=len(self.frames[scope])))


def stage1(base=BASE, source=SOURCE, verify_arrays=True):
    base=Path(base).resolve(); source=Path(source).resolve()
    work=base.parent/'ecg_fl_order23_partition_v1'
    require(work.resolve()!=base and base not in work.resolve().parents,'Output root must be isolated')
    common,training=setup_fork(source,work)
    records,index,arrays,source_metadata,data_id=read_canonical(base,common,verify_arrays)
    require(sorted(sum(GROUPS,[]))==list(range(1,33)),'Invalid frozen groups')
    groups=[{f'INC_{p}' for p in group} for group in GROUPS]
    inc=records.domain.eq('INCART'); require(set(records.loc[inc,'patient'])==set.union(*groups),'Patient universe mismatch')
    counts=[]; client_counts=[]; jobs=[]; stores={}; id_list=[]; test_patients=[]
    original_ptb=records.loc[~inc].copy()
    freeze_json(work/'patient_groups.json',{'design':'fixed label-independent shuffle seed 23001; explicit assignments authoritative','groups':GROUPS,'test_group':'i','validation_group':'(i+1)%5','canonical_id':CANONICAL_ID})
    freeze_json(work/'canonical_pack_provenance.json',source_metadata)
    patient_counts=(index[index.domain=='INCART'].groupby('patient',as_index=False).agg(records=('rid','nunique'),windows=('y','size'),positives=('y','sum')))
    patient_counts['negatives']=patient_counts.windows-patient_counts.positives
    require(len(patient_counts)==32,'Missing INCART patient window counts')
    freeze_csv(work/'incart_patient_counts.csv',patient_counts)
    for i,policy in enumerate(POLICIES):
        test=groups[i]; val=groups[(i+1)%5]; train=set.union(*groups)-test-val
        require(not(train&val or train&test or val&test),'Patient overlap')
        test_patients.extend(test)
        roles={p:s for s,g in [('train',train),('val',val),('test',test)] for p in g}
        rec=records.copy(); rec.loc[inc,'split']=rec.loc[inc,'patient'].map(roles)
        rec.loc[inc,'client']=np.where(rec.loc[inc,'split'].eq('train'),3,-1)
        require(rec.loc[~inc].equals(original_ptb),'PTB assignment modified')
        ident=data_id(rec); require(ident!=CANONICAL_ID and ident not in id_list,'Data ID collision'); id_list.append(ident)
        f=index.drop(columns=['client']).merge(rec[['rid','split','client']],on='rid',validate='many_to_one')
        require(len(f)==len(index),'Window loss during remapping')
        frames={}
        for scope in SCOPES:
            z=f[f.split==scope].drop(columns='split').sort_values(['domain','rid','start']).reset_index(drop=True)
            # Preserve the canonical index column layout, with routing columns last.
            z=z[['rid','patient','domain','client','start','total','abnormal','y','_source','_row']]
            frames[scope]=z
            for domain in ('PTB','INCART'):
                g=z[z.domain==domain]; expected=rec[(rec.domain==domain)&(rec.split==scope)]
                require(set(g.rid)==set(expected.rid),'Incomplete split record coverage')
                require(set(g.y)=={0,1},f'{policy}/{scope}/{domain} missing a class; STOP, no automatic resampling')
                counts.append(dict(policy=policy,data_id=ident,domain=domain,scope=scope,patients=int(g.patient.nunique()),records=int(g.rid.nunique()),windows=len(g),positives=int(g.y.sum()),negatives=int(len(g)-g.y.sum()),prevalence=float(g.y.mean())))
            if scope=='train':
                require(set(z.client)=={0,1,2,3},'Missing client')
                for c,g in z.groupby('client'):
                    require(set(g.y)=={0,1},f'Client {c} missing class')
                    client_counts.append(dict(policy=policy,data_id=ident,client=int(c),patients=int(g.patient.nunique()),records=int(g.rid.nunique()),windows=len(g),positives=int(g.y.sum()),negatives=int(len(g)-g.y.sum())))
            else: require((z.client==-1).all(),'Held-out client assignment invalid')
        require(sum(map(len,frames.values()))==len(index),'Window coverage mismatch')
        for domain in ('PTB','INCART'):
            sets=[set(frames[s].loc[frames[s].domain==domain,'patient']) for s in SCOPES]
            require(not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]),'Patient leakage')
        store=PartitionStore(rec,frames,arrays,ident,policy); stores[policy]=store
        folder=work/'manifests'/ident
        freeze_csv(folder/'records.csv',rec)
        freeze_json(folder/'provenance.json',{'data_id':ident,'canonical_data_id':CANONICAL_ID,'split_policy':policy,'code_hash':common.code_hash(),'patients':{s:sorted(g) for s,g in [('train',train),('val',val),('test',test)]},'canonical_source_packs':source_metadata})
        for scope,z in frames.items():
            freeze_csv(folder/f'{scope}_index.csv',z)
            p=store.pack(scope); v=p.view(tau=.05)
            require(np.array_equal(v.y,z.y.to_numpy()),'View label mismatch')
            sample=np.unique(np.linspace(0,len(z)-1,5,dtype=int))
            actual=p.X[sample]
            expected=np.stack([arrays[int(z.iloc[k]._source)][int(z.iloc[k]._row)] for k in sample])
            require(np.array_equal(actual,expected) and np.array_equal(p.X[int(sample[0])],expected[0]),'Routed array mismatch')
        for method in METHODS:
            for seed in (0,1,2):
                cfg=common.Config(method=method,seed=seed,rounds=20,local_epochs=1,batch_size=64,lr=.001,weight_decay=.0001,clip=1.,mu=3. if method=='fedprox' else .001,server_lr=3. if method=='fedavgm' else 1. if method=='fedadam' else .01,beta1=.9,beta2=.999,epsilon=.001 if method=='fedadam' else 1e-8,server_momentum=.9,weighting='equal',architecture='manuscript_bn',schedule='sampled_epoch',steps_per_epoch=50,imbalance='sampler_only',selection='macro_domain_auc',train_tau=.05,unknown_policy='exclude',split_policy=policy,phase=PHASE)
                cfg.validate(); key=training.run_id(cfg,ident)
                path=work/'study'/'runs'/key
                require(not path.exists(),f'Existing run detected: {path}; use a separate resume audit')
                require(not (base/'study'/'runs'/key).exists(),'Collision with original run directory')
                jobs.append(dict(policy=policy,data_id=ident,run_id=key,run_path=str(path),config=cfg.as_dict()))
    require(sorted(test_patients)==sorted(set.union(*groups)),'Test rotation not exactly once')
    require(len(jobs)==60 and len({j['run_id'] for j in jobs})==60,'Run plan collision')
    audit=pd.DataFrame(counts)
    freeze_csv(work/'partition_audit.csv',audit)
    freeze_csv(work/'client_audit.csv',pd.DataFrame(client_counts))
    freeze_json(work/'run_plan.json',jobs)
    freeze_json(work/'stage1_pass.json',{'status':'PASS','training_started':False,'canonical_code_hash':CANONICAL_CODE,'fork_code_hash':common.code_hash(),'canonical_data_id':CANONICAL_ID,'data_ids':id_list,'run_count':60,'full_array_hashes_verified':bool(verify_arrays),'run_plan_sha256':sha(work/'run_plan.json'),'audit_sha256':sha(work/'partition_audit.csv')})
    print(audit[audit.domain=='INCART'].to_string(index=False))
    print('\nSTAGE 1 PASS: 5 unique data IDs, 60 isolated planned runs; no training started.')
    print('Artifacts:',work)
    return audit,jobs,stores
