import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, random, json, time, math
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr

from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / 'data' / 'DIA_trainingset_RDKit_descriptors.csv'  # overridden by drifts/cover_analysis_common.py for the benchmark
OUTPUT_DIR = PROJECT_DIR / 'outputs' / 'drifts9_v2_final'

torch.set_num_threads(2)
FEATURES=['BalabanJ','Chi0','EState_VSA1','EState_VSA10','EState_VSA4','HallKierAlpha','NumAliphaticRings','NumAromaticCarbocycles','NumAromaticRings']
PCC_GUARD_EVENTS = []
PCC_GUARD_CONTEXT = {}

def seed_all(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
def pccvec(a,b):
    a=np.asarray(a); b=np.asarray(b)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise FloatingPointError(
            f'Non-finite PCC distance vectors: '
            f'a_nan={np.isnan(a).sum()} a_posinf={np.isposinf(a).sum()} a_neginf={np.isneginf(a).sum()} '
            f'b_nan={np.isnan(b).sum()} b_posinf={np.isposinf(b).sum()} b_neginf={np.isneginf(b).sum()}'
        )
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return float('nan')
    return float(pearsonr(a,b).statistic)
def pcc(A,B):
    A=np.asarray(A); B=np.asarray(B)
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise FloatingPointError(
            f'Non-finite PCC embeddings: '
            f'A_nan={np.isnan(A).sum()} A_posinf={np.isposinf(A).sum()} A_neginf={np.isneginf(A).sum()} '
            f'B_nan={np.isnan(B).sum()} B_posinf={np.isposinf(B).sum()} B_neginf={np.isneginf(B).sum()}'
        )
    return pccvec(pdist(A),pdist(B))
def upper(D):
    i=torch.triu_indices(D.shape[0],D.shape[0],1,device=D.device); return D[i[0],i[1]]
def corr_t(a,b):
    a=a-a.mean(); b=b-b.mean(); aa=(a*a).sum(); bb=(b*b).sum()
    if a.numel() < 2 or float(aa.detach()) <= 1e-12 or float(bb.detach()) <= 1e-12:
        PCC_GUARD_EVENTS.append({**PCC_GUARD_CONTEXT, 'n_pairwise_distances': int(a.numel()), 'reason': 'undefined_or_constant_centered_PCC_vector'})
        # A single pairwise distance, or a constant distance vector, has no
        # defined PCC gradient. Preserve the loss graph with a zero gradient.
        return a.sum()*0.0 + b.sum()*0.0
    return (a*b).sum()/(torch.sqrt(aa*bb)+1e-8)
# def make_mask(X,seed,rate=.2,ninc=4):
#     rng=np.random.default_rng(seed); n,p=X.shape; inc=np.array([1,3,6,8],dtype=int); M=np.ones_like(X,bool); Xm=X.copy(); nm=round(n*rate)
#     for j in inc:
#         rr=rng.choice(n,nm,False); M[rr,j]=False; Xm[rr,j]=np.nan
#     return Xm,M,inc
def make_mask(
    X,
    seed,
    rate=.2,
    ninc=4,
    inc_indices=None
):
    rng = np.random.default_rng(seed)

    n, p = X.shape

    # --------------------------------------------------------
    # Preserve original experiment as default
    # --------------------------------------------------------
    if inc_indices is None:
        inc = np.array(
            [1, 3, 6, 8],
            dtype=int
        )
    else:
        inc = np.array(
            inc_indices,
            dtype=int
        )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------
    if len(inc) != ninc:
        raise ValueError(
            f"Expected {ninc} incomplete dimensions, "
            f"but received {len(inc)}: {inc.tolist()}"
        )

    if len(np.unique(inc)) != len(inc):
        raise ValueError(
            f"Duplicate incomplete indices: {inc.tolist()}"
        )

    if np.any(inc < 0) or np.any(inc >= p):
        raise ValueError(
            f"Invalid incomplete indices {inc.tolist()} "
            f"for data with {p} dimensions."
        )

    # --------------------------------------------------------
    # EXACT ORIGINAL MASKING LOGIC
    # --------------------------------------------------------
    M = np.ones_like(
        X,
        dtype=bool
    )

    Xm = X.copy()

    nm = round(
        n * rate
    )

    for j in inc:

        rr = rng.choice(
            n,
            nm,
            replace=False
        )

        M[rr, j] = False

        Xm[rr, j] = np.nan

    # --------------------------------------------------------
    # CRITICAL RETURN
    # --------------------------------------------------------
    return Xm, M, inc

    # --------------------------------------------------------
    # KEEP THE REST OF YOUR EXISTING MASKING CODE BELOW THIS
    # POINT UNCHANGED
    # --------------------------------------------------------

def fill_by_median(X,M,med=None):
    X=X.copy();
    if med is None:
        med=np.array([np.median(X[M[:,j],j]) for j in range(X.shape[1])],np.float32)
    for j in range(X.shape[1]): X[~M[:,j],j]=med[j]
    return X.astype(np.float32),med

class V2(nn.Module):
    def __init__(self,m,hidden=(128,128,64),res_scale=.5):
        super().__init__(); d=2*m; L=[]
        for h in hidden:
            L += [nn.Linear(d,h),nn.LayerNorm(h),nn.GELU()]; d=h
        self.enc=nn.Sequential(*L); self.heads=nn.ModuleList([nn.Linear(d,m-1) for _ in range(m)])
        for h in self.heads: nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
        # constrained adaptive weights: stress, pcc, contrast, triplet, coord, anchor
        self.logits=nn.Parameter(torch.tensor([1.5,2.5,0.0,0.0,-0.5,-0.5],dtype=torch.float32))
        self.m=m; self.res_scale=res_scale
    def one(self,xfill,mask,s):
        h=self.enc(torch.cat([xfill,mask.float()],1)); cols=[j for j in range(self.m) if j!=s]
        return xfill[:,cols] + self.res_scale*self.heads[s](h)

def loss_head(model,s,xclean_current,xglobal,eligible,rate,seed,anchors=None):
    # head-specific input: force omitted s missing, plus stochastic masking on other eligible dims
    n,m=xclean_current.shape; device=xclean_current.device
    mask=torch.ones((n,m),dtype=torch.bool,device=device)
    g=torch.Generator(device=device); g.manual_seed(seed)
    for j in eligible:
        if j==s: continue
        miss=torch.rand(n,generator=g,device=device) < rate
        mask[:,j]=~miss
    mask[:,s]=False
    # median fill within clean reference rows
    xfill=xclean_current.clone()
    meds=xclean_current.median(dim=0).values
    for j in range(m): xfill[~mask[:,j],j]=meds[j]
    y=model.one(xfill,mask,s)
    Dg=torch.cdist(xglobal,xglobal); dg=upper(Dg).detach(); Dy=torch.cdist(y,y); dy=upper(Dy)
    scale=dg.mean()+1e-6
    Lstress=F.mse_loss(dy/scale,dg/scale)
    Lpcc=1-corr_t(dg,dy)
    # geometry-informed nearest/farthest
    D=Dg.detach().clone(); D.fill_diagonal_(float('inf')); k=min(5,n-1); nnidx=torch.topk(D,k,largest=False).indices
    Dfar=Dg.detach().clone(); Dfar.fill_diagonal_(-float('inf')); faridx=torch.topk(Dfar,k,largest=True).indices
    ar=torch.arange(n,device=device)[:,None]
    pd=torch.linalg.vector_norm(y[ar]-y[nnidx],dim=2); nd=torch.linalg.vector_norm(y[ar]-y[faridx],dim=2)
    Lcon=F.relu(pd.mean(1)-nd.mean(1)+0.25).mean()
    Ltri=F.relu(pd[:,0]-nd[:,0]+0.30).mean()
    cols=[j for j in range(m) if j!=s]
    Lcoord=F.mse_loss(y,xclean_current[:,cols])
    if anchors is None or anchors.shape[0]<2:
        Lanc=y.new_zeros(())
    else:
        A=anchors
        d=torch.cdist(y,A); kk=min(4,A.shape[0]); vals,idx=torch.topk(d,kk,largest=False)
        sigma=torch.median(vals.detach())+1e-3; w=torch.exp(-(vals**2)/(2*sigma**2)); targ=(w.unsqueeze(-1)*A[idx]).sum(1)/(w.sum(1,keepdim=True)+1e-8)
        Lanc=F.mse_loss(y,targ)
    L=torch.stack([Lstress,Lpcc,Lcon,Ltri,Lcoord,Lanc])
    w=6*torch.softmax(model.logits,0)
    return (w*L).sum(), float((1-Lpcc).detach()), L.detach().cpu().numpy(), w.detach().cpu().numpy()

def train_stage(clean_current_all, masked_current_all, mask_current_all, global9, complete9_rows, eligible, seed, rate=.2, epochs=400,patience=50,lr=2e-3,res_scale=.5,stage=0):
    global PCC_GUARD_CONTEXT
    stage_event_start=len(PCC_GUARD_EVENTS)
    seed_all(seed); device='cpu'; n,m=clean_current_all.shape
    comp=np.where(complete9_rows)[0]; rng=np.random.default_rng(seed); perm=rng.permutation(comp); nv=max(25,round(.2*len(comp))); vi=perm[:nv]; ti=perm[nv:]
    model=V2(m,res_scale=res_scale).to(device); opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=12)
    C=torch.tensor(clean_current_all,dtype=torch.float32); G=torch.tensor(global9,dtype=torch.float32); M=torch.tensor(mask_current_all)
    # anchors use only actually observed retained coordinates, no hidden values
    anchors={}
    for s in eligible:
        cols=[j for j in range(m) if j!=s]; rr=(~mask_current_all[:,s]) & mask_current_all[:,cols].all(1)
        A=masked_current_all[rr][:,cols]; A=A[np.isfinite(A).all(1)]
        anchors[s]=torch.tensor(A,dtype=torch.float32) if len(A) else None
    best=-9; state=None; bep=0; no=0; hist=[]
    for ep in range(1,epochs+1):
        model.train(); opt.zero_grad(); totals=[]; trcorr=[]; last=None
        PCC_GUARD_CONTEXT={'stage': int(stage), 'phase': 'train', 'n_training_rows': int(len(ti)), 'n_validation_rows': int(len(vi))}
        for s in eligible:
            L,c,parts,w=loss_head(model,s,C[ti],G[ti],eligible,rate,seed*100000+ep*100+s,anchors[s]); totals.append(L); trcorr.append(c); last=(parts,w)
        total=torch.stack(totals).mean()
        # explicit smoothness/Jacobian proxy under tiny perturbation
        # one shared encoder perturbation on first eligible head mask pattern
        total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
        # val: force candidate s missing and no random additional masking, score against original9 geometry
        model.eval(); vals=[]
        with torch.no_grad():
            PCC_GUARD_CONTEXT={'stage': int(stage), 'phase': 'validation', 'n_training_rows': int(len(ti)), 'n_validation_rows': int(len(vi))}
            for s in eligible:
                mask=torch.ones((len(vi),m),dtype=torch.bool); mask[:,s]=False
                xf=C[vi].clone(); med=C[ti].median(0).values; xf[:,s]=med[s]
                y=model.one(xf,mask,s); vals.append(float(corr_t(upper(torch.cdist(G[vi],G[vi])), upper(torch.cdist(y,y)))))
        score=max(vals); sched.step(score); hist.append((ep,float(total.detach()),score,*last[0].tolist(),*last[1].tolist()))
        if score>best+1e-4: best=score; bep=ep; state={k:v.detach().clone() for k,v in model.state_dict().items()}; no=0
        else: no+=1
        if no>=patience: break
    if state: model.load_state_dict(state)
    # final val scores and outputs; always force candidate omitted coordinate missing
    model.eval(); scores=[]; masked_outputs=[]; clean_outputs=[]
    with torch.no_grad():
        for s in range(m):
            # validation score
            maskv=torch.ones((len(vi),m),dtype=torch.bool); maskv[:,s]=False; xfv=C[vi].clone(); med=C[ti].median(0).values; xfv[:,s]=med[s]
            yv=model.one(xfv,maskv,s); scores.append(float(corr_t(upper(torch.cdist(G[vi],G[vi])),upper(torch.cdist(yv,yv)))))
            # all actual masked output, force s missing
            ma=M.clone(); ma[:,s]=False
            xma=torch.tensor(masked_current_all,dtype=torch.float32).clone();
            # fill nan/current missing with train complete median
            for j in range(m):
                bad=~torch.isfinite(xma[:,j]); xma[bad,j]=med[j]; xma[~ma[:,j],j]=med[j]
            masked_outputs.append(model.one(xma,ma,s).numpy())
            # clean output but still force s missing (simulates truly unavailable coordinate)
            mc=torch.ones((n,m),dtype=torch.bool); mc[:,s]=False; xfc=C.clone(); xfc[:,s]=med[s]
            clean_outputs.append(model.one(xfc,mc,s).numpy())
    sel=max(eligible,key=lambda s:scores[s])
    return {'sel':sel,'scores':scores,'masked':masked_outputs[sel],'clean':clean_outputs[sel],'best':best,'epoch':bep,'hist':hist,'train_rows':int(len(ti)),'validation_rows':int(len(vi)),'pcc_guard_events':list(PCC_GUARD_EVENTS[stage_event_start:])}

def run(
    seed,
    res_scale=1.0,
    epochs=350,
    lr=2e-3,
    native=True,
    rate=.2,
    inc_indices=None
):
    global PCC_GUARD_EVENTS, PCC_GUARD_CONTEXT
    PCC_GUARD_EVENTS=[]
    PCC_GUARD_CONTEXT={}
    df=pd.read_csv(DATA_FILE); X0=StandardScaler().fit_transform(df[FEATURES].values.astype(np.float32)).astype(np.float32)
    # Xm,M,inc=make_mask(X0,seed,rate); complete9=M.all(1)
    Xm, M, inc = make_mask(
    X0,
    seed,
    rate,
    inc_indices=inc_indices
)
# ------------------------------------------------------------
# Identify completely observed rows
# ------------------------------------------------------------
    complete9 = M.all(axis=1)
    print(
    "Mask sanity:",
    "complete =", int(complete9.sum()),
    "incomplete =", int((~complete9).sum()),
    "inc dims =", inc.tolist()
)
    Xmf,med=fill_by_median(Xm,M)
    curclean=X0.copy(); curmasked=Xmf.copy(); curM=M.copy(); elig=list(map(int,inc)); names=FEATURES.copy(); orig=X0.copy(); stages=[]; histories=[]
    for st in range(1,5):
        # normalize current clean representation; use same transform on masked
        mu=curclean[complete9].mean(0,keepdims=True); sd=curclean[complete9].std(0,keepdims=True); sd=np.where(sd<1e-6,1,sd)
        C=((curclean-mu)/sd).astype(np.float32); Fm=((curmasked-mu)/sd).astype(np.float32)
        res=train_stage(C,Fm,curM,orig,complete9,elig,seed+st-1,rate,epochs,50,lr,res_scale,stage=st)
        s=res['sel']; cols=[j for j in range(C.shape[1]) if j!=s]
        outm=res['masked']; outc=res['clean']
        finalstd=StandardScaler().fit_transform(outm).astype(np.float32)
        eval_rows=~complete9
        guard_events=[event for event in res['pcc_guard_events'] if event.get('phase') == 'train']
        stages.append({'stage':st,'in':C.shape[1],'out':C.shape[1]-1,'sel':s,'feature':names[s],'val_pcc':res['scores'][s], 'all_pcc':pcc(orig,finalstd), 'incomplete_only_pcc':pcc(orig[eval_rows],finalstd[eval_rows]),'epoch':res['epoch'],'n_training_rows':res['train_rows'],'n_validation_rows':res['validation_rows'],'n_pairwise_distances':int(max(0,res['train_rows']*(res['train_rows']-1)//2)),'pcc_guard_triggered':bool(guard_events),'pcc_guard_event_count':len(guard_events),'pcc_guard_reason':guard_events[0]['reason'] if guard_events else ''})
        histories.append(res['hist'])
        if native:
            curclean=C[:,cols]; curmasked=Fm[:,cols]
        else:
            curclean=outc; curmasked=outm
        curM=curM[:,cols]; names=[names[j] for j in cols]; elig=[j if j<s else j-1 for j in elig if j!=s]
    return {'seed':seed,'final':finalstd,'orig':orig,'mask':M,'complete_rows':complete9,'stages':stages,'remaining':names,'hist':histories}

if __name__=='__main__':
 import sys
 seed=int(sys.argv[1]) if len(sys.argv)>1 else 0
 for rs in [.25,.5,.75]:
  for nat in [False,True]:
   t=time.time(); r=run(seed,res_scale=rs,epochs=300,lr=2e-3,native=nat); er=~r['complete_rows']; print('rs',rs,'native',nat,'completeN',r['complete_rows'].sum(),'final all',pcc(r['orig'],r['final']),'eval',pcc(r['orig'][er],r['final'][er]),'stages',r['stages'],'time',time.time()-t,flush=True)
