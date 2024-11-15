from modules import *
import os, sys
import numpy as np
from tqdm import tqdm
import torch
from torch import nn
from config import CFG
import utils
import json
import pandas as pd
import pickle

MolFeatsCached = {}

def calc_mol_embeddings0(model, smis, cfg):
    model.eval()
    
    valid_mol_embeddings = []
    with torch.no_grad():
        for smi in smis:
            try:
                mol_features = utils.mol_fp_encoder(smi, tp=cfg.fptype, nbits=cfg.mol_embedding_dim).to(cfg.device)
                mol_embeddings = model.mol_projection(mol_features.unsqueeze(0))
                valid_mol_embeddings.append(mol_embeddings.squeeze(0))
            except Exception as e:
                print(smi, e)
                continue

    return torch.stack(valid_mol_embeddings)

def calc_mol_embeddings1(model, smis, cfg):
    model.eval()
    mol_embeddings = []

    with torch.no_grad():
        for smi in smis:
            try:
                if cfg.mol_encoder == 'fp':
                    k = hash(smi + f'fp-{cfg.fptype}-{cfg.mol_embedding_dim}')
                    if k in MolFeatsCached:
                        feats = MolFeatsCached[k]
                    else:
                        feats = utils.mol_fp_encoder(smi, tp=cfg.fptype, nbits=cfg.mol_embedding_dim).to(cfg.device)
                        MolFeatsCached[k] = feats
                    me = model.mol_projection(feats.unsqueeze(0))
                    mol_embeddings.append(me.squeeze(0))
                elif cfg.mol_encoder == 'gnn':
                    k = hash(smi + 'gnn')
                    if k in MolFeatsCached:
                        gfeats = MolFeatsCached[k]
                    else:
                        gfeats = utils.mol_graph_featurizer(smi)
                        MolFeatsCached[k] = gfeats
                        
                    bat = {'A': gfeats['A'].unsqueeze(0).to(cfg.device),
                           'V': gfeats['V'].unsqueeze(0).to(cfg.device),
                           'mol_size': gfeats['mol_size'].unsqueeze(0).to(cfg.device)}
                    
                    feats = model.mol_gnn_encoder(bat)
                    me = model.mol_projection(feats)
                    mol_embeddings.append(me.squeeze(0))
            except Exception as e:
                print(smi, e)
                continue

    return torch.stack(mol_embeddings)

def calc_mol_embeddings(model, smis, cfg):
    model.eval()
    fp_featsl = []
    gnn_featsl = []
    fm_featsl = []

    for smi in smis:
        try:
            if 'gnn' in cfg.mol_encoder:
                k = hash(smi + 'gnn')
                if k in MolFeatsCached:
                    gnn_feats = MolFeatsCached[k]
                    if gnn_feats is None:
                        continue
                else:
                    gnn_feats = utils.mol_graph_featurizer(smi)
                    MolFeatsCached[k] = gnn_feats
                    if gnn_feats is None:
                        continue
                gnn_featsl.append(gnn_feats)
            if 'fp' in cfg.mol_encoder:
                k = hash(smi + f'fp-{cfg.fptype}-{cfg.mol_embedding_dim}')
                if k in MolFeatsCached:
                    fp_feats = MolFeatsCached[k]
                    if fp_feats is None:
                        continue
                else:
                    fp_feats = utils.mol_fp_encoder(smi, tp=cfg.fptype, nbits=cfg.mol_embedding_dim).to(cfg.device)
                    MolFeatsCached[k] = fp_feats
                fp_featsl.append(fp_feats)
            if 'fm' in cfg.mol_encoder:
                k = hash(smi + f'fm-{cfg.fptype}-{cfg.mol_embedding_dim}')
                if k in MolFeatsCached:
                    fm_feats = MolFeatsCached[k]
                    if fm_feats is None:
                        continue
                else:
                    fm_feats = utils.smi2fmvec(smi).to(cfg.device)
                    MolFeatsCached[k] = fm_feats
                fm_featsl.append(fm_feats)
        except Exception as e:
            print(smi, e)
            MolFeatsCached[k] = None
            continue
    
    mol_feat_list = []
    if 'gnn' in cfg.mol_encoder:
        vl, al, msl = [], [], []
        bat = {}
        for b in gnn_featsl:
            if 'V' in b:
                vl.append(b['V'])
            if 'A' in b:
                al.append(b['A'])
            if 'mol_size' in b:
                msl.append(b['mol_size'])
        
        vl1, al1 = [], []
        if vl and al and msl:
            max_n = max(map(lambda x:x.shape[0], vl))
            for v in vl:
                vl1.append(utils.pad_V(v, max_n))
            for a in al:
                al1.append(utils.pad_A(a, max_n))

        bat['V'] = torch.stack(vl1).to(cfg.device)
        bat['A'] = torch.stack(al1).to(cfg.device)
        bat['mol_size'] = torch.cat(msl, dim=0).to(cfg.device)

        mol_feat_list.append(model.mol_gnn_encoder(bat))

    if 'fp' in cfg.mol_encoder:
        mol_feat_list.append(torch.stack(fp_featsl).to(cfg.device))

    if 'fm' in cfg.mol_encoder:
        mol_feat_list.append(torch.stack(fm_featsl).to(cfg.device))
        
    if len(mol_feat_list) > 1:
        mol_features = torch.cat(mol_feat_list, dim=1).to(cfg.device)
    else:
        mol_features = mol_feat_list[0].to(cfg.device)

    with torch.no_grad():
        mol_embeddings = model.mol_projection(mol_features)

    return mol_embeddings

def find_matches(model, ms, smis, cfg, n=10):
    model.eval()
    with torch.no_grad():
        ms_features = utils.ms_binner(ms, min_mz=cfg.min_mz, max_mz=cfg.max_mz, bin_size=cfg.bin_size, add_nl=cfg.add_nl, binary_intn=cfg.binary_intn).to(cfg.device)
        ms_features = ms_features.unsqueeze(0)
        ms_embeddings = model.ms_projection(ms_features).squeeze(0)

        #print(43, ms_features.shape, ms_embeddings.shape)
    
    mol_embeddings  = calc_mol_embeddings(model, smis, cfg)

    mol_embeddings_n = F.normalize(mol_embeddings, p=2, dim=-1)
    ms_embeddings_n = F.normalize(ms_embeddings, p=2, dim=-1)
    dot_similarity =  mol_embeddings_n @ ms_embeddings_n.t()
    
    if n == -1 or n > len(mol_embeddings):
        n = len(mol_embeddings)

    values, indices = torch.topk(dot_similarity.squeeze(0), n)

    matchsmis   = [smis[idx] for idx in indices]

    return matchsmis, values.to('cpu').data.numpy()*100, indices.to('cpu').data.numpy()    

def calc(models, datal, cfg, saveout=True):
    dicall = {}
    coridxd = {}

    for idx, model in enumerate(models):
        for nn, data in enumerate(datal):
            print(f'Calculating {nn}-th MS...')
            #smipool = [d[1] for d in data['candidates'][:50]]
            smipool = [d[1] for d in data['candidates']]

            try:
                smis, scores, indices = find_matches(model, data['ms'], smipool, cfg, 50)
            except Exception as e:
                print(131, e)
                continue

            dic = {}
            for n, smi in enumerate(smis):
                if smi in dic:
                    dic[smi]['score'] += scores[n]
                    dic[smi]['iscor'] = data['candidates'][indices[n]][-1]
                    dic[smi]['idx'] = data['candidates'][indices[n]][0]
                else:
                    dic[smi] = {'score': scores[n], 'iscor': data['candidates'][indices[n]][-1], 'idx': data['candidates'][indices[n]][0]}

            ikey = data['ikey']
            if ikey in dicall:
                for k, v in dic.items():
                    if k in dicall[ikey]:
                        dicall[ikey][k]['score'] += v['score']
                    else:
                        dicall[ikey][k] = v
            else:
                dicall[ikey] = dic

    for ikey, dic in dicall.items():
        smis   = [k for k in dic.keys()]
        scorel = [d['score'] for d in dic.values()]
        iscorl = [d['iscor'] for d in dic.values()]
        indexl = [d['idx'] for d in dic.values()]

        scoretsor = torch.tensor(scorel)
        n = 100
        if n > len(scorel):
            n = len(scorel)

        values, indices = torch.topk(scoretsor, n)

        scorel = values
        smis   = [smis[i] for i in indices]
        iscorl = [iscorl[i] for i in indices]
        indexl = [indexl[i] for i in indices]

        try:
            i = iscorl.index(True)
            k = 'Hit %.3d' %(i+1)
            if k in coridxd:
                coridxd[k] += 1
            else:
                coridxd[k] = 1
        except:
            pass

    ks = sorted(list(coridxd.keys()))
    dc = {}
    sumtop3 = 0

    for k in ks:
        dc[k] = [coridxd[k]]
        if k in ['Hit 001', 'Hit 002', 'Hit 003']:
            sumtop3 += coridxd[k]

    for i in range(100):
        k = 'Hit %.3d' %(i+1)
        if not k in dc:
            dc[k] = [0]

    '''if saveout:
        df0 = pd.DataFrame(dc)
        df0.to_csv('summary.csv', index=False)

        df = pd.DataFrame({
                         'MSFn': ikeysl,
                         'Item': iteml,
                         'Index': smisidl, 
                         'Smiles': smis,
                         'Score': scoresl,
                         'IsCorrect': iscorl})

        df.to_csv('predicted.csv', index=False)'''

    return sumtop3, dc, dicall

def test(modelfnl, datal, datafn=''):
    maxtop3 = 0
    maxoutt = ''

    for fn in modelfnl:
        d = torch.load(fn)
        CFG.load(d['config'])
        print(d['config'])
        CFG.save('', True)

        model = FragSimiModel(CFG).to(CFG.device)
        model.load_state_dict(d['state_dict'])
        model.to(CFG.device)

        sumtop3, dc, dicall = calc([model], datal, CFG, saveout=False)

        sumtop10 = 0
        for k in ['Hit %.3d' %(i+1) for i in range(10)]:
            if k in dc:
                sumtop10 += dc[k][0]

        sumtop50 = 0
        for k in ['Hit %.3d' %(i+1) for i in range(50)]:
            if k in dc:
                sumtop50 += dc[k][0]

        tops = {}
        for i in range(100):
            k = 'Hit %.3d' %(i+1)
            key = k.replace('Hit', 'Top')
            if not key in tops:
                tops[key] = [0]
            if k in dc:
                for n in range(i+1):
                    kk = 'Hit %.3d' %(n+1)
                    if kk in dc:
                        tops[key][0] += dc[kk][0]

        outt = f'Top1: {dc.setdefault("Hit 001", [0])[0]}, top3: {sumtop3}, top10: {sumtop10}, top50: {sumtop50} of {len(datal)}'

        if sumtop3 > maxtop3:
            maxtop3 = sumtop3
            maxoutt = outt

        dicall['testdata'] = datafn
        dicall['testrlt'] = outt
        pickle.dump(dicall, open(fn.replace('.pth', f'-{os.path.basename(datafn).split(".")[0]}-tstrlt.pkl'), 'wb'))

        df = pd.DataFrame(tops)
        df.to_csv(fn.replace('.pth', f'-{os.path.basename(datafn).split(".")[0]}-tstrlt.csv'), index=False)

    return maxoutt, maxtop3

def main(datafn, fnl):
    outl = []

    datal = json.load(open(datafn))
    logfn = f'predict_results.csv'

    if not os.path.exists(logfn):
        open(logfn, 'w').write('Index,Results,Model,Data\n')

    n = 0
    for n, fn in enumerate(fnl):
        out, _ = test([fn], datal, datafn)
        print(out, os.path.basename(fn))
        outl.append(out)
        open(logfn, 'a').write(f'{n},"{out}",{fn},{datafn}\n')

    print(outl)

if __name__ == '__main__':
    import time
    t0 = time.time()
    main(sys.argv[1], sys.argv[2:])
    print(300, time.time()-t0)
