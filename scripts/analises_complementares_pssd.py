#!/usr/bin/env python3
"""Analises adicionais sem novo treinamento; uso exclusivamente local."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import argparse
from pathlib import Path
import hashlib, json, math, platform, threading, time
import joblib
import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import interp1d
from scipy.stats import rankdata
import tensorflow as tf
import autogluon.core
from autogluon.tabular import TabularPredictor
from sklearn.metrics import r2_score

parser=argparse.ArgumentParser()
parser.add_argument('--base', type=Path, required=True)
parser.add_argument('--saida', type=Path, required=True)
args=parser.parse_args()
base=args.base; out=args.saida; out.mkdir(parents=True, exist_ok=True)
test=base/'results/avaliacoes_teste/teste_congelado_onsxc50d'
data=base/'data/Usable_Data.csv'; relpath=base/'data/relative_factors_data.csv'
splitpath=base/'results/split_seed42/splits.csv'
ag=base/'results/campanhas/autogluon_completo_v2_qvdJ85Uv'
mlp=base/'results/campanhas/mlp_l47RaX90'; cont=mlp/'continuacao_AQQZz190'
uncpath=Path(__file__).resolve().parent/'fluencia_nao_colidida.csv.gz'
features=['Z','E_in','t']; keys=['Atomic Number','Energy','Mean Free Path']
bins=[f'bin_{i}' for i in range(1,31)]; names=['autogluon','mlp','gam_ridge','ridge']
expected={data:'0a47a0c2dd3adff1f3b0b697fc85905edfc7836bd1716ab658b11f1c60532ef6',
          relpath:'28005c2df2cf12a7b3c6766f8f2a0089b6d2620f14fdaed27c6ea3f8626b9e5a',
          splitpath:'68a2aca5e0f21131baf1242e3812fa6eb1bc25fa55ded6fd2b5115ecfe1e409a'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*1024*1024): h.update(b)
 return h.hexdigest()
def save(name,value):
 (out/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
start=time.monotonic()
print('===== CONFERINDO DADOS E PREVISOES =====',flush=True)
for p,h in expected.items():
 if sha(p)!=h: raise RuntimeError(f'Hash divergente: {p}')
 print('Conferido:',p.name,flush=True)
df=pd.read_csv(data); rel=pd.read_csv(relpath); split=pd.read_csv(splitpath); unc=pd.read_csv(uncpath)
if len(df)!=32384 or len(rel)!=len(df) or len(split)!=len(df) or len(unc)!=len(df): raise RuntimeError('Linhas divergentes')
if list(df.columns)!=features+bins or not np.array_equal(split.row_id,np.arange(len(df))): raise RuntimeError('Colunas ou IDs invalidos')
for other,cols in [(rel,keys),(unc,keys),(split,features)]:
 if not np.allclose(df[features].to_numpy(float),other[cols].to_numpy(float),rtol=0,atol=1e-12): raise RuntimeError('Chaves divergentes')
fluxcols=[x for x in rel if x.startswith('Flux_')]
if len(fluxcols)!=30: raise RuntimeError('Quantidade de grupos inesperada')
ids=split.loc[split['split']=='test','row_id'].to_numpy(); vids=split.loc[split['split']=='validation','row_id'].to_numpy(); tids=split.loc[split['split']=='train','row_id'].to_numpy()
if (len(ids),len(vids),len(tids))!=(6477,5182,20725): raise RuntimeError('Particoes divergentes')
x=df.loc[ids,features].reset_index(drop=True); y=df.loc[ids,bins].to_numpy(float)
r=rel.loc[ids,fluxcols].to_numpy(float); u=unc.loc[ids,'Flux_Uncollided'].to_numpy(float)
if not np.isfinite(u).all() or (u<=0).any() or not np.isfinite(r).all() or (r<0).any(): raise RuntimeError('Dados fisicos invalidos')
mask=r>0
if not np.all(y[~mask]==-5) or not np.allclose(y[mask],np.log10(r[mask]),rtol=0,atol=1e-10): raise RuntimeError('Transformacao divergente')
preds={}; hashes={}
for n in names:
 p=test/f'predicoes_{n}.csv'; d=pd.read_csv(p)
 if not np.array_equal(d.row_id,ids): raise RuntimeError(f'IDs divergentes: {n}')
 v=d[bins].to_numpy(float)
 if v.shape!=y.shape or not np.isfinite(v).all(): raise RuntimeError(f'Predicoes invalidas: {n}')
 preds[n]=v; hashes[n]=sha(p)

print('\n===== WILCOXON EXATO CONDICIONAL =====',flush=True)
err_ag=np.mean(np.abs(preds['autogluon']-y),axis=1); err_mlp=np.mean(np.abs(preds['mlp']-y),axis=1)
d=err_ag-err_mlp; d=d[d!=0]; ranks=rankdata(np.abs(d),method='average'); ranks2=np.rint(2*ranks).astype(np.int64)
if not np.allclose(ranks2,2*ranks,rtol=0,atol=1e-9): raise RuntimeError('Postos inesperados')
positive=int(ranks2[d>0].sum()); negative=int(ranks2[d<0].sum()); w2=min(positive,negative)
if w2>100000: raise RuntimeError('Cauda grande demais para algoritmo exato previsto')
dp=[0]*(w2+1); dp[0]=1
for rank in ranks2:
 k=int(rank)
 if k<=w2:
  for s in range(w2,k-1,-1): dp[s]+=dp[s-k]
tail=sum(dp)
if w2*2==positive+negative: logp=0.0
else: logp=min(0., math.log10(2*tail)-len(d)*math.log10(2))
exponent=math.floor(logp); mantissa=10**(logp-exponent)
wil={'n_nao_empates':int(len(d)),'estatistica_w':w2/2,'contagem_cauda':str(tail),
     'log10_p_exato_condicional_bilateral':logp,'p_notacao_cientifica':f'{mantissa:.6f}e{exponent}',
     'metodo':'enumeracao exata da cauda sob sinais equiprovaveis, postos com empates',
     'ressalva':'pressupoe simetria e independencia de sinais; amostras podem ser dependentes'}
save('wilcoxon_exato.json',wil);print(json.dumps(wil,indent=2,ensure_ascii=False),flush=True)

print('\n===== GRANDEZAS INTEGRAIS E INDICE DO PSSD =====',flush=True)
DE=np.array([0,.01,.015,.02,.03,.04,.05,.06,.08,.1,.15,.2,.3,.4,.5,.6,.8,1.,1.25,1.5,2.,3.,4.,5.,6.,8.,10.])
DF=np.array([0.,2.24e-13,9.47e-14,5.10e-14,2.18e-14,1.29e-14,9.70e-15,8.64e-15,9.12e-15,1.10e-14,1.77e-14,2.53e-14,4.08e-14,5.58e-14,7.02e-14,8.39e-14,1.09e-13,1.32e-13,1.58e-13,1.81e-13,2.22e-13,2.92e-13,3.54e-13,4.12e-13,4.68e-13,5.78e-13,6.86e-13])
edges=np.array([0,.01,.015,.02,.03,.04,.05,.06,.08,.1,.15,.2,.3,.4,.5,.6,.8,1.,1.022,1.25,1.5,2.,2.044,3.,4.,5.,6.,7.,8.,9.,10.])
f=interp1d(DE,DF,kind='cubic',fill_value='extrapolate'); weights=np.abs((f(edges[:-1])+f(edges[1:]))/2); denom=f(x.E_in.to_numpy(float))
if (denom<=0).any() or not np.isfinite(denom).all(): raise RuntimeError('Coeficientes invalidos')
refsum=r.sum(axis=1); refphi=u*refsum; refebf=(r@weights)/denom
tab=x.copy();tab.insert(0,'row_id',ids);tab['fluencia_nao_colidida']=u;tab['soma_relativa_ref']=refsum;tab['fluencia_30grupos_ref']=refphi;tab['indice_pssd_ref']=refebf
metrics={}
def met(ref,cal):
 e=cal-ref; m=ref>0; relerr=np.abs(e[m]/ref[m])*100
 return {'n':int(len(ref)),'n_referencia_positiva':int(m.sum()),'mae':float(np.mean(np.abs(e))),'rmse':float(np.sqrt(np.mean(e**2))),
         'r2':float(r2_score(ref,cal)),'erro_relativo_mediano_pct':float(np.median(relerr)) if m.any() else None,
         'erro_relativo_p95_pct':float(np.quantile(relerr,.95)) if m.any() else None}
for i,n in enumerate(names,1):
 if np.max(preds[n])>=300: raise RuntimeError('Previsao log extrema')
 p=np.power(10.,preds[n]); s=p.sum(axis=1); phi=u*s; eb=(p@weights)/denom
 if not all(np.isfinite(z).all() for z in (s,phi,eb)): raise RuntimeError('Resultado nao finito')
 tab[f'soma_relativa_{n}']=s;tab[f'fluencia_30grupos_{n}']=phi;tab[f'indice_pssd_{n}']=eb
 metrics[n]={'soma_relativa':met(refsum,s),'fluencia_30grupos':met(refphi,phi),'indice_pssd':met(refebf,eb)}
 print(f'{i}/4 {n}: calculado em {time.monotonic()-start:.1f}s',flush=True)
tab.to_csv(out/'grandezas_por_amostra.csv',index=False)
phys={'resultados':metrics,'observacoes':['Soma dos 30 grupos como representados na base; cobertura energetica limitada.',
 'A normalizacao relativa e a regra do indice foram reproduzidas a partir dos scripts e dados PSSD recuperados.',
 'Chamar soma relativa de buildup de fluencia depende de confirmar a inclusao da componente nao colidida.',
 'Indice ponderado usa os coeficientes do script EBF recuperado; natureza e fonte dos coeficientes devem ser verificadas.',
 'Predicoes convertidas por 10**y sem mascara baseada em zeros verdadeiros; sentinel pode gerar contribuicao nao nula.',
 'Fluencia condicionada a geometria e normalizacao da fonte do PSSD; nao implica validacao experimental.']}
save('grandezas_resumo.json',phys)

print('\n===== CARREGANDO MODELOS PARA LATENCIA E SHAP =====',flush=True)
predictors=[]
for i,n in enumerate(bins,1):
 p=(base/'results/pilotos/autogluon_600s_pcwevCtR/modelo/bin_1' if i==1 else
    base/'results/pilotos/complemento_bin2_5GHTYWJ6/modelo_bin_2' if i==2 else ag/'modelos'/n)
 predictors.append(TabularPredictor.load(str(p)))
sx=joblib.load(mlp/'scaler_x.joblib'); sy=joblib.load(mlp/'scaler_y.joblib')
net=tf.keras.models.load_model(cont/'modelo_continuado.keras',compile=False)
def ag_predict(inputs,label):
 chain=inputs.copy(); chain['Z']=np.rint(chain['Z']).astype(int); output=np.empty((len(chain),30)); t=time.monotonic()
 for j,n in enumerate(bins):
  current=time.monotonic(); stop=threading.Event()
  def heartbeat():
   while not stop.wait(30): print(f'{label}: bin {j+1}/30 em andamento | bin {time.monotonic()-current:.0f}s | total {time.monotonic()-t:.0f}s',flush=True)
  monitor=threading.Thread(target=heartbeat,daemon=True); monitor.start()
  try: p=np.asarray(predictors[j].predict(chain),float)
  finally: stop.set(); monitor.join()
  output[:,j]=p; chain[n]=p
  if (j+1)%5==0 or j==29:
   elapsed=time.monotonic()-t; eta=elapsed/(j+1)*(29-j)
   print(f'{label} {j+1}/30 | decorrido {elapsed:.1f}s | restante estimado {eta:.1f}s',flush=True)
 return output
def mlp_predict(inputs):
 return sy.inverse_transform(net(sx.transform(inputs[features].to_numpy(float)).astype('float32'),training=False).numpy())

print('\n===== LATENCIA DE UMA PREVISAO =====',flush=True)
single=x.iloc[:1].copy(); _=ag_predict(single,'Aquecimento');_=mlp_predict(single)
lat={n:[] for n in ('autogluon','mlp')}
for trial in range(3):
 for name,fn in [('autogluon',lambda:ag_predict(single,'Latencia')),('mlp',lambda:mlp_predict(single))]:
  t=time.perf_counter(); p=np.asarray(fn()); duration=time.perf_counter()-t
  if not np.allclose(p,preds[name][:1],rtol=1e-5,atol=2e-5): raise RuntimeError(f'Predicao individual divergente: {name}')
  lat[name].append(duration*1000)
 print(f'Repeticao {trial+1}/3: AG={lat["autogluon"][-1]:.3f} ms | MLP={lat["mlp"][-1]:.3f} ms',flush=True)
latreport={'row_id':int(ids[0]),'amostra':'primeira observacao da particao de teste',
           'tempos_ms':lat,'mediana_ms':{n:float(np.median(v)) for n,v in lat.items()},
           'observacoes':['Tres medicoes apos aquecimento de uma amostra; nao caracterizam toda a distribuicao.',
           'Objetos preditores carregados antes da medida; leituras tardias de modelos e preparacao dos atributos podem estar incluidas.',
           'Comparacao nesta maquina e carga de trabalho; nao estabelece classificacao geral de tecnologias.']}
save('latencia_individual.json',latreport)

print('\n===== SHAP INTERVENCIONAL EXATO: TRES ENTRADAS =====',flush=True)
rng=np.random.default_rng(42); bgids=rng.choice(tids,size=20,replace=False); explained=rng.choice(ids,size=500,replace=False)
background=df.loc[bgids,features].to_numpy(float); points=df.loc[explained,features].to_numpy(float)
nb=len(background); ne=len(points); blocks=[]
for maskbits in range(8):
 for point in points:
  data_bg=background.copy()
  for j in range(3):
   if maskbits & (1<<j): data_bg[:,j]=point[j]
  blocks.append(data_bg)
allinputs=pd.DataFrame(np.concatenate(blocks),columns=features)
print(f'Coalizoes=8, amostras explicadas={ne}, fundo={nb}; previsoes em lote={len(allinputs)}',flush=True)
# Valores fisicos sao discretos; arredondar remove pequenas diferencas de
# representacao entre CSVs. Checar antes que nao ha colisoes apos arredondar.
lookup=unc.rename(columns=dict(zip(keys,features)))[features+['Flux_Uncollided']].copy()
join_inputs=allinputs[features].copy()
for feature in features:
 if lookup[feature].nunique()!=lookup[feature].round(12).nunique():
  raise RuntimeError(f'Arredondamento causaria colisao em {feature}')
 lookup[feature]=lookup[feature].round(12)
 join_inputs[feature]=join_inputs[feature].round(12)
if lookup.duplicated(features).any(): raise RuntimeError('Chaves de fluencia duplicadas')
unc_shap=join_inputs.merge(lookup,on=features,how='left',sort=False,validate='many_to_one')['Flux_Uncollided'].to_numpy(float)
if not np.isfinite(unc_shap).all() or (unc_shap<=0).any():
 raise RuntimeError('Nao foi possivel localizar a fluencia nao colidida para todas as coalizoes SHAP')
print('Associacao das coalizoes a fluencia nao colidida: aprovada.',flush=True)
outs={'autogluon':ag_predict(allinputs,'SHAP AutoGluon'),'mlp':mlp_predict(allinputs)}
rows=[]; tensors={}
for name,pred in outs.items():
 if np.max(pred)>=300: raise RuntimeError('Predicao SHAP extrema')
 phi_30=unc_shap*np.power(10.,pred).sum(axis=1)
 if not np.isfinite(phi_30).all(): raise RuntimeError('Fluencia SHAP nao finita')
 combined=np.column_stack((pred,phi_30)); targets=bins+['fluencia_30_grupos']
 values=combined.reshape(8,ne,nb,31).mean(axis=2); phi=np.zeros((ne,3,31),float)
 for j in range(3):
  for bits in range(8):
   if bits & (1<<j): continue
   k=bits.bit_count(); weight=math.factorial(k)*math.factorial(2-k)/math.factorial(3)
   phi[:,j,:]+=weight*(values[bits|(1<<j)]-values[bits])
 residual=values[7]-values[0]-phi.sum(axis=1)
 tolerance=1e-8*max(1.,float(np.max(np.abs(values[7]-values[0]))))
 if np.max(np.abs(residual))>tolerance: raise RuntimeError('Falha na propriedade de soma SHAP')
 tensors[name]=phi
 for j,feature in enumerate(features):
  for k,b in enumerate(targets): rows.append({'modelo':name,'variavel':feature,'saida':b,'media_absoluta_shap':float(np.mean(np.abs(phi[:,j,k])))})
 print(f'{name}: erro maximo propriedade de soma={np.max(np.abs(residual)):.3g}',flush=True)
pd.DataFrame(rows).to_csv(out/'shap_media_absoluta_por_bin.csv',index=False)
np.savez_compressed(out/'shap_valores.npz',row_ids=explained,background_ids=bgids,autogluon=tensors['autogluon'],mlp=tensors['mlp'])
save('shap_protocolo.json',{'metodo':'valores de Shapley interventional exatos sobre 3 atributos, fundo empirico',
 'seed':42,'amostras_teste':explained.tolist(),'amostras_fundo_treinamento':bgids.tolist(),
 'observacoes':['500 amostras de teste e 20 amostras de fundo; nao sao necessariamente as mesmas do estudo anterior.',
 'A substituicao independente de atributos pode criar combinacoes fora da distribuicao dos dados.',
 'Saidas explicadas: 30 bins codificados e fluencia reconstruida como soma dos 30 grupos.',
 'Para fluencia usa-se fator nao colidido da grade PSSD e 10**predicao sem mascara de zero.',
 'Contribuicoes nao sao efeitos causais nem provam consistencia fisica.']})
save('execucao.json',{'tempo_segundos':time.monotonic()-start,'versoes':{'python':platform.python_version(),
 'autogluon':autogluon.core.__version__,'tensorflow':tf.__version__,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__},
 'hashes_entrada':{p.name:sha(p) for p in [data,relpath,splitpath,uncpath]},'hashes_predicoes':hashes,
 'teste_previamente_avaliado':True,'modelos_treinados_nesta_etapa':False})
print('\n===== ANALISES CONCLUIDAS =====',flush=True)
print('Pasta:',out,flush=True);print('Tempo total:',round(time.monotonic()-start,1),'s',flush=True)
print('Wilcoxon:',wil['p_notacao_cientifica'],flush=True)
print('Latencia mediana (ms):',latreport['mediana_ms'],flush=True)
print('Indice PSSD por modelo:',json.dumps({n:metrics[n]['indice_pssd'] for n in names},ensure_ascii=False),flush=True)
