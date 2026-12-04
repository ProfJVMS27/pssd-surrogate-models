"""Reproduz os numeros historicos e documenta diferencas da reconstrucao."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

root=Path(__file__).resolve().parent
old_f=root/'entradas_historicas/fluence_total_raw_data.csv'
old_b=root/'entradas_historicas/fluence_buildup_data.csv'
new_file=root/'resultados_complementares/grandezas_por_amostra.csv'
data=root.parent/'Reconstrucao/data/Usable_Data.csv'
if not data.exists(): data=root.parent/'work/pssd_fisica/Usable_Data.csv'

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*1024*1024): h.update(b)
 return h.hexdigest()

f=pd.read_csv(old_f); b=pd.read_csv(old_b); n=pd.read_csv(new_file); df=pd.read_csv(data)
keys=['Z','E_in','t']; bins=[f'bin_{i}' for i in range(1,31)]
if len(f)!=6477 or len(b)!=5268 or len(n)!=6477: raise RuntimeError('Tamanhos historicos inesperados')
if any(z.duplicated(keys).any() for z in (f,b,n,df)): raise RuntimeError('Chaves duplicadas')

def metricas(frame, prefixo, model):
 ref=frame[f'{prefixo}_true'].to_numpy(float); pred=frame[f'{prefixo}_pred_{model}'].to_numpy(float)
 ape=np.abs(pred-ref)/(np.abs(ref)+1e-20)*100
 return {'n':len(ref),'rmse':float(np.sqrt(np.mean((pred-ref)**2))),
         'mae':float(np.mean(np.abs(pred-ref))),'r2':float(r2_score(ref,pred)),
         'mape_media_pct':float(np.mean(ape)),'mape_mediana_pct':float(np.median(ape))}

m=f.merge(df[keys+bins],on=keys,how='left',validate='one_to_one')
if m[bins].isna().any().any(): raise RuntimeError('Nao foi possivel associar os dados historicos')
edges=np.array([.01,.015,.02,.03,.04,.05,.06,.08,.1,.15,.2,.3,.4,.5,.6,.8,1.,1.022,1.25,1.5,2.,2.044,3.,4.,5.,6.,7.,8.,9.,10.])
old_pred=np.trapezoid(np.exp(m[bins].to_numpy(dtype=np.float32)),x=edges,axis=1)
if not np.allclose(old_pred,m['fluence_true'],rtol=1e-5,atol=1e-7): raise RuntimeError('Fluencia historica nao reproduzida')
bm=b.merge(f,on=keys,how='left',suffixes=('_b','_f'),validate='one_to_one')
if bm.fluence_true_f.isna().any() or not np.allclose(bm.fluence_true_b,bm.fluence_true_f): raise RuntimeError('Historicos nao coincidem')
if not np.allclose(b['buildup_true'],b['fluence_true']/np.exp(-b['t']),rtol=1e-10,atol=1e-8): raise RuntimeError('Buildup historico nao reproduzido')
if len(f[np.exp(-f.t)>1e-12])!=len(b): raise RuntimeError('Filtro historico inesperado')

report={'hashes':{p.name:digest(p) for p in [old_f,old_b,new_file,data]},
 'historico':{p:{mod:metricas(frame,p,mod) for mod in ['AutoGluon','MLP']} for p,frame in [('fluence',f),('buildup',b)]},
 'reproducao_fluencia_historica_maior_erro_absoluto':float(np.max(np.abs(old_pred-m.fluence_true.to_numpy()))),
 'filtro_historico':'exp(-t)>1e-12; exclui MFP 30, 35 e 40',
 'linhas_historico_antes_filtro':len(f),'linhas_historico_depois_filtro':len(b),
 'linhas_teste_atual':len(n),'sobreposicao_teste_historico_atual':len(f[keys].merge(n[keys],on=keys,validate='one_to_one')),
 'sobreposicao_buildup_filtrado_atual':len(b[keys].merge(n[keys],on=keys,validate='one_to_one')),
 'atual_indice_pssd':{mod:{'r2_todos':float(r2_score(n.indice_pssd_ref,n[f'indice_pssd_{mod}'])),
     'r2_t_ate_25':float(r2_score(n.loc[n.t<=25,'indice_pssd_ref'],n.loc[n.t<=25,f'indice_pssd_{mod}']))} for mod in ['autogluon','mlp']},
 'observacoes':['O historico aplicou exp aos logaritmos decimais, nao 10**y.',
                'O historico usou a grade nao uniforme do config recuperado, apesar da formula linear escrita no DOCX.',
                'O buildup historico foi a integral historica dividida por exp(-t), apos filtro.',
                'O indice atual usa fatores relativos lineares e pesos de resposta; nao e a mesma grandeza.',
                'O MAPE 0,44% historico e a media dos erros absolutos percentuais no CSV, nao a mediana.']}
(root/'reconciliacao_formulas_resultados.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
print(json.dumps(report,indent=2,ensure_ascii=False))
