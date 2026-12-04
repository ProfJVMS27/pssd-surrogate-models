#!/usr/bin/env python3
"""Verify PSSD source files, identity, grid and source transformation without ML dependencies."""
import csv, hashlib, json, math
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
if not DATA.is_dir():
    DATA = ROOT / 'dados'
EXPECTED = '0a47a0c2dd3adff1f3b0b697fc85905edfc7836bd1716ab658b11f1c60532ef6'

def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def main():
    usable, relative, logged = (DATA / n for n in ('Usable_Data.csv', 'relative_factors_data.csv', 'log_relative_factors.csv'))
    hashes = {p.name: sha256(p) for p in (usable, relative, logged)}
    if hashes[usable.name] != EXPECTED:
        raise SystemExit('Hash de Usable_Data.csv não corresponde à cópia auditada; interrompendo.')
    with usable.open(encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f); cols=rd.fieldnames
        expected_cols = ['Z', 'E_in', 't'] + [f'bin_{i}' for i in range(1,31)]
        if cols != expected_cols:
            raise SystemExit('Colunas inesperadas em Usable_Data.csv')
        keys=set(); counts=0
        for row in rd:
            key=(int(float(row['Z'])), float(row['E_in']), float(row['t']))
            if key in keys: raise SystemExit(f'Chave duplicada: {key}')
            keys.add(key); counts+=1
    positives=zeros=0; max_error=0.0
    with relative.open(encoding='utf-8-sig', newline='') as fr, logged.open(encoding='utf-8-sig', newline='') as fl:
        rr,lr=csv.DictReader(fr),csv.DictReader(fl)
        bins=[c for c in rr.fieldnames if c.startswith('Flux_')]
        if len(bins)!=30 or bins[14]!='Flux_0.6MeV' or bins!=[c for c in lr.fieldnames if c.startswith('Flux_')]:
            raise SystemExit('A grade original de bins é diferente da esperada.')
        for n,(r,l) in enumerate(zip_longest(rr,lr),1):
            if r is None or l is None: raise SystemExit('Arquivos de origem têm comprimentos diferentes.')
            if any(r[k]!=l[k] for k in ('Atomic Number','Energy','Mean Free Path')):
                raise SystemExit(f'Chaves divergentes na linha {n}')
            for c in bins:
                x=float(r[c]); z=float(l[c])
                if x>0: positives+=1; max_error=max(max_error,abs(z-math.log10(x)))
                elif x==0 and z==-5: zeros+=1
                else: raise SystemExit(f'Transformação inesperada: linha {n}, coluna {c}')
        if n!=counts: raise SystemExit('Quantidade de linhas não corresponde ao dataset utilizável.')
    if counts!=32384 or max_error>1e-10: raise SystemExit('Falha nos valores esperados da auditoria de origem.')
    result={'sha256':hashes,'rows':counts,'positive_values':positives,'zero_values':zeros,'max_log10_error':max_error,'output_columns':bins,'note':'-5 é marcador de zero no arquivo original auditado; isto não define o tratamento das predições.'}
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
