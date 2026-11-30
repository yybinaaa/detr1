"""Recompute #179 preregistered decisions from the full-precision CSV tables."""
import csv,json,statistics
from pathlib import Path
def calculate(root):
 def read(n):
  with (root/n).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
 tr={x['run']:x for x in read('training.csv')};qu={x['run']:x for x in read('quantization.csv')}
 assert len(tr)==14 and len(qu)==12
 out={}
 for dataset in ['LW','NEU']:
  r=[float(tr[f'{dataset}-R18A_s{s}']['test_ap50_95']) for s in [42,43,44]]
  k=[float(tr[f'{dataset}-KDG18_s{s}']['test_ap50_95']) for s in [42,43,44]]
  ri=[float(qu[f'{dataset}-R18A_s{s}']['int8_ap50_95']) for s in [42,43,44]]
  ki=[float(qu[f'{dataset}-KDG18_s{s}']['int8_ap50_95']) for s in [42,43,44]]
  delta=[100*(b-a) for a,b in zip(r,k)];di=[100*(b-a) for a,b in zip(ri,ki)]
  sigma=100*statistics.stdev(r);threshold=max(.56,2*sigma)
  losses={'R18A':[100*(a-b) for a,b in zip(r,ri)],'KDG18':[100*(a-b) for a,b in zip(k,ki)]}
  lm={role:statistics.fmean(x) for role,x in losses.items()};allloss=losses['R18A']+losses['KDG18']
  out[dataset]={'seeds':[42,43,44],'fp32':{'baseline_mean':statistics.fmean(r),'baseline_sample_sd':statistics.stdev(r),'distilled_mean':statistics.fmean(k),'distilled_sample_sd':statistics.stdev(k),'paired_gain_pp':delta,'mean_paired_gain_pp':statistics.fmean(delta),'threshold_pp':threshold,'all_pairs_positive':all(x>0 for x in delta),'passes_distillation':all(x>0 for x in delta) and statistics.fmean(delta)>=threshold},'teacher':{'seed':42,'test_ap50_95':float(tr[f'{dataset}-A6_s42']['test_ap50_95']),'distilled_mean_minus_teacher_pp':100*(statistics.fmean(k)-float(tr[f'{dataset}-A6_s42']['test_ap50_95'])),'descriptive_only':True},'int8':{'baseline_mean':statistics.fmean(ri),'distilled_mean':statistics.fmean(ki),'paired_gain_pp':di,'mean_paired_gain_pp':statistics.fmean(di),'all_pairs_positive':all(x>0 for x in di),'passes_retained_gain':all(x>0 for x in di) and statistics.fmean(di)>=.56,'loss_pp_positive_means_drop':losses,'mean_loss_pp_by_family':lm,'near_lossless_by_family':{role:abs(x)<=.3 for role,x in lm.items()},'mean_loss_pp_all_six_students':statistics.fmean(allloss),'near_lossless_all_six_students':abs(statistics.fmean(allloss))<=.3}}
 return out
if __name__=='__main__':print(json.dumps(calculate(Path(__file__).resolve().parent),indent=2,allow_nan=False))
