from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
BASE=Path(__file__).resolve().parent

def find(name, explicit=None):
    if explicit:
        p=Path(explicit)
        if p.exists(): return p
        raise FileNotFoundError(p)
    for p in [BASE.parent/"Dataset"/name, BASE/name, BASE.parent/name, BASE.parent/'Mục 3.1 và 3.2.1'/name, BASE.parent/'Mục 3.3'/name]:
        if p.exists(): return p
    raise FileNotFoundError(f'Không tìm thấy {name}; hãy chỉ định đường dẫn qua tham số.')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--clean-csv'); ap.add_argument('--model-dir'); ap.add_argument('--output',default=str(BASE/'Evaluation_ket_qua_moi'))
    a=ap.parse_args(); md=find('Training_ket_qua_moi',a.model_dir); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(find('students_clean_da_sua.csv',a.clean_csv)); ids=pd.read_csv(md/'split_ids.csv')
    if not df.id_student.is_unique or not ids.id_student.is_unique or set(df.id_student)!=set(ids.id_student): raise ValueError('ID không khớp')
    if ids.split.value_counts().to_dict()!={'train':875,'validation':188,'test':188}: raise ValueError('Sai phân chia tập')
    features=pd.read_csv(md/'feature_manifest.csv').feature.tolist()
    summary=json.loads((md/'training_summary.json').read_text(encoding='utf-8')); best=summary['selected_model']
    data=ids.merge(df,on='id_student',validate='one_to_one'); test=data[data.split=='test']; X=test[features]; y=test.TMA5_score
    names=['Baseline','LinearRegression','DecisionTree','RandomForest']; labels=['Baseline','Linear Regression','Decision Tree','Random Forest']; models={n:joblib.load(md/(n+'.joblib')) for n in names}
    P={n:m.predict(X) for n,m in models.items()}; rows=[]
    for n,p in P.items():
        mse=mean_squared_error(y,p); rows.append(dict(model=n,MAE=mean_absolute_error(y,p),MSE=mse,RMSE=np.sqrt(mse),R2=r2_score(y,p)))
    res=pd.DataFrame(rows); res.to_csv(out/'results.csv',index=False); print(res.to_string(index=False))
    e=pd.DataFrame({'id_student':test.id_student,'actual':y,'pred':P[best]}); e['err']=e.actual-e.pred; e['abs']=e.err.abs(); e['group']=pd.cut(e.actual,[-np.inf,40,60,80,np.inf],right=False,labels=['<40','40–<60','60–<80','80–100']); g=e.groupby('group',observed=True).agg(n=('err','size'),bias=('err','mean'),MAE=('abs','mean')); g.to_csv(out/'errors_groups.csv'); e.to_csv(out/'errors_best.csv',index=False)
    pi=permutation_importance(models[best],X,y,n_repeats=20,random_state=42,scoring='neg_root_mean_squared_error'); imp=pd.DataFrame({'feature':features,'mean':pi.importances_mean,'std':pi.importances_std}).sort_values('mean',ascending=False); imp.to_csv(out/'importance.csv',index=False)
    stats={'selected_model':best,'within5':float((e['abs']<=5).mean()),'within10':float((e['abs']<=10).mean()),'over20':float((e['abs']>20).mean()),'min_prediction':float(min(map(np.min,P.values()))),'max_prediction':float(max(map(np.max,P.values())))}; (out/'summary.json').write_text(json.dumps(stats,indent=2)); print(g); print(imp.head(8)); print(stats)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(name): plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=220,bbox_inches='tight'); plt.close()
    fig,ax=plt.subplots(1,3,figsize=(11,3.6),sharey=True)
    for a,n,l in zip(ax,names[1:],labels[1:]):
        a.scatter(y,P[n],s=13,alpha=.55); a.plot([0,100],[0,100],'k--',lw=1); a.set_title(l); a.set_xlabel('Điểm thực tế')
    ax[0].set_ylabel('Điểm dự đoán'); save('fig_actual_pred')
    fig,ax=plt.subplots(2,2,figsize=(9,5.4))
    for a,k in zip(ax.flat,['MAE','MSE','RMSE','R2']):
        bars=a.bar(['Base','LR','DT','RF'],res[k]); a.set_title(k); a.bar_label(bars,fmt='%.3f',fontsize=8); a.margins(y=.22)
    save('fig_metrics')
    t=imp.head(8).iloc[::-1]; fig,ax=plt.subplots(figsize=(7.5,3.7)); ax.barh(t.feature,t['mean'],xerr=t['std'],alpha=.8); ax.axvline(0,color='black',lw=.7); ax.set_xlabel('Mức tăng RMSE khi hoán vị (điểm)'); save('fig_importance')
    fig,ax=plt.subplots(figsize=(7,3.4)); ax.boxplot([y.to_numpy()-P[n] for n in names], tick_labels=labels); ax.axhline(0,color='black',lw=.8); ax.set_ylabel('Sai số (thực tế − dự đoán)'); save('fig_residuals')
    print('Đã xuất kết quả:',out)
if __name__=='__main__': main()
