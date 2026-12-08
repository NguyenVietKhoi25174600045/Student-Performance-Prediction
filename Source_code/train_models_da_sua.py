from pathlib import Path
import argparse, json, sys
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = Path(__file__).resolve().parent
CAT = ['gender','region','highest_education','imd_band','age_band','disability']
NUM = ['num_of_prev_attempts','studied_credits'] + [f'TMA{i}_score' for i in range(1,5)] + ['prior_TMA_mean','prior_TMA_count','prior_TMA_std','total_clicks_pre_TMA5','active_days_pre_TMA5','active_sites_pre_TMA5','vle_records_pre_TMA5'] + [f'TMA{i}_score_missing' for i in range(1,5)]
TARGET = 'TMA5_score'

def locate(name, explicit):
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file(): return p
        raise SystemExit(f'Không tìm thấy: {p}')
    paths = [BASE.parent/"Dataset"/name, BASE/name, BASE.parent/name, BASE.parent/'Mục 3.1 và 3.2.1'/name, BASE.parent/'Mục 3.2.2'/'EDA_ket_qua_moi'/name, BASE.parent/'Mục 3.2.2'/'EDA_ket_qua_da_sua'/name]
    for p in paths:
        if p.is_file(): return p
    matches = sorted(BASE.parent.rglob(name)) if BASE.parent != BASE.parent.parent else []
    if len(matches)==1: return matches[0]
    raise SystemExit(f'Hãy chỉ định đường dẫn {name} bằng tham số CLI. Các bản tìm thấy: {matches}')

def metrics(y, pred):
    mse = mean_squared_error(y,pred)
    return {'MAE':mean_absolute_error(y,pred), 'MSE':mse, 'RMSE':np.sqrt(mse), 'R2':r2_score(y,pred)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--clean-csv')
    ap.add_argument('--split-csv')
    ap.add_argument('--output', default=str(BASE/'Training_ket_qua_moi'))
    args=ap.parse_args()
    data_path=locate('students_clean_da_sua.csv',args.clean_csv)
    split_path=locate('split_ids.csv',args.split_csv or (str(BASE/'EDA_ket_qua_moi'/'split_ids.csv') if (BASE/'EDA_ket_qua_moi'/'split_ids.csv').is_file() else None))
    df=pd.read_csv(data_path)
    ids=pd.read_csv(split_path)
    if not df.id_student.is_unique or not ids.id_student.is_unique or set(df.id_student)!=set(ids.id_student):
        raise ValueError('Danh sách ID không khớp hoặc bị trùng.')
    if set(ids.split)!= {'train','validation','test'} or ids.split.value_counts().to_dict()!= {'train':875,'validation':188,'test':188}:
        raise ValueError('Danh sách chia tập không đúng cấu hình đã thống nhất.')
    if not df[TARGET].between(0,100).all() or not set(CAT+NUM).issubset(df.columns):
        raise ValueError('CSV không đúng cấu trúc hoặc nhãn không hợp lệ.')
    data=ids.merge(df,on='id_student',validate='one_to_one')
    train=data[data.split=='train']; val=data[data.split=='validation']
    features=NUM+CAT
    X_train,y_train=train[features],train[TARGET]
    X_val,y_val=val[features],val[TARGET]
    num_pipe=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])
    cat_pipe=Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))])
    preprocess=ColumnTransformer([('num',num_pipe,NUM),('cat',cat_pipe,CAT)])
    grids={
      'Baseline':[(DummyRegressor(strategy='mean'),{'strategy':'mean'})],
      'LinearRegression':[(LinearRegression(),{})],
      'DecisionTree':[(DecisionTreeRegressor(max_depth=d,min_samples_leaf=l,random_state=42),{'max_depth':d,'min_samples_leaf':l}) for d in [3,5,8,12,None] for l in [2,5,10]],
      'RandomForest':[(RandomForestRegressor(n_estimators=n,max_depth=d,min_samples_leaf=2,random_state=42,n_jobs=-1),{'n_estimators':n,'max_depth':d,'min_samples_leaf':2}) for n in [100,200] for d in [None,8,12]]}
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    rows=[]; trials=[]; best_params={}
    for name, candidates in grids.items():
        best=None; best_rmse=float('inf')
        for estimator, params in candidates:
            model=Pipeline([('preprocess',clone(preprocess)),('model',estimator)])
            model.fit(X_train,y_train)
            v=metrics(y_val,model.predict(X_val)); t=metrics(y_train,model.predict(X_train))
            row={'model':name,'parameters':json.dumps(params),**{k+'_train':x for k,x in t.items()},**{k+'_validation':x for k,x in v.items()}}
            trials.append(row)
            if v['RMSE']<best_rmse:
                best_rmse=v['RMSE']; best=model; best_row=row; best_params[name]=params
        rows.append(best_row)
        joblib.dump(best,output/(name+'.joblib'))
    results=pd.DataFrame(rows).sort_values('RMSE_validation')
    results.to_csv(output/'validation_results.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(trials).to_csv(output/'tuning_results.csv',index=False)
    pd.DataFrame({'feature':features,'type':['numeric']*len(NUM)+['categorical']*len(CAT)}).to_csv(output/'feature_manifest.csv',index=False)
    ids.to_csv(output/'split_ids.csv',index=False)
    (output/'training_summary.json').write_text(json.dumps({'selected_model':results.iloc[0]['model'],'parameters':best_params,'counts':ids.split.value_counts().to_dict(),'versions':{'python':sys.version,'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__,'joblib':joblib.__version__}},indent=2),encoding='utf-8')
    print('Dữ liệu:',data_path,'\nChia tập:',split_path)
    print(results.to_string(index=False))
    print('Đã lưu:',output.resolve(),'\nChưa đánh giá Test; dành cho Phần 4.')

if __name__=='__main__': main()
