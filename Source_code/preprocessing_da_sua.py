import argparse
from pathlib import Path
import pandas as pd

MODULE = 'BBB'
PRESENTATION = '2014J'
CUTOFF = 152
TARGET_ID = 15024

def preprocess(input_dir, output_file):
    p = Path(input_dir)
    def read(name, filtered):
        path = p / name
        return pd.read_csv(path if path.exists() else p / filtered)
    info = read('studentInfo.csv', 'studentInfo_BBB_2014J.csv')
    meta = read('assessments.csv', 'assessments_BBB_2014J.csv')
    scores = read('studentAssessment.csv', 'studentAssessment_BBB_2014J.csv')
    vle = read('studentVle.csv', 'studentVle_before_TMA5_BBB_2014J.csv')
    info = info.loc[(info.code_module == MODULE) & (info.code_presentation == PRESENTATION)].copy()
    meta = meta.loc[(meta.code_module == MODULE) & (meta.code_presentation == PRESENTATION)].copy()
    scores = scores.loc[scores.id_assessment.isin(meta.id_assessment)].copy()
    target = scores.loc[scores.id_assessment == TARGET_ID, ['id_student', 'score', 'date_submitted']].rename(columns={'score': 'TMA5_score'})
    # Only evaluate students with a future, observed target submission.
    target = target.loc[(target.date_submitted > CUTOFF) & target.TMA5_score.between(0, 100), ['id_student', 'TMA5_score']]
    prior = meta.loc[(meta.assessment_type == 'TMA') & (meta.date <= CUTOFF)].sort_values('date')
    names = {aid: f'TMA{i}_score' for i, aid in enumerate(prior.id_assessment, 1)}
    rows = scores.loc[scores.id_assessment.isin(names) & (scores.date_submitted <= CUTOFF) & scores.score.between(0,100)].copy()
    assert not rows.duplicated(['id_student','id_assessment']).any()
    rows['feature'] = rows.id_assessment.map(names)
    cols = list(names.values())
    wide = rows.pivot(index='id_student', columns='feature', values='score').reindex(columns=cols)
    wide.columns.name = None
    wide['prior_TMA_mean'] = wide[cols].mean(axis=1)
    wide['prior_TMA_count'] = wide[cols].count(axis=1)
    wide['prior_TMA_std'] = wide[cols].std(axis=1)
    vle = vle.loc[(vle.code_module == MODULE) & (vle.code_presentation == PRESENTATION) & (vle.date <= CUTOFF)].copy()
    # Retain source event rows; identical rows are not proven erroneous duplicates.
    interactions = vle.groupby('id_student').agg(total_clicks_pre_TMA5=('sum_click','sum'), active_days_pre_TMA5=('date','nunique'), active_sites_pre_TMA5=('id_site','nunique'), vle_records_pre_TMA5=('sum_click','size'))
    result = info.drop(columns=['final_result','code_module','code_presentation']).merge(wide, on='id_student', how='left', validate='one_to_one').merge(interactions, on='id_student', how='left', validate='one_to_one').merge(target, on='id_student', validate='one_to_one')
    result[interactions.columns] = result[interactions.columns].fillna(0)
    result['prior_TMA_count'] = result['prior_TMA_count'].fillna(0).astype(int)
    for col in cols:
        result[f'{col}_missing'] = result[col].isna().astype(int)
    for col in result.select_dtypes(exclude='number'):
        result[col] = result[col].fillna('Unknown')
    # Leave missing numeric values for the training-only imputer.
    result = result[['id_student'] + [c for c in result if c not in ['id_student','TMA5_score']] + ['TMA5_score']].sort_values('id_student')
    assert result.id_student.is_unique
    result.to_csv(output_file, index=False)
    print('Info:', len(info), 'VLE:', len(vle), 'VLE students:',vle.id_student.nunique(), 'VLE identical rows:',vle.duplicated().sum())
    print('Output:', result.shape, 'Missing:', result.isna().sum().to_dict())
    print('Target range:', result.TMA5_score.min(), result.TMA5_score.max())
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', default=str(Path(__file__).resolve().parent.parent / 'Dataset' / 'OULAD_goc'))
    parser.add_argument('--output', default=str(Path(__file__).resolve().parent.parent / 'Dataset' / 'students_clean_da_sua.csv'))
    args = parser.parse_args()
    preprocess(args.input_dir, args.output)
