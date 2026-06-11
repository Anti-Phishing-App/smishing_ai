!pip install python-mecab-kor

import os
import re
import sys
import joblib
import numpy as np
import pandas as pd
import MeCab
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Kaggle 환경 제어판
INPUT_DIR = "/kaggle/input/datasets/nockdu/my-models-v3"   # 캐글 인풋 데이터 경로
OUTPUT_DIR = "/kaggle/working/output/"             # 최종 결과물 저장 폴더
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 동기화할 타겟 데이터셋
DATA_PATH = os.path.join(INPUT_DIR, "combined_sms.csv")
TEXT_COLUMN = "text"

# 4개 모델 이름 매칭
VOTE = {
    "RF": "randomforest_sms_without500",
    "SVM": "svm_sms_without500",
    "NB": "naivebayes_sms_without500",
    "LR": "logisticregression_sms_without500"
}

# 메카브 엔진 전역 선언
mecab = MeCab.Tagger()

# 메카브 문장 성분 계측기
def analyze_sentence_features_fast(text_str):
    """품사 수치 행렬을 추출합니다."""
    text_str = str(text_str)
    total_len = len(text_str)
    eng_cnt = len(re.sub(r'[^a-zA-Z]', '', text_str))
    num_cnt = len(re.sub(r'[^0-9]', '', text_str))
    special_cnt = len(re.sub(r'[a-zA-Z0-9가-힣\s]', '', text_str))
    
    noun_cnt, josa_cnt, verb_cnt, adv_cnt = 0, 0, 0, 0
    
    node = mecab.parseToNode(text_str)
    while node:
        surface = node.surface
        feature = node.feature.split(',')
        tag = feature[0]
        
        if surface:
            if tag.startswith('N'):   noun_cnt += 1
            elif tag.startswith('J'): josa_cnt += 1
            elif tag.startswith('V'): verb_cnt += 1
            elif tag.startswith('M'): adv_cnt += 1
                
        node = node.next
        
    return [total_len, eng_cnt, num_cnt, special_cnt, noun_cnt, josa_cnt, verb_cnt, adv_cnt]

# 역오차 소프트맥스 가중치 최적화 함수
def calculate_row_weights(row):
    """4개 모델 확률 오차를 기반으로 합이 1.0인 가중치를 역산합니다."""
    label = row["label"]
    probs = np.array([row["score_RF"], row["score_SVM"], row["score_NB"], row["score_LR"]])
    
    errors = np.abs(label - probs)
    scaled_errors = -errors * 2.0
    exp_errors = np.exp(scaled_errors)
    weights = exp_errors / np.sum(exp_errors)
    
    return pd.Series({
        "weight_RF": round(weights[0], 2),
        "weight_SVM": round(weights[1], 2),
        "weight_NB": round(weights[2], 2),
        "weight_LR": round(weights[3], 2)
    })

# 메인 파이프라인 
def main():
    print("관리 모델(XGBoost) 연속 리빌딩 파이프라인 시동...")
    print(f"데이터셋 로드 중: {DATA_PATH}")
    
    if not os.path.exists(DATA_PATH):
        print(f"[에러] 캐글 인풋 경로에 파일이 없습니다. 경로를 확인하세요: {DATA_PATH}")
        return
        
    df = pd.read_csv(DATA_PATH)
    texts_list = df[TEXT_COLUMN].astype(str).tolist()

    # 4개 모델 스코어 수집
    print("\n1. 4개 모델의 최신 스코어 레이어 수집 시작...")
    for nick, prefix in VOTE.items():
        model_file = f"{prefix}_phishing_model.pkl"
        vec_file = f"{prefix}_tfidf_vectorizer.pkl"
        
        m_path = os.path.join(INPUT_DIR, model_file)
        v_path = os.path.join(INPUT_DIR, vec_file)
        
        if not (os.path.exists(m_path) and os.path.exists(v_path)):
            print(f"[경고] {nick} 모델이 인풋 폴더에 없습니다! 패스합니다.")
            df[f"score_{nick}"] = 0.5
            continue
            
        current_vectorizer = joblib.load(v_path)
        current_model = joblib.load(m_path)
        
        X_vec = current_vectorizer.transform(texts_list)
        df[f"score_{nick}"] = current_model.predict_proba(X_vec)[:, 1]
    print(" └─ 4개 모델 스코어 융합 완료")

    # 캐글 환경 내장 고속 메카브 8대 성분
    print("\nMeCab 형태소 분해 엔진 구동...")
    features_list = []
    for idx, text in enumerate(texts_list):
        features_list.append(analyze_sentence_features_fast(text))
        if (idx + 1) % 4000 == 0 or (idx + 1) == len(df):
            print(f" └─ MeCab 계측 진행도: {idx + 1}/{len(df)} 건 완료")
            
    feature_cols = ["feat_글자수", "feat_영어수", "feat_숫자수", "feat_특수문자수", "feat_명사수", "feat_조사수", "feat_동사수", "feat_부사수"]
    df_features = pd.DataFrame(features_list, columns=feature_cols)
    df = pd.concat([df, df_features], axis=1)

    # 모델 성능 기반 가중치 역산
    print("\n4개 모델 오차 기반 소프트맥스 가중치(Y) 역산 중...")
    df_weights = df.apply(calculate_row_weights, axis=1)
    df = pd.concat([df, df_weights], axis=1)
    
    # 중간 정산 마스터 파일 백업 저장
    PIPELINE_RESULT_PATH = os.path.join(OUTPUT_DIR, "sms_pipeline_result_v3.csv")
    df.to_csv(PIPELINE_RESULT_PATH, index=False, encoding="utf-8-sig")
    print(f" └─ 중간 정산 행렬 완성 및 백업 완료 -> {PIPELINE_RESULT_PATH}")

    # 관리 모델(XGBoost) 트레이닝
    # --------------------------------------------------------
    print("\n관리 모델(XGBoost) 최종 트레이닝 시작...")
    target_cols = ["weight_RF", "weight_SVM", "weight_NB", "weight_LR"]
    
    X = df[feature_cols]
    y = df[target_cols]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    overseer_model = XGBRegressor(
        n_estimators=500,     # 촘촘한 정밀도 유지
        max_depth=9,          # 메카브 8대 밀도 성분 딥다이브
        learning_rate=0.03,   
        min_child_weight=3,   
        subsample=0.8,        
        random_state=42,
        tree_method="hist"     # 고속 학습 가동
    )
    
    overseer_model.fit(X_train, y_train)
    
    # 모의고사 채점 및 설명력 평가
    y_pred = overseer_model.predict(X_test)
    print("\n" + "="*50)
    print("[관리 모델 학습 완료 성적표]")
    print("="*50)
    for i, col in enumerate(target_cols):
        mse = mean_squared_error(y_test.iloc[:, i], y_pred[:, i])
        r2 = r2_score(y_test.iloc[:, i], y_pred[:, i])
        print(f" └─ {col} 예측력 -> 평균오차(MSE): {mse:.4f} / 설명력(R2): {r2:.2f}")
    print("="*50)
    
    # 관리 모델 파일 최종 저장
    OVERSEER_PATH = os.path.join(OUTPUT_DIR, "xgboost_overseer_sms.joblib")
    joblib.dump(overseer_model, OVERSEER_PATH)
    
    print("\n" + "="*70)
    print("관리 모델 최종 저장 완료")
    print(f" └─ 생성 파일: {OVERSEER_PATH}")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()