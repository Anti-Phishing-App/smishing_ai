import os
import io
import sys
import re
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score

# mecab-kor 라이브러리 로드
import MeCab
mecab = MeCab.Tagger()

# Kaggle 전용 경로 제어판
INPUT_DIR = "/kaggle/input/datasets/nockdu/my-models-v3"
EVAL_DATA_PATH = os.path.join(INPUT_DIR, "combined_sms.csv")
TEXT_COLUMN = "text"
OVERSEER_MODEL_PATH = os.path.join(INPUT_DIR, "xgboost_overseer_sms.joblib")

VOTE = {
    "RF": "randomforest_sms_without500",
    "SVM": "svm_sms_without500",
    "NB": "naivebayes_sms_without500",
    "LR": "logisticregression_sms_without500"
}

# 메카브 문장 성분 계측기
def analyze_sentence_features_fast(text_str):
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

def evaluate_overseer_text_only(y_true, probs, threshold):
    # 임계치 커트라인 동적 적용
    preds = np.where(probs >= threshold, 1, 0)
    acc = accuracy_score(y_true, preds)
    
    # 혼동 행렬 텍스트 파싱 및 수치 획득
    cm = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = cm.ravel()
    
    # 보안 핵심 지표 역산 (FPR, TPR)
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # 진짜 피싱 탐지율
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # 정상 문자 오탐율
    
    # AUC 계산
    fpr_arr, tpr_arr, _ = roc_curve(y_true, probs)
    roc_auc = auc(fpr_arr, tpr_arr)
    
    # 출력 양식
    print(f"\n[임계치 세팅 : {threshold:.2f}] 검증 보고서")
    print("-" * 60)
    print(f"모델 정확도 (Accuracy) : {acc:.4f} ({acc*100:.2f}%)")
    print(f"피싱 탐지율 (TPR)      : {tpr:.4f} ({tpr*100:.2f}%)")
    print(f"정상 오탐율 (FPR)      : {fpr:.4f} ({fpr*100:.2f}%)")
    print(f"잠재 변별력 (AUC)      : {roc_auc:.4f}")
    print("\n [텍스트 정제 혼동 행렬 (Confusion Matrix)]")
    print(f"   - 진짜 정상 맞춘 개수 (TN) : {tn:,}건")
    print(f"   - 정상을 피싱으로 오탐 (FP) : {fp:,}건")
    print(f"   - 피싱 사기 놓친 개수  (FN) : {fn:,}건")
    print(f"   - 진짜 피싱 체포 개수  (TP) : {tp:,}건")
    print("=" * 60)

def main():
    print("데이터 세트 로드 및 기본 확률 빌드 중...")
    df_eval = pd.read_csv(EVAL_DATA_PATH)
    y_true = df_eval['label'].values
    texts_list = df_eval[TEXT_COLUMN].astype(str).tolist()
    
    all_probs = {}

    for nick, prefix in VOTE.items():
        model_file = f"{prefix}_phishing_model.pkl"
        vec_file = f"{prefix}_tfidf_vectorizer.pkl"
        model = joblib.load(os.path.join(INPUT_DIR, model_file))
        vec = joblib.load(os.path.join(INPUT_DIR, vec_file))
        all_probs[nick] = model.predict_proba(vec.transform(texts_list))[:, 1]

    # 관리 모델 로드 및 연산
    overseer_model = joblib.load(OVERSEER_MODEL_PATH)
    X_features = np.array([analyze_sentence_features_fast(t) for t in texts_list])
    pred_weights = overseer_model.predict(X_features)
    
    vote_matrix = np.column_stack([all_probs["RF"], all_probs["SVM"], all_probs["NB"], all_probs["LR"]])
    overseer_probs = np.sum(vote_matrix * pred_weights, axis=1)
    
    print("초기 확률 매트릭스 조립 완료.")
    print("=" * 60)
    print("원하시는 임계치를 하단 함수에 넣어 돌려보세요")
    print("=" * 60)
    
    # 원하는 스펙트럼 수치를 리스트에 집어넣으면 한 번에 대조 출력
    test_thresholds = [0.50, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05]
    
    for th in test_thresholds:
        evaluate_overseer_text_only(y_true, overseer_probs, th)

if __name__ == "__main__":
    main()