# !pip install python-mecab-kor

import os
import io
import sys
import re
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score

# mecab-kor 라이브러리 로드
import MeCab
mecab = MeCab.Tagger()

# 주피터 노트북 기본 스타일 및 폰트 에러 방지
plt.rcdefaults()

# Kaggle 전용 경로 제어판
# ============================================================
INPUT_DIR = "/kaggle/input/datasets/nockdu/my-models-v3"
OUTPUT_DIR = "/kaggle/working/output/"
if not os.path.exists(OUTPUT_DIR): 
    os.makedirs(OUTPUT_DIR)

# 테스트셋
EVAL_DATA_PATH = os.path.join(INPUT_DIR, "combined_sms.csv")
TEXT_COLUMN = "text"

# 관리 모델 경로 (XGBoost)
OVERSEER_MODEL_PATH = os.path.join(INPUT_DIR, "xgboost_overseer_sms.joblib")

VOTE = {
    "RF": "randomforest_sms_without500",
    "SVM": "svm_sms_without500",
    "NB": "naivebayes_sms_without500",
    "LR": "logisticregression_sms_without500"
}

# [최종 시각화 스펙트럼]
COLOR_MAP = {
    "RF": {"cm": "Greens", "roc": "darkgreen"},
    "SVM": {"cm": "Greens", "roc": "darkgreen"},
    "NB": {"cm": "Greens", "roc": "darkgreen"},
    "LR": {"cm": "Greens", "roc": "darkgreen"},
    "Vote": {"cm": "Purples", "roc": "darkmagenta"},
    "Overseer": {"cm": "Purples", "roc": "darkmagenta"}
}

# 메카브 문장 성분 계측기
def analyze_sentence_features_fast(text_str):
    total_len = len(text_str)
    eng_cnt = len(re.sub(r'[^a-zA-Z]', '', text_str))
    num_cnt = len(re.sub(r'[^0-9]', '', text_str))
    special_cnt = len(re.sub(r'[a-zA-Z0-9가-힣\s]', '', text_str))
    
    # mecab-python3 전용 정밀 품사 파싱 구동
    noun_cnt, josa_cnt, verb_cnt, adv_cnt = 0, 0, 0, 0
    
    # 문장을 노드 단위로 쪼개서 스캔
    node = mecab.parseToNode(text_str)
    while node:
        # 단어와 품사 태그 추출
        surface = node.surface
        feature = node.feature.split(',')
        tag = feature[0]  # 품사 태그 (예: NNG, JKS 등)
        
        if surface:  # 공백이 아닌 실질 단어인 경우만 카운팅
            if tag.startswith('N'):   # 체언 (명사, 대명사, 수사)
                noun_cnt += 1
            elif tag.startswith('J'): # 관계언 (조사)
                josa_cnt += 1
            elif tag.startswith('V'): # 용언 (동사, 형용사)
                verb_cnt += 1
            elif tag.startswith('M'): # 수식언 (부사, 관형사)
                adv_cnt += 1
                
        node = node.next  # 다음 단어로 이동
        
    return [total_len, eng_cnt, num_cnt, special_cnt, noun_cnt, josa_cnt, verb_cnt, adv_cnt]

def evaluate_and_save_artifacts(name, y_true, probs):
    preds = np.where(probs >= 0.5, 1, 0) # 임계치 수정할 거면 여기
    acc = accuracy_score(y_true, preds)
    
    # 정확도 및 상세 보고서
    print("\n" + "="*50)
    print(f"{name} SMS 최종 모델 정확도 (Accuracy): {acc:.4f}")
    print("="*50)
    print("\n[상세 성능 보고서 (Detailed Performance Report)]")
    print(classification_report(y_true, preds, target_names=['Normal', 'Phishing']))
    
    # 지정 스펙트럼 배정
    cm_color = COLOR_MAP[name]["cm"]
    roc_color = COLOR_MAP[name]["roc"]
    
    # Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_true, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cm_color, xticklabels=['Normal', 'Phishing'], yticklabels=['Normal', 'Phishing'])
    plt.title(f'{name} SMS Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{name.lower()}_sms_confusion_matrix.png"))
    plt.close()

    # ROC Curve
    plt.figure(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=roc_color, lw=2, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.title(f'{name} SMS ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{name.lower()}_sms_performance_plot.png"))
    plt.close()


def main():
    print("테스트 시작...")
    df_eval = pd.read_csv(EVAL_DATA_PATH)
    y_true = df_eval['label'].values
    texts_list = df_eval[TEXT_COLUMN].astype(str).tolist()
    
    all_probs = {}

    # [그룹 1] 머신러닝 4개 모델 단독 채점
    print("\n머신러닝 4개 모델 실시간 로드 및 추론 가동...")
    for nick, prefix in VOTE.items():
        model_file = f"{prefix}_phishing_model.pkl"
        vec_file = f"{prefix}_tfidf_vectorizer.pkl"
        
        model = joblib.load(os.path.join(INPUT_DIR, model_file))
        vec = joblib.load(os.path.join(INPUT_DIR, vec_file))
        
        # 12,000개 문장 스캔 확률 수집
        all_probs[nick] = model.predict_proba(vec.transform(texts_list))[:, 1]
        evaluate_and_save_artifacts(nick, y_true, all_probs[nick])

    # [그룹 2] 융합 전술 1: 4개 모델 단순 투표 (동률 시 피싱)
    print("\n융합 전술 1: 4개 모델 단순 투표 연산 및 채점...")
    all_probs["Vote"] = (all_probs["RF"] + all_probs["SVM"] + all_probs["NB"] + all_probs["LR"]) / 4.0
    evaluate_and_save_artifacts("Vote", y_true, all_probs["Vote"])

    # [그룹 2] 융합 전술 2: 관리 모델(XGBoost) 가중치 제어 앙상블
    print("\n4. 융합 전술 2: 가중치 제어 실시간 연산 및 채점...")
    overseer_model = joblib.load(OVERSEER_MODEL_PATH)
    
    # 8대 품사 성분 행렬 생성
    print("12,000개 검증셋 문장 성분 메카브 실시간 계측 가동 중...")
    X_features = np.array([analyze_sentence_features_fast(t) for t in texts_list])
    pred_weights = overseer_model.predict(X_features)
    
    # 4개 모델 실시간 확률 어레이 병렬 빌드 후 최종 가중치 보정
    vote = np.column_stack([all_probs["RF"], all_probs["SVM"], all_probs["NB"], all_probs["LR"]])
    all_probs["Overseer"] = np.sum(vote * pred_weights, axis=1)
    evaluate_and_save_artifacts("Overseer", y_true, all_probs["Overseer"])

    print("\n" + "="*70)
    print("테스트 완료")
    print(f"저장 폴더: {OUTPUT_DIR}")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()