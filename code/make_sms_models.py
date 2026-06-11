import os
import sys
import io
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

# Kaggle 경로 및 환경 제어판
INPUT_DIR = "/kaggle/input/datasets/nockdu/for-sms/"
OUTPUT_DIR = "/kaggle/working/"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

TRAIN_DATA_PATH = os.path.join(INPUT_DIR, "smishing_balanced_12000.csv")

# 노이즈 사전 백업
noise_words = [
    '진짜', '근데', '너무', '많이', '우리', '그냥', '이제', '그거', '요즘', '그러니까', 
    '키키', 'ㅠㅠ', 'ㅋㅋ', '나도', '나는', '그건', '그래서', '그렇게', '같이', '무슨', 
    '그게', '보고', '한번', '거지', '사람', '어떻게', '지금', '어디'
]

# SMS 특화 경량 전처리 엔진
def preprocess_text_pure(text):
    # URL 마스킹 유지
    text = re.sub(r'http[s]?://\S+', '<URL>', str(text))
    text = text.replace('\n', '').strip()
    return text

# 훈련용 데이터 로드
print("SMS 훈련 전용 데이터셋 로드 및 전처리 시작...")
train_df = pd.read_csv(TRAIN_DATA_PATH)
train_df['content'] = train_df['content'].apply(preprocess_text_pure)

y_train = train_df['label'].values

# TF-IDF 벡터라이저 빌드
print("\n훈련 문맥 기반 어휘 사전 구축 중...")
vectorizer = TfidfVectorizer(
    max_features=5000,      # 가장 변별력 높은 상위 5천 개 단어 오토 추출
    stop_words=noise_words,
    ngram_range=(1, 2)      # 단어 단품 및 핵심 연속 어휘 패턴 포착
)

# 훈련 텍스트 데이터의 고유 맥락 학습
X_train = vectorizer.fit_transform(train_df['content'])
print(f"어휘 사전 차원 수 = {X_train.shape[1]}개")

# 8대 매치 통합 스크립트와의 연동을 위해 공용 벡터라이저 1회 저장
joblib.dump(vectorizer, os.path.join(OUTPUT_DIR, "randomforest_sms_without500_tfidf_vectorizer.pkl"))
joblib.dump(vectorizer, os.path.join(OUTPUT_DIR, "svm_sms_without500_tfidf_vectorizer.pkl"))
joblib.dump(vectorizer, os.path.join(OUTPUT_DIR, "naivebayes_sms_without500_tfidf_vectorizer.pkl"))
joblib.dump(vectorizer, os.path.join(OUTPUT_DIR, "logisticregression_sms_without500_tfidf_vectorizer.pkl"))

# 머신러닝 4개 모델 훈련 및 즉시 저장
print("\n4개 모델 훈련 시작...")

# Random Forest
print("[1/4] Random Forest 트레이닝 중...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
joblib.dump(rf_model, os.path.join(OUTPUT_DIR, "randomforest_sms_without500_phishing_model.pkl"))

# SVM
print("[2/4] SVM 트레이닝 중...")
svm_model = SVC(kernel='linear', probability=True, max_iter=10000, random_state=42)
svm_model.fit(X_train, y_train)
joblib.dump(svm_model, os.path.join(OUTPUT_DIR, "svm_sms_without500_phishing_model.pkl"))

# Naive Bayes
print("[3/4] Naive Bayes 트레이닝 중...")
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
joblib.dump(nb_model, os.path.join(OUTPUT_DIR, "naivebayes_sms_without500_phishing_model.pkl"))

# Logistic Regression
print("[4/4] Logistic Regression 트레이닝 중...")
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train, y_train)
joblib.dump(lr_model, os.path.join(OUTPUT_DIR, "logisticregression_sms_without500_phishing_model.pkl"))

# 최종 출력 확인
print("\n" + "="*60)
print("[4개 모델 트레이닝 완료] 정상 저장되었습니다.")
print(f"Kaggle Output 폴더 목록:")
print(os.listdir(OUTPUT_DIR))
print("="*60 + "\n")