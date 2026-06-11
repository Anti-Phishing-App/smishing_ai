# smishing_ai (SMS 백업)

스미싱(SMS) 데이터셋, 학습, 평가 기록용 레포.

## 파일 구조
```
smishing_ai  
├─code  
│      make_sms_models.py  
│      make_xgboost.py  
│      model_test.py  
│      weight_test.py  
│  
├─datasets  
│      combined_sms.csv  
│      smishing_balanced_12000.csv  
│  
├─models  
│      logisticregression_sms_phishing_model.pkl  
│      naivebayes_sms_phishing_model.pkl  
│      randomforest_sms_phishing_model.pkl  
│      sms_tfidf_vectorizer.pkl  
│      svm_sms_phishing_model.pkl  
│      xgboost_overseer_sms.joblib  
│  
└─test_results  
        1. Random Forest.PNG  
        2. SVM.PNG  
        3. Naive Bayes.PNG  
        4. Logistic Regression.PNG  
        5. Vote.PNG  
        6. Overseer.PNG  
        weight.png
```

## 파일 설명
make_sms_models.py: 머신러닝 4개 모델 학습 코드  
make_xgboost.py: 관리 모델 학습 코드  
model_test.py: 머신러닝 4개 모델 및 앙상블 평가 코드  
weight_test.py: 관리 모델 방식 임계치 테스트 코드  
  
combined_sms.csv: 테스트 데이터셋  
smishing_balanced_12000.csv: 훈련 데이터셋  

logisticregression_sms_phishing_model.pkl: Logistic Regression  
naivebayes_sms_phishing_model.pkl: Naive Bayes  
randomforest_sms_phishing_model.pkl: Random Forest  
sms_tfidf_vectorizer.pkl: 머신러닝 모델 공용 벡터라이저  
svm_sms_phishing_model.pkl: SVM  
xgboost_overseer_sms.joblib: XGBoost(관리 모델)  
  
Random Forest.PNG: Random Forest 평가 지표  
SVM.PNG: SVM 평가 지표  
Naive Bayes.PNG: Naive Bayes 평가 지표  
Logistic Regression.PNG: Logistic Regression 평가 지표  
Vote.PNG: 동률 피싱 방식 평가 지표  
Overseer.PNG: 관리 모델 방식 평가 지표  
weight.png: 임계치 평가 지표  
