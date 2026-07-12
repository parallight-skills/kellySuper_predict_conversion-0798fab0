# kellySuper_predict_conversion-0798fab0
预测试用用户是否转化为付费(trial-to-paid conversion)的ML流水线skill。三件可组合可单独交易的零件:特征工程(交互项+平方项非线性变换)、集成模型(logistic/MLP/SVM软投票)、阈值校准。经MCP暴露engineer_features(单件)和predict_conversion(组合)。竞技验证accuracy 0.875。
