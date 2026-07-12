"""SKILL #2 -- 模型与训练(「用什么模型 / 怎么训练」)。
在(已被 feature_engineer 处理过的)训练数据上拟合一个模型,给训练集和测试集都输出概率。

模型选择(见课上 🔬 实验, 在竞技train上5折CV):
  单模型:logreg L2=0.860(C扫到10/100饱和,调C无用);MLP/SVM略低。
  集成:soft投票(lr+mlp+svm)=0.880 ± 0.019 <- 最高且std最小。
  小数据(200样本)方差大,三个异质模型软投票把方差压下来 -> 比单模型更稳更高。
  (非线性已编码进特征->单logreg就强;集成再压一层方差。复杂度放特征里+集成降方差,不堆单模型复杂度。)
lr/mlp/svm 对尺度敏感 -> 各自套 StandardScaler(只从train算统计量,固定套用到test)。
返回正例概率交由 calibrate 切阈值。真实泛化以竞技榜(未见数据)为准(接 lab-04 pass^k)。"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def train_predict(train_X, train_y, test_X):
    Xtr = np.asarray(train_X, float)
    y = np.asarray(train_y, int)
    Xte = np.asarray(test_X, float)

    # 三个异质模型各自带标准化(只从train fit),soft投票降方差。
    m = VotingClassifier([
        ("lr", make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))),
        ("mlp", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=42))),
        ("svm", make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", probability=True, random_state=42))),
    ], voting="soft")
    m.fit(Xtr, y)
    return {
        "train": [float(v) for v in m.predict_proba(Xtr)[:, 1]],
        "test": [float(v) for v in m.predict_proba(Xte)[:, 1]],
    }
