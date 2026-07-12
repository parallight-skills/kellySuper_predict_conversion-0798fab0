"""SKILL #1 —— 特征工程(「如何处理数据」)。
把原始 6 个特征变换成「更可学」的特征。

⚠️ 现在是身份变换(原样返回、啥也没做)——这就是为什么 raw 流水线只有约 0.55(≈瞎猜):
这道题的信号几乎全藏在**特征的交互**里(x_i·x_j)和**非线性**里(x_i²),纯线性模型抓不到。

指挥你的 agent 把它改成真特征工程:加上两两交互项 x_i*x_j、平方项 x_i**2,
让藏起来的非线性信号变得「线性可分」。这是本题**价值最高的一件 skill**。
约束:只看特征本身做变换,绝不读 ml/_truth/。"""

def _add_interactions(X):
    # 只用 train 数据做相关性实验筛出的特征(见课上 🔬 实验):
    #   交互项(两两乘积):
    #     sessions(0) x tickets(1)      r=+0.472(最强)
    #     explored(2) x depth(3)        r=+0.325(次强)
    #     tickets(1) x depth(3)         r=+0.138(中等)
    #     explored(2) x referrals(5)    r=-0.112(中等)
    #   平方项(非线性变换 -- 这是关键教训):
    #     idle_days(4)^2  r=-0.469  <-- idle_days 线性 r=0.024(零),平方后暴强
    #     说明闲置天数对转化的影响是"加速"非线性,原始列完全藏住,平方项才暴露
    # 三三交互实验证明无增量(最高 r=0.095),不加;其他平方项 |r|<0.07,不加。
    out = []
    for row in X:
        r = list(row)
        r.append(row[0] * row[1])   # sessions x tickets
        r.append(row[2] * row[3])   # explored x depth
        r.append(row[4] ** 2)       # idle_days^2 (非线性大信号)
        r.append(row[1] * row[3])   # tickets x depth
        r.append(row[2] * row[5])   # explored x referrals
        out.append(r)
    return out


def engineer(X, fit_X=None):
    # 尺度诊断实验发现交互项 std(0.30~0.34) 比原始列(0.54~0.59) 小,
    # 但 train_model.py 第13-15行已经自己做了「只从train算mu/sd、固定套用到test」的标准化——
    # 尺度问题已被下游 skill 处理,这里不用重复做(职责边界清楚,避免两件 skill 打架)。
    return _add_interactions(X)
