import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.neighbors import NearestNeighbors

# --- 1. 生成模拟数据 (带混杂变量) ---
np.random.seed(123)
N = 1000

# 'ParentingStyle' (0-10, 越高越好) 是一个混杂变量
# 它既影响是否接受 'LawEdu'，也影响 'SchoolDiscipline'
data = pd.DataFrame()
data['ParentingStyle'] = np.random.uniform(0, 10, N)

# 1a. 'ParentingStyle' 影响 'LawEdu' (处理变量 T)
# (教养越好，越可能接受 LawEdu)
prob_law_edu = 1 / (1 + np.exp(-(data['ParentingStyle'] - 5)))
data['LawEdu'] = np.random.binomial(1, prob_law_edu, N)

# 1b. 'ParentingStyle' 和 'LawEdu' 共同影响 'SchoolDiscipline' (结果 Y)
# (LawEdu 有 -1.0 的真实保护效应)
true_effect = -1.0
data['SchoolDiscipline_score'] = 5 - 0.5 * data['ParentingStyle'] + true_effect * data['LawEdu'] + np.random.normal(0, 2, N)

print(f"--- 寻找 'LawEdu=high' 的因果效应 ---")
print(f"混杂变量 'ParentingStyle' 已被引入。\n")

# --- 2. 朴素的（错误的）比较 ---
naive_comparison = data.groupby('LawEdu')['SchoolDiscipline_score'].mean()
print(f"--- 朴素的均值比较 (错误) ---")
print(naive_comparison)
print(f"估计的效应 (T=1 vs T=0): {naive_comparison[1] - naive_comparison[0]:.3f}")
print("(这个结果是错误的，因为它混杂了 'ParentingStyle' 的影响)\n")

# --- 3. 步骤A: 计算倾向得分 (Propensity Score) ---
# 使用 Logistic 回归预测 *接受干预的概率*
X = sm.add_constant(data[['ParentingStyle']])
T = data['LawEdu']
propensity_model = sm.Logit(T, X).fit(disp=0)
data['PropensityScore'] = propensity_model.predict(X)

# --- 4. 步骤B: 1对1 最近邻匹配 ---
T1 = data[data['LawEdu'] == 1]  # 处理组
T0 = data[data['LawEdu'] == 0]  # 控制组

# 在控制组 (T0) 中为处理组 (T1) 的每个样本寻找倾向得分最近的邻居
nbrs = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(T0[['PropensityScore']])
distances, indices = nbrs.kneighbors(T1[['PropensityScore']])

# 获取匹配的控制组样本
matched_control = T0.iloc[indices.flatten()]

# --- 5. 步骤C: 计算匹配后的因果效应 (ATE) ---
print(f"--- PSM 匹配后的均值比较 (更准确) ---")
ate = (T1['SchoolDiscipline_score'].values - matched_control['SchoolDiscipline_score'].values).mean()
print(f"匹配样本的平均处理效应 (ATE): {ate:.3f}")
print(f"(真实的效应被设定为 {true_effect})")

print("\n--- 结论 ---")
print("PSM 得到的结果 ({ate:.3f}) 远比朴素比较更接近真实效应 ({true_effect})。")
print("这是一个强大的因果推断工具，可以和你 BN 的 'do(LawEdu=high)' 结果进行对比。")
