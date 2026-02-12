# 基于XGBoost的房价预测分析
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 加载房价数据，参数：file_path-Excel文件路径，返回：DataFrame-房价数据
def load_data(file_path):
    print("1. 数据加载")
    
    df = pd.read_excel(file_path)
    print(f"数据加载成功！")
    print(f"数据形状: {df.shape}")
    print(f"\n列名: {df.columns.tolist()}")
    
    return df

# 探索性数据分析，参数：df-房价数据DataFrame
def exploratory_data_analysis(df):
    print("\n" + "-" * 60)
    print("2. 探索性数据分析")
    
    # 基本统计信息
    print("\n2.1 基本统计信息")
    print(df.describe())
    
    # 数据类型
    print("\n2.2 数据类型")
    print(df.dtypes)
    
    # 缺失值检查
    print("\n2.3 缺失值统计")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "无缺失值")
    
    # 目标变量分布
    print("\n2.4 目标变量（总价）分布")
    print(f"均值: {df['总价'].mean():.2f}")
    print(f"中位数: {df['总价'].median():.2f}")
    print(f"标准差: {df['总价'].std():.2f}")
    print(f"最小值: {df['总价'].min():.2f}")
    print(f"最大值: {df['总价'].max():.2f}")


# 数据预处理：特征编码和标准化，参数：df-原始数据DataFrame，返回：X-处理后的特征，y-目标变量，label_encoders-标签编码器字典，scaler-标准化器，feature_columns-特征列名，numeric_features-数值特征，categorical_features-类别特征
def preprocess_data(df):
    print("\n" + "-" * 60)
    print("3. 数据预处理")
    
    # 分离特征和目标变量
    # 预测目标：总价（万元）
    y = df['总价'].values
    
    # 选择特征（排除总价和单价，因为单价与总价高度相关）
    feature_columns = ['建筑面积', '套内面积', '得房率', '户型', '朝向', 
                       '楼层', '总楼层', '房龄', '装修情况', '地段', 
                       '学区等级', '距地铁距离']
    X_df = df[feature_columns].copy()
    
    print(f"\n选择的特征: {feature_columns}")
    print(f"特征数量: {len(feature_columns)}")
    
    # 识别数值型和类别型特征
    numeric_features = ['建筑面积', '套内面积', '得房率', '楼层', '总楼层', '房龄', '距地铁距离']
    categorical_features = ['户型', '朝向', '装修情况', '地段', '学区等级']
    
    # 对类别型特征进行标签编码
    label_encoders = {}
    for col in categorical_features:
        le = LabelEncoder()
        X_df[col] = le.fit_transform(X_df[col].astype(str))
        label_encoders[col] = le
        print(f"\n特征 '{col}' 编码映射:")
        for i, class_name in enumerate(le.classes_):
            print(f"  {class_name} -> {i}")
    
    # 标准化数值特征
    scaler = StandardScaler()
    X_df[numeric_features] = scaler.fit_transform(X_df[numeric_features])
    
    X = X_df.values
    
    print(f"\n预处理完成！")
    print(f"特征矩阵形状: {X.shape}")
    print(f"目标变量形状: {y.shape}")
    
    return X, y, label_encoders, scaler, feature_columns, numeric_features, categorical_features

# 训练XGBoost模型，参数：X-特征矩阵，y-目标变量，返回：model-训练好的模型，X_test-测试集特征，y_test-测试集目标，y_pred-预测结果，X_train-训练集特征，y_train-训练集目标
def train_model(X, y):
    print("\n" + "-" * 60)
    print("4. 模型训练")  
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")
    
    # 创建XGBoost回归模型
    model = xgb.XGBRegressor(
        n_estimators=100,        # 树的数量
        max_depth=6,             # 树的最大深度
        learning_rate=0.1,       # 学习率
        subsample=0.8,           # 子采样比例
        colsample_bytree=0.8,    # 列采样比例
        random_state=42,         # 随机种子
        objective='reg:squarederror'  # 回归目标函数
    )
    
    print("\n开始训练XGBoost模型...")
    model.fit(X_train, y_train)
    print("模型训练完成！")
    
    # 预测
    y_pred = model.predict(X_test)
    
    return model, X_test, y_test, y_pred, X_train, y_train

# 模型评估，参数：y_test-真实值，y_pred-预测值，model-训练好的模型，X-特征矩阵，y-目标变量，返回：mse-均方误差，rmse-均方根误差，mae-平均绝对误差，r2-R²分数
def evaluate_model(y_test, y_pred, model, X, y):
    print("\n" + "-" * 60)
    print("5. 模型评估")
      
    # 计算评估指标
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n5.1 回归指标")
    print(f"均方误差 (MSE): {mse:.4f}")
    print(f"均方根误差 (RMSE): {rmse:.4f}")
    print(f"平均绝对误差 (MAE): {mae:.4f}")
    print(f"R² 分数: {r2:.4f}")
    
    # 交叉验证
    print(f"\n5.2 交叉验证 (5折)")
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
    print(f"R² 分数: {cv_scores}")
    print(f"平均 R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return mse, rmse, mae, r2

# 可视化分析结果，参数：y_test-真实值，y_pred-预测值，model-训练好的模型，feature_columns-特征名称列表，df-原始数据
def plot_results(y_test, y_pred, model, feature_columns, df):
    print("\n" + "-" * 60)
    print("6. 可视化分析")
      
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 预测值 vs 真实值散点图
    ax1 = axes[0, 0]
    ax1.scatter(y_test, y_pred, alpha=0.5, edgecolors='none')
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             'r--', lw=2, label='理想预测线')
    ax1.set_xlabel('真实房价 (万元)', fontsize=11)
    ax1.set_ylabel('预测房价 (万元)', fontsize=11)
    ax1.set_title('预测值 vs 真实值', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 残差分布图
    ax2 = axes[0, 1]
    residuals = y_test - y_pred
    ax2.hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax2.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax2.set_xlabel('残差 (万元)', fontsize=11)
    ax2.set_ylabel('频数', fontsize=11)
    ax2.set_title('残差分布', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. 特征重要性
    ax3 = axes[1, 0]
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1]
    
    ax3.barh(range(len(feature_columns)), importance[indices], color='forestgreen', alpha=0.8)
    ax3.set_yticks(range(len(feature_columns)))
    ax3.set_yticklabels([feature_columns[i] for i in indices])
    ax3.set_xlabel('重要性得分', fontsize=11)
    ax3.set_title('特征重要性排序', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='x')
    
    # 4. 房价分布
    ax4 = axes[1, 1]
    ax4.hist(df['总价'], bins=50, edgecolor='black', alpha=0.7, color='coral')
    ax4.axvline(df['总价'].mean(), color='blue', linestyle='--', 
                linewidth=2, label=f'均值: {df["总价"].mean():.2f}')
    ax4.axvline(df['总价'].median(), color='green', linestyle='--', 
                linewidth=2, label=f'中位数: {df["总价"].median():.2f}')
    ax4.set_xlabel('房价 (万元)', fontsize=11)
    ax4.set_ylabel('频数', fontsize=11)
    ax4.set_title('房价分布', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('house_price_analysis.png', dpi=150, bbox_inches='tight')
    print("\n可视化结果已保存至: house_price_analysis.png")
    plt.show()

# 特征重要性详细分析，参数：model-训练好的模型，feature_columns-特征名称列表
def feature_importance_analysis(model, feature_columns):
    print("\n" + "-" * 60)              
    print("7. 特征重要性详细分析")    
    
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1]
    
    print("\n特征重要性排名:")
    print("-" * 40)
    for i, idx in enumerate(indices):
        print(f"{i+1:2d}. {feature_columns[idx]:12s} : {importance[idx]:.4f}")

# 超参数调优（可选功能），参数：X_train-训练集特征，y_train-训练集目标，返回：best_model-最优模型
def hyperparameter_tuning(X_train, y_train):
    print("\n" + "-" * 60)
    print("8. 超参数调优 (Grid Search)")
     
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.05, 0.1, 0.2],
        'subsample': [0.8, 1.0]
    }
    
    print(f"\n参数网格: {param_grid}")
    print("正在搜索最优参数...")
    
    xgb_model = xgb.XGBRegressor(random_state=42, objective='reg:squarederror')
    grid_search = GridSearchCV(
        xgb_model, param_grid, 
        cv=3, scoring='r2', 
        n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"\n最优参数: {grid_search.best_params_}")
    print(f"最优R²分数: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_

# 对单个样本进行预测，参数：model-训练好的模型，sample_data-样本数据字典，label_encoders-标签编码器，scaler-标准化器，numeric_features-数值特征列表，categorical_features-类别特征列表，返回：prediction-预测结果
def predict_sample(model, sample_data, label_encoders, scaler, 
                   numeric_features, categorical_features):
    # 编码类别特征
    for col in categorical_features:
        if col in sample_data:
            le = label_encoders[col]
            if sample_data[col] in le.classes_:
                sample_data[col] = le.transform([sample_data[col]])[0]
            else:
                sample_data[col] = 0  # 未知类别设为0
    
    # 构建特征向量
    features = []
    for col in ['建筑面积', '套内面积', '得房率', '户型', '朝向', 
                '楼层', '总楼层', '房龄', '装修情况', '地段', 
                '学区等级', '距地铁距离']:
        features.append(sample_data.get(col, 0))
    
    features = np.array(features).reshape(1, -1)
    
    # 标准化数值特征
    numeric_indices = [0, 1, 2, 5, 6, 7, 11]  # 数值特征的索引
    features[0, numeric_indices] = scaler.transform(features[0, numeric_indices].reshape(1, -1))[0]
    
    prediction = model.predict(features)[0]
    
    return prediction


# ==================== Streamlit应用接口 ====================

# 全局变量，用于缓存模型和预处理器
_model = None
_label_encoders = None
_scaler = None
_numeric_features = None
_categorical_features = None

def init_model():
    """初始化模型（供Streamlit调用）"""
    global _model, _label_encoders, _scaler, _numeric_features, _categorical_features
    
    if _model is not None:
        return _model, _label_encoders, _scaler
    
    # 加载数据
    df = load_data('house_price.xlsx')
    
    # 数据预处理
    X, y, _label_encoders, _scaler, feature_columns, _numeric_features, _categorical_features = \
        preprocess_data(df)
    
    # 训练模型
    _model, X_test, y_test, y_pred, X_train, y_train = train_model(X, y)
    
    return _model, _label_encoders, _scaler


def predict_house_price(house_data):
    """
    预测房价（供Streamlit调用）
    
    参数:
        house_data: dict, 包含房屋信息的字典
        
    返回:
        float: 预测的房价（万元）
    """
    global _model, _label_encoders, _scaler, _numeric_features, _categorical_features
    
    # 确保模型已初始化
    if _model is None:
        init_model()
    
    # 使用predict_sample进行预测
    predicted_price = predict_sample(
        _model, house_data, _label_encoders, _scaler,
        _numeric_features, _categorical_features
    )
    
    return predicted_price

# 主函数：执行完整的房价预测流程
def main():
    print("\n" + "-" * 60)
    print("       XGBoost 房价预测分析系统")
      
    # 1. 加载数据
    file_path = 'house_price.xlsx'
    df = load_data(file_path)
    
    # 2. 探索性数据分析
    exploratory_data_analysis(df)
    
    # 3. 数据预处理
    X, y, label_encoders, scaler, feature_columns, numeric_features, categorical_features = \
        preprocess_data(df)
    
    # 4. 训练模型
    model, X_test, y_test, y_pred, X_train, y_train = train_model(X, y)
    
    # 5. 模型评估
    evaluate_model(y_test, y_pred, model, X, y)
    
    # 6. 可视化结果
    plot_results(y_test, y_pred, model, feature_columns, df)
    
    # 7. 特征重要性分析
    feature_importance_analysis(model, feature_columns)
    
    # 8. 超参数调优（可选，取消注释以启用）
    # best_model = hyperparameter_tuning(X_train, y_train)
    
    # 9. 示例预测
    print("\n" + "-" * 60)
    print("9. 示例预测")  
    
    sample_house = {
        '建筑面积': 120.0,
        '套内面积': 100.0,
        '得房率': 0.83,
        '户型': '3室2厅',
        '朝向': '南北',
        '楼层': 10,
        '总楼层': 20,
        '房龄': 5,
        '装修情况': '精装',
        '地段': '商圈附近',
        '学区等级': '重点学区',
        '距地铁距离': 500
    }
    
    print("\n示例房源信息:")
    for key, value in sample_house.items():
        print(f"  {key}: {value}")
    
    predicted_price = predict_sample(
        model, sample_house, label_encoders, scaler,
        numeric_features, categorical_features
    )
    
    print(f"\n预测房价: {predicted_price:.2f} 万元")
    
    print("\n" + "-" * 60)
    print("       分析完成！")

if __name__ == "__main__":
    main()
