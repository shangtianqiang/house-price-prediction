"""基于 XGBoost 的房价预测：数据处理、训练、评估与预测接口。

数据集里的总价被截断在 [100, 500] 万元（约 23% 的样本恰好是 100，约 5% 恰好是 500），
这些样本只说明"真实价格不高于 100 / 不低于 500"。因此模型使用支持删失数据的
AFT 目标函数（survival:aft），而不是把 100 / 500 当成真实成交价去拟合。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'house_price.xlsx'
FIGURE_PATH = BASE_DIR / 'house_price_analysis.png'

TARGET = '总价'
PRICE_MIN, PRICE_MAX = 100.0, 500.0  # 数据集中总价的截断边界（万元）

NUMERIC_FEATURES = ['建筑面积', '套内面积', '得房率', '楼层', '总楼层', '房龄', '距地铁距离']

# 有高低之分的类别按从低到高编码，顺序本身就是模型可用的信息
ORDINAL_CATEGORIES = {
    '装修情况': ['毛坯', '简装', '精装', '豪装'],
    '地段': ['远郊', '近郊', '普通城区', '商圈附近', '核心城区'],
    '学区等级': ['非学区', '普通学区', '重点学区'],
}
# 没有高低之分的类别做独热编码
NOMINAL_CATEGORIES = {
    '户型': ['1室1厅', '1室2厅', '2室1厅', '2室2厅', '3室1厅', '3室2厅', '4室1厅', '4室2厅', '5室2厅'],
    '朝向': ['东向', '南向', '西向', '北向', '东南', '东北', '西南', '西北', '南北通透'],
}
# 网页下拉框也从这里取选项，保证界面和训练数据的类别始终一致
CATEGORIES = {**NOMINAL_CATEGORIES, **ORDINAL_CATEGORIES}
RAW_FEATURES = NUMERIC_FEATURES + list(CATEGORIES)

# 训练数据的取值范围；树模型无法外推，超出范围的输入直接拒绝
NUMERIC_RANGES = {
    '建筑面积': (60.0, 200.0),
    '套内面积': (42.0, 180.0),
    '得房率': (0.70, 0.90),
    '楼层': (1, 33),
    '总楼层': (6, 33),
    '房龄': (0, 30),
    '距地铁距离': (0, 5000),
}

# 单调约束：其他条件相同时，面积更大、地段更好价格不应更低，房龄更老、离地铁更远不应更高
MONOTONE = {'建筑面积': 1, '套内面积': 1, '房龄': -1, '距地铁距离': -1,
            '装修情况': 1, '地段': 1, '学区等级': 1}

# 超参数由训练集上的 5 折交叉验证选出
PARAMS = {
    'objective': 'survival:aft',
    'aft_loss_distribution': 'normal',
    'aft_loss_distribution_scale': 0.15,
    'base_score': 200.0,
    'max_depth': 3,
    'eta': 0.03,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'seed': 42,
}
NUM_ROUNDS = 800
INTERVAL_COVERAGE = 0.90


def load_data(file_path=DATA_PATH):
    """读取数据，并检查必要的列、缺失值和未知类别。"""
    df = pd.read_excel(file_path)
    missing = [c for c in RAW_FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f'数据缺少必要的列: {missing}')
    if df[RAW_FEATURES + [TARGET]].isnull().any().any():
        raise ValueError('数据存在缺失值，请先处理')
    for col, allowed in CATEGORIES.items():
        unknown = set(df[col]) - set(allowed)
        if unknown:
            raise ValueError(f'"{col}" 出现未定义的类别: {sorted(unknown)}')
    return df


def build_features(df):
    """原始字段 -> 模型特征。训练和预测共用，避免两边处理不一致。"""
    X = df[NUMERIC_FEATURES].astype(float)
    X['楼层比'] = X['楼层'] / X['总楼层']
    for col, order in ORDINAL_CATEGORIES.items():
        X[col] = df[col].map({v: i for i, v in enumerate(order)}).astype(float)
    for col, values in NOMINAL_CATEGORIES.items():
        for v in values:
            X[f'{col}_{v}'] = (df[col] == v).astype(float)
    return X


def validate_house(house):
    """检查单套房屋的输入，返回问题列表（空列表表示通过）。"""
    missing = [c for c in RAW_FEATURES if c not in house]
    if missing:
        return [f'缺少字段: {"、".join(missing)}']
    errors = []
    for col, (low, high) in NUMERIC_RANGES.items():
        if not low <= house[col] <= high:
            errors.append(f'{col}应在 {low}～{high} 之间，当前为 {house[col]}')
    for col, allowed in CATEGORIES.items():
        if house[col] not in allowed:
            errors.append(f'{col}"{house[col]}"不在可选范围: {"、".join(allowed)}')
    if errors:
        return errors
    if house['楼层'] > house['总楼层']:
        errors.append(f'所在楼层（{house["楼层"]}）不能高于总楼层（{house["总楼层"]}）')
    if abs(house['套内面积'] / house['建筑面积'] - house['得房率']) > 0.01:
        errors.append('套内面积、建筑面积与得房率不一致')
    return errors


class HousePriceModel:
    """AFT 删失回归模型，附带由交叉验证残差校准的预测区间。"""

    def fit(self, df, calibrate=True):
        self.metrics_ = None
        if calibrate:
            self._calibrate(df)
        self.booster_ = self._train(df)
        return self

    @staticmethod
    def _train(df):
        y = df[TARGET].to_numpy(float)
        dtrain = xgb.DMatrix(build_features(df))
        dtrain.set_float_info('label_lower_bound', np.where(y <= PRICE_MIN, 1e-3, y))
        dtrain.set_float_info('label_upper_bound', np.where(y >= PRICE_MAX, np.inf, y))
        return xgb.train({**PARAMS, 'monotone_constraints': MONOTONE}, dtrain, NUM_ROUNDS)

    def _calibrate(self, df):
        """用折外预测估计误差水平和预测区间，避免用训练误差粉饰效果。"""
        y = df[TARGET].to_numpy(float)
        raw = np.empty(len(df))
        for fit_idx, val_idx in KFold(5, shuffle=True, random_state=42).split(df):
            booster = self._train(df.iloc[fit_idx])
            raw[val_idx] = booster.predict(xgb.DMatrix(build_features(df.iloc[val_idx])))
        self.metrics_ = evaluate(y, np.clip(raw, PRICE_MIN, PRICE_MAX))
        exact = (y > PRICE_MIN) & (y < PRICE_MAX)
        tail = (1 - INTERVAL_COVERAGE) / 2
        self.ratio_low_, self.ratio_high_ = np.quantile(y[exact] / raw[exact], [tail, 1 - tail])

    def predict_raw(self, df):
        """未截断的预测值，可能超出 [100, 500]。"""
        return self.booster_.predict(xgb.DMatrix(build_features(df)))

    def predict(self, df):
        return np.clip(self.predict_raw(df), PRICE_MIN, PRICE_MAX)

    def predict_interval(self, df):
        raw = self.predict_raw(df)
        return (np.clip(raw * self.ratio_low_, PRICE_MIN, PRICE_MAX),
                np.clip(raw * self.ratio_high_, PRICE_MIN, PRICE_MAX))


def evaluate(y_true, y_pred):
    """整体指标，以及剔除截断样本后的指标（后者更能反映真实误差）。"""
    exact = (y_true > PRICE_MIN) & (y_true < PRICE_MAX)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        'RMSE': float(root_mean_squared_error(y_true, y_pred)),
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'MAPE': float(ape.mean()),
        'R2': float(r2_score(y_true, y_pred)),
        'RMSE_未截断样本': float(root_mean_squared_error(y_true[exact], y_pred[exact])),
        'MAPE_未截断样本': float(ape[exact].mean()),
    }


# ==================== 网页调用接口 ====================

_model = None
_data = None


def _get_data():
    global _data
    if _data is None:
        _data = load_data()
    return _data


def init_model():
    """训练并缓存模型。"""
    global _model
    if _model is None:
        _model = HousePriceModel().fit(_get_data())
    return _model


def predict_with_interval(house_data):
    """返回 {'price', 'low', 'high', 'at_min', 'at_max'}，价格单位为万元。"""
    errors = validate_house(house_data)
    if errors:
        raise ValueError('；'.join(errors))
    model = init_model()
    row = pd.DataFrame([house_data])
    price = float(model.predict(row)[0])
    low, high = (float(v[0]) for v in model.predict_interval(row))
    return {'price': price, 'low': low, 'high': high,
            'at_min': price <= PRICE_MIN, 'at_max': price >= PRICE_MAX}


def predict_house_price(house_data):
    """预测单套房屋总价（万元）。输入不合法时抛出 ValueError。"""
    return predict_with_interval(house_data)['price']


# 价格构成里把同一件事的多个特征合并展示
FACTOR_GROUPS = {
    '面积': ['建筑面积', '套内面积', '得房率'],
    '楼层': ['楼层', '总楼层', '楼层比'],
}


def explain_price(house_data):
    """各因素相对典型房屋使价格上浮或下浮的比例。

    AFT 模型在对数价格上可加，所以各因素的倍数相乘恰好等于预测价（未截断）。
    返回 (典型房屋价格, Series[因素 -> 涨跌比例])，按影响大小排序。
    """
    X = build_features(pd.DataFrame([house_data]))
    contribs = init_model().booster_.predict(xgb.DMatrix(X), pred_contribs=True)[0]
    group_of = {f: name for name, fields in FACTOR_GROUPS.items() for f in fields}
    names = [group_of.get(c, c.split('_')[0]) for c in X.columns]
    effect = np.exp(pd.Series(contribs[:-1], index=names).groupby(level=0).sum()) - 1
    return float(np.exp(contribs[-1])), effect.sort_values(key=abs, ascending=False)


def similar_houses(house_data, n=5, match_area=True):
    """数据集中同地段、其他条件最接近的 n 套房屋；match_area=False 时不要求面积接近。"""
    df = _get_data()
    pool = df[df['地段'] == house_data['地段']]
    numeric = ['房龄', '距地铁距离'] + (['建筑面积'] if match_area else [])
    distance = sum((pool[c] - house_data[c]).abs() / df[c].std() for c in numeric)
    # 楼层看相对高度：同样是 10 层，在 11 层和 33 层的楼里位置完全不同
    height = df['楼层'] / df['总楼层']
    distance += (height[pool.index] - house_data['楼层'] / house_data['总楼层']).abs() / height.std()
    for c in ['装修情况', '学区等级']:
        rank = {v: i for i, v in enumerate(ORDINAL_CATEGORIES[c])}
        distance += (pool[c].map(rank).astype(float) - rank[house_data[c]]).abs() * 0.5
    distance += (pool['朝向'] != house_data['朝向']) * 0.5
    return pool.loc[distance.nsmallest(n).index]


def prices_in_location(location):
    """数据集中同地段全部房屋的总价。"""
    df = _get_data()
    return df.loc[df['地段'] == location, TARGET].to_numpy(float)


def predict_many(houses):
    """批量预测，返回 (未截断的估价, 区间下限, 区间上限)。用于作图，不做输入校验。"""
    df = pd.DataFrame(houses)
    model = init_model()
    return (model.predict_raw(df).astype(float), *(v.astype(float) for v in model.predict_interval(df)))


# ==================== 命令行分析流程 ====================

def explore(df):
    print('\n== 数据概览 ==')
    print(f'样本数: {len(df)}，缺失值: {int(df.isnull().sum().sum())}，重复行: {int(df.duplicated().sum())}')
    print(df.describe().T.round(2))
    print(f'总价恰好为 {PRICE_MIN:.0f} 的占比: {(df[TARGET] == PRICE_MIN).mean():.1%}，'
          f'恰好为 {PRICE_MAX:.0f} 的占比: {(df[TARGET] == PRICE_MAX).mean():.1%}（截断数据）')


def feature_importance(model):
    """按平均增益排序，独热列合并回原始字段。"""
    gain = pd.Series(model.booster_.get_score(importance_type='total_gain'))
    gain = gain.groupby(lambda name: name.split('_')[0]).sum()
    return (gain / gain.sum()).sort_values(ascending=False)


def plot_results(y_test, y_pred, importance, df):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Hiragino Sans GB', 'Arial Unicode MS', 'SimHei',
                                       'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax = axes[0, 0]
    ax.scatter(y_test, y_pred, s=10, alpha=0.4, edgecolors='none')
    ax.plot([PRICE_MIN, PRICE_MAX], [PRICE_MIN, PRICE_MAX], 'r--', label='理想预测线')
    ax.set(title='测试集：预测值 vs 真实值', xlabel='真实总价（万元）', ylabel='预测总价（万元）')
    ax.legend()

    ax = axes[0, 1]
    ax.hist(y_test - y_pred, bins=50, color='steelblue')
    ax.axvline(0, color='r', linestyle='--')
    ax.set(title='测试集残差分布', xlabel='真实值 - 预测值（万元）', ylabel='样本数')

    ax = axes[1, 0]
    ordered = importance[::-1]
    ax.barh(ordered.index, ordered.values, color='forestgreen')
    ax.set(title='特征重要性（总增益占比）', xlabel='占比')

    ax = axes[1, 1]
    ax.hist(df[TARGET], bins=50, color='coral')
    ax.set(title='总价分布（两端的尖峰来自截断）', xlabel='总价（万元）', ylabel='样本数')

    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)
    print(f'\n图表已保存: {FIGURE_PATH.name}')


def main():
    df = load_data()
    explore(df)

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    model = HousePriceModel().fit(train_df)
    y_test = test_df[TARGET].to_numpy(float)
    y_pred = model.predict(test_df)

    print('\n== 模型评估 ==')
    table = pd.DataFrame({'训练集 5 折交叉验证': model.metrics_, '独立测试集': evaluate(y_test, y_pred)})
    print(table.round(4))
    low, high = model.predict_interval(test_df)
    print(f'{INTERVAL_COVERAGE:.0%} 预测区间在测试集上的实际覆盖率: '
          f'{((y_test >= low) & (y_test <= high)).mean():.1%}')

    importance = feature_importance(model)
    print('\n== 特征重要性 ==')
    print(importance.round(4).to_string())
    if '--no-plot' not in sys.argv:
        plot_results(y_test, y_pred, importance, df)


if __name__ == '__main__':
    main()
