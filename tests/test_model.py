import pytest
from sklearn.model_selection import train_test_split

import house_price_prediction as hp

BASE = {
    '建筑面积': 100.0, '套内面积': 80.0, '得房率': 0.80, '户型': '3室2厅', '朝向': '南向',
    '楼层': 10, '总楼层': 18, '房龄': 5, '装修情况': '精装', '地段': '普通城区',
    '学区等级': '普通学区', '距地铁距离': 800,
}


def price(**changes):
    return hp.predict_house_price({**BASE, **changes})


def test_categories_match_training_data():
    df = hp.load_data()
    for col, allowed in hp.CATEGORIES.items():
        assert set(df[col]) == set(allowed)


def test_ranges_cover_training_data():
    df = hp.load_data()
    for col, (low, high) in hp.NUMERIC_RANGES.items():
        assert low <= df[col].min() and df[col].max() <= high


def test_accuracy_on_holdout():
    train, test = train_test_split(hp.load_data(), test_size=0.2, random_state=42)
    model = hp.HousePriceModel().fit(train)
    y = test[hp.TARGET].to_numpy(float)
    assert hp.evaluate(y, model.predict(test))['RMSE'] < 20.5  # 改造前的模型为 22.0
    low, high = model.predict_interval(test)
    assert 0.88 <= ((y >= low) & (y <= high)).mean() <= 0.96


def test_location_changes_price_in_order():
    prices = [price(地段=v) for v in hp.ORDINAL_CATEGORIES['地段']]
    assert prices == sorted(prices)
    assert prices[-1] > prices[0] * 2


def test_monotone_age_distance_area():
    ages = [price(房龄=a) for a in range(0, 31, 5)]
    distances = [price(距地铁距离=d) for d in range(0, 5001, 500)]
    areas = [price(建筑面积=float(a), 套内面积=a * 0.8) for a in range(60, 201, 20)]
    assert ages == sorted(ages, reverse=True)
    assert distances == sorted(distances, reverse=True)
    assert areas == sorted(areas)


def test_price_stays_in_data_range():
    top = price(建筑面积=200.0, 套内面积=160.0, 地段='核心城区', 装修情况='豪装', 房龄=0)
    bottom = price(建筑面积=60.0, 套内面积=48.0, 地段='远郊', 房龄=30)
    assert (bottom, top) == (hp.PRICE_MIN, hp.PRICE_MAX)


def test_input_is_not_modified():
    house = dict(BASE)
    assert hp.predict_house_price(house) == hp.predict_house_price(house)
    assert house == BASE


@pytest.mark.parametrize('changes', [
    {'地段': '市中心'}, {'朝向': '南北'}, {'楼层': 20, '总楼层': 6},
    {'建筑面积': 500.0}, {'套内面积': 99.0}, {'房龄': -1}, {'房龄': float('nan')},
])
def test_invalid_input_is_rejected(changes):
    with pytest.raises(ValueError):
        price(**changes)


def test_missing_field_is_rejected():
    with pytest.raises(ValueError, match='缺少字段'):
        hp.predict_house_price({'建筑面积': 100.0})


def test_explanation_multiplies_to_prediction():
    typical, effect = hp.explain_price(BASE)
    assert typical * (1 + effect).prod() == pytest.approx(price(), rel=1e-3)


def test_batch_matches_single_prediction():
    raw, low, high = hp.predict_many([BASE, {**BASE, '地段': '近郊'}])
    assert raw[1] == pytest.approx(price(地段='近郊'))
    assert (low <= raw).all() and (raw <= high).all()


def test_similar_houses_share_location():
    nearby = hp.similar_houses(BASE)
    assert len(nearby) == 5
    assert set(nearby['地段']) == {BASE['地段']}
