"""结果区：把模型输出整理成作图数据，并挂载自绘图表组件（ui/dashboard.js）。"""
from pathlib import Path

import numpy as np
import streamlit as st

from house_price_prediction import (CATEGORIES, PRICE_MAX, PRICE_MIN, explain_price, init_model, predict_many,
                                    predict_with_interval, prices_in_location, similar_houses)

UI_DIR = Path(__file__).resolve().parent / 'ui'
SHORT_NAMES = {'距地铁距离': '距地铁', '装修情况': '装修', '学区等级': '学区', '建筑面积': '面积'}
BIN_WIDTH = 20
AREA_GRID = np.arange(60, 201, 5)


def _with_area(house, area):
    return {**house, '建筑面积': float(area), '套内面积': area * house['得房率']}


def _market(house, result):
    """同地段房屋的价格分布，以及这套房子所处的位置。"""
    prices = prices_in_location(house['地段'])
    inside = prices[(prices > PRICE_MIN) & (prices < PRICE_MAX)]
    edges = np.arange(PRICE_MIN, PRICE_MAX + 1, BIN_WIDTH)
    share = float((prices < result['price']).mean())
    if result['at_max']:
        title = f"属于{house['地段']}最贵的一档"
    elif share < 0.01:
        title = f"属于{house['地段']}最便宜的一档"
    else:
        title = f"比 {share:.0%} 的{house['地段']}房屋贵"
    return {
        'title': title,
        'note': f"{len(prices):,} 套{house['地段']}模拟房屋的总价，浅蓝是这套房子的 90% 预测区间",
        'bins': np.histogram(inside, edges)[0].tolist(),
        'below': int((prices <= PRICE_MIN).sum()), 'above': int((prices >= PRICE_MAX).sum()),
    }


def _breakdown(house, result):
    """从典型房屋出发，逐项累加到这套房子的估价。"""
    typical, effect = explain_price(house)
    steps, value = [], typical
    for name, ratio in effect.items():
        steps.append({'name': SHORT_NAMES.get(name, name), 'from': value, 'to': value * (1 + float(ratio)),
                      'ratio': float(ratio)})
        value = steps[-1]['to']
    top = steps[0]
    change = top['to'] - top['from']
    return {
        'title': f"{top['name']}影响最大，{'抬高' if change >= 0 else '拉低'}约 {abs(change):.0f} 万",
        'note': f"从典型房屋的 {typical:.0f} 万出发，逐项累加到这套房子",
        'typical': typical, 'final': value, 'steps': steps,
    }


def _what_if(house, result):
    """每次只改一项，估价能到多低、多高。"""
    variants = {name: [(v, {**house, name: v}) for v in CATEGORIES[name]] for name in CATEGORIES}
    variants['建筑面积'] = [(f'{a:.0f} ㎡', _with_area(house, a)) for a in AREA_GRID[::-1]]
    variants['房龄'] = [(f'{a} 年' if a else '新房', {**house, '房龄': a}) for a in range(0, 31, 2)]
    variants['距地铁距离'] = [(f'{d / 1000:g} km' if d else '地铁口', {**house, '距地铁距离': d}) for d in range(0, 5001, 250)]
    variants['楼层'] = [(f'{f} 层', {**house, '楼层': f}) for f in range(1, house['总楼层'] + 1)]
    raw = predict_many([h for options in variants.values() for _, h in options])[0]
    prices = np.clip(raw, PRICE_MIN, PRICE_MAX)

    rows, start = [], 0
    for name, options in variants.items():
        part = slice(start, start + len(options))
        values, start = prices[part], part.stop
        # 价格相同时，低端取最后一个、高端取第一个，让范围两端落在最极端的选项上
        low, high = len(options) - 1 - int(raw[part][::-1].argmin()), int(raw[part].argmax())
        rows.append({
            'name': SHORT_NAMES.get(name, name),
            'low': float(values[low]), 'high': float(values[high]),
            'lowName': options[low][0], 'highName': options[high][0],
            # 数量不多的选项逐个画点，连续变化的只画范围
            'options': [{'name': label, 'price': float(v), 'current': label == house[name]}
                        for (label, _), v in zip(options, values)] if name in CATEGORIES else [],
        })
    rows.sort(key=lambda r: r['high'] - r['low'], reverse=True)
    return {'title': f"换{rows[0]['name']}，价格变化最大",
            'note': "只改这一项时的估价范围，圆点是各选项", 'rows': rows}


def _area_curve(house, result):
    """面积与总价的关系，叠加数据集中条件相近的房屋。"""
    raw, low, high = predict_many([_with_area(house, a) for a in AREA_GRID])
    price = np.clip(raw, PRICE_MIN, PRICE_MAX)
    area = house['建筑面积']
    smaller, larger = (area - 10, area) if area > 190 else (area, area + 10)
    gain = np.diff(np.clip(predict_many([_with_area(house, a) for a in (smaller, larger)])[0], PRICE_MIN, PRICE_MAX))[0]
    homes = similar_houses(house, 60, match_area=False)
    return {
        'title': f"再大 10 ㎡，约贵 {gain:.0f} 万" if gain >= 1 and area <= 190 else "面积与总价",
        'note': "灰点是条件相近的模拟房屋，蓝线是估价",
        'curve': [{'area': int(a), 'price': float(p), 'low': float(lo), 'high': float(hi)}
                  for a, p, lo, hi in zip(AREA_GRID, price, low, high)],
        'homes': [{'area': float(h['建筑面积']), 'price': float(h['总价']),
                   'text': f"{h['户型']} · {h['朝向']} · {h['装修情况']} · {h['楼层']}/{h['总楼层']} 层 · 房龄 {h['房龄']} 年 · 距地铁 {h['距地铁距离']} 米"}
                  for h in homes.to_dict('records')],
    }


def _accuracy():
    """误差说明，来自交叉验证。"""
    m = init_model().metrics_
    return [
        ['平均误差', f"{m['MAE']:.1f} 万元，R² {m['R2']:.3f}"],
        ['相对误差', f"{m['MAPE_未截断样本']:.1%}，不计触顶触底"],
        ['未考虑', '城市、小区和成交时间'],
        ['注意', '模拟数据，勿用于买卖决策'],
    ]


def build_view(house):
    """单套房屋的全部展示数据，可直接序列化为 JSON。"""
    result = predict_with_interval(house)
    return {
        'min': PRICE_MIN, 'max': PRICE_MAX, 'binWidth': BIN_WIDTH, 'area': float(house['建筑面积']),
        'summary': f"{house['地段']} · {house['户型']} · {house['朝向']}",
        'interior': float(house['套内面积']),
        'result': {k: result[k] for k in ('price', 'low', 'high', 'at_min', 'at_max')},
        'accuracy': _accuracy(),
        'market': _market(house, result),
        'breakdown': _breakdown(house, result),
        'whatIf': _what_if(house, result),
        'areaCurve': _area_curve(house, result),
    }


_component = st.components.v2.component(
    'house_dashboard', html='<div class="dash"></div>',
    css=(UI_DIR / 'dashboard.css').read_text('utf-8'), js=(UI_DIR / 'dashboard.js').read_text('utf-8'))


def show_dashboard(house):
    _component(data=build_view(house), key='dashboard')
