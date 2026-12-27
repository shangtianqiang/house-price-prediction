import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import house_price_prediction as hp

APP = str(Path(__file__).resolve().parent.parent / 'app.py')


def find(node, kind):
    for child in getattr(node, 'children', {}).values():
        if getattr(child, 'type', '') == kind:
            yield child
        yield from find(child, kind)


def view(at):
    """图表组件收到的数据。"""
    assert not at.exception
    return json.loads(next(find(at.main, 'bidi_component')).proto.json)


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def set_and_run(at, label, value):
    widgets = [*at.selectbox, *at.number_input, *at.slider, *at.get('button_group')]
    next(w for w in widgets if w.label.startswith(label)).set_value(value)
    return view(at.run())


@pytest.mark.parametrize('label, field', [
    ('地段', '地段'), ('学区', '学区等级'), ('装修', '装修情况'), ('户型', '户型'), ('朝向', '朝向')])
def test_every_option_reaches_the_charts(app, label, field):
    name = {'学区等级': '学区', '装修情况': '装修'}.get(field, field)
    for option in hp.CATEGORIES[field]:
        data = set_and_run(app, label, option)
        row = next(r for r in data['whatIf']['rows'] if r['name'] == name)
        current = [o for o in row['options'] if o['current']]
        assert [o['name'] for o in current] == [option]
        assert current[0]['price'] == pytest.approx(data['result']['price'], abs=0.01)


def test_locations_give_different_prices(app):
    set_and_run(app, '面积', 80.0)
    prices = {round(set_and_run(app, '地段', v)['result']['price']) for v in hp.CATEGORIES['地段']}
    assert len(prices) == 5


def test_floor_follows_lower_total(app):
    set_and_run(app, '所在楼层', 18)
    set_and_run(app, '总楼层', 6)
    assert app.session_state['floor'] == 6


def test_price_limits_are_flagged(app):
    set_and_run(app, '地段', '核心城区')
    data = set_and_run(app, '面积', 200.0)
    assert data['result']['at_max'] and '最贵' in data['market']['title']
    set_and_run(app, '地段', '远郊')
    data = set_and_run(app, '面积', 60.0)
    assert data['result']['at_min'] and '最便宜' in data['market']['title']


@pytest.mark.parametrize('edge', [0, 1])
def test_input_limits(app, edge):
    for label, field in [('面积', '建筑面积'), ('得房率', '得房率'), ('总楼层', '总楼层'),
                         ('房龄', '房龄'), ('距地铁', '距地铁距离')]:
        price = set_and_run(app, label, hp.NUMERIC_RANGES[field][edge])['result']['price']
        assert hp.PRICE_MIN <= price <= hp.PRICE_MAX
