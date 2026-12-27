import pytest

import dashboard
import house_price_prediction as hp
from test_model import BASE


@pytest.fixture(params=hp.CATEGORIES['地段'])
def view(request):
    return dashboard.build_view({**BASE, '地段': request.param})


def test_breakdown_adds_up_to_the_estimate(view):
    parts = view['breakdown']
    assert parts['steps'][0]['from'] == parts['typical']
    assert all(a['to'] == b['from'] for a, b in zip(parts['steps'], parts['steps'][1:]))
    clipped = min(max(parts['final'], hp.PRICE_MIN), hp.PRICE_MAX)
    assert clipped == pytest.approx(view['result']['price'], rel=1e-3)


def test_market_counts_every_house(view):
    location = view['summary'].split(' · ')[0]
    market = view['market']
    assert sum(market['bins']) + market['below'] + market['above'] == len(hp.prices_in_location(location))


def test_area_curve_passes_through_the_estimate(view):
    point = next(p for p in view['areaCurve']['curve'] if p['area'] == 100)
    assert point['price'] == pytest.approx(view['result']['price'], rel=1e-6)
    assert all(p['low'] <= p['price'] <= p['high'] for p in view['areaCurve']['curve'])


def test_what_if_ranges_contain_the_estimate(view):
    for row in view['whatIf']['rows']:
        assert row['low'] - 0.01 <= view['result']['price'] <= row['high'] + 0.01, row['name']
