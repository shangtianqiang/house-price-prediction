import streamlit as st

from dashboard import UI_DIR, show_dashboard
from house_price_prediction import CATEGORIES, NUMERIC_RANGES, init_model

st.set_page_config(page_title="房价预测系统", page_icon="🏠", layout="wide")


@st.cache_resource(show_spinner="正在训练模型，首次打开需要几秒钟")
def get_model():
    return init_model()


def choose(label, field, default):
    return st.segmented_control(label, CATEGORIES[field], default=default, required=True, width="stretch")


def slide(label, field, default, step, fmt=None):
    low, high = NUMERIC_RANGES[field]
    return st.slider(label, low, high, default, step, format=fmt)


def group(name):
    st.html(f'<p class="group">{name}</p>')


def read_form():
    st.title("这套房子值多少钱？")

    group("位置")
    location = choose("地段", '地段', '普通城区')
    school = choose("学区", '学区等级', '普通学区')
    subway = slide("距地铁", '距地铁距离', 500, 50, "%d 米")

    group("房屋")
    low, high = NUMERIC_RANGES['建筑面积']
    area = st.number_input("面积 ㎡", low, high, 100.0, 1.0, format="%.1f")
    rate = slide("得房率", '得房率', 0.80, 0.01, "percent")
    house_type = st.selectbox("户型", CATEGORIES['户型'], CATEGORIES['户型'].index('3室2厅'))
    orientation = st.selectbox("朝向", CATEGORIES['朝向'], CATEGORIES['朝向'].index('南向'))
    decoration = choose("装修", '装修情况', '精装')

    group("楼栋")
    total = slide("总楼层", '总楼层', 18, 1, "%d 层")
    # 总楼层调低后，所在楼层跟着收回到顶层以内
    st.session_state['floor'] = min(st.session_state.get('floor', 10), total)
    floor = st.slider("所在楼层", 1, total, step=1, format="%d 层", key='floor')
    age = slide("房龄", '房龄', 5, 1, "%d 年")

    return {'建筑面积': area, '套内面积': round(area * rate, 2), '得房率': rate, '户型': house_type,
            '朝向': orientation, '楼层': floor, '总楼层': total, '房龄': age, '装修情况': decoration,
            '地段': location, '学区等级': school, '距地铁距离': subway}


st.html(f"<style>{(UI_DIR / 'page.css').read_text('utf-8')}</style>")
get_model()

with st.container(key="page"):
    form_col, result_col = st.columns([1, 3])
    with form_col, st.container(key="form"):
        house = read_form()
    with result_col:
        show_dashboard(house)
