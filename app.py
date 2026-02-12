import streamlit as st
from house_price_prediction import init_model, predict_house_price

st.set_page_config(page_title="房价预测系统", page_icon="🏠", layout="wide")

@st.cache_resource
def get_model():
    """加载模型（使用缓存避免重复训练）"""
    return init_model()

st.title("🏠 XGBoost 房价预测系统")
st.markdown("<p style='text-align: center; color: #7F8C8D;'>基于机器学习的智能房价评估工具</p>", unsafe_allow_html=True)

with st.spinner('正在加载模型...'):
    get_model()

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📐 房屋基本信息")
    building_area = st.number_input("建筑面积 (平方米)", 20.0, 500.0, 120.0, 1.0)
    interior_area = st.number_input("套内面积 (平方米)", 15.0, 450.0, 100.0, 1.0)
    efficiency_rate = st.slider("得房率", 0.5, 1.0, 0.83, 0.01)
    floor = st.number_input("所在楼层", 1, 50, 10, 1)
    total_floors = st.number_input("总楼层", 1, 50, 20, 1)
    house_age = st.number_input("房龄 (年)", 0, 50, 5, 1)

with col2:
    st.markdown("### 🏘️ 房屋属性信息")
    house_type = st.selectbox("户型", 
        ['1室1厅', '1室2厅', '2室1厅', '2室2厅', '3室1厅', '3室2厅', 
         '3室3厅', '4室1厅', '4室2厅', '4室3厅', '5室2厅', '5室3厅', '6室以上'], 5)
    orientation = st.selectbox("朝向", 
        ['东', '南', '西', '北', '东南', '东北', '西南', '西北', '南北', '东西'], 8)
    decoration = st.selectbox("装修情况", ['毛坯', '简装', '精装', '豪装'], 2)
    location = st.selectbox("地段", ['郊区', '近郊', '商圈附近', '市中心', '核心区'], 2)
    school_district = st.selectbox("学区等级", ['普通学区', '较好学区', '重点学区'], 2)
    subway_distance = st.number_input("距地铁距离 (米)", 0, 5000, 500, 100)

st.markdown("---")

if st.button("🔮 开始预测房价", use_container_width=True):
    house_data = {
        '建筑面积': building_area, '套内面积': interior_area, '得房率': efficiency_rate,
        '户型': house_type, '朝向': orientation, '楼层': floor, '总楼层': total_floors,
        '房龄': house_age, '装修情况': decoration, '地段': location,
        '学区等级': school_district, '距地铁距离': subway_distance
    }
    
    with st.spinner('正在计算预测价格...'):
        predicted_price = predict_house_price(house_data)
    
    st.success(f"预测房价：{predicted_price:.2f} 万元（约 {predicted_price * 10000:,.0f} 元）")
    
    st.markdown("### 📊 输入信息汇总")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**基本信息：**")
        st.write(f"- 建筑面积: {building_area} ㎡")
        st.write(f"- 套内面积: {interior_area} ㎡")
        st.write(f"- 得房率: {efficiency_rate:.0%}")
        st.write(f"- 所在楼层: {floor} / {total_floors} 层")
        st.write(f"- 房龄: {house_age} 年")
    with c2:
        st.markdown("**属性信息：**")
        st.write(f"- 户型: {house_type}")
        st.write(f"- 朝向: {orientation}")
        st.write(f"- 装修: {decoration}")
        st.write(f"- 地段: {location}")
        st.write(f"- 学区: {school_district}")
        st.write(f"- 距地铁: {subway_distance} 米")
