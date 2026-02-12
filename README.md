# 🏠 房价预测系统

基于 XGBoost 机器学习的智能房价评估工具。

## 功能特点

- 📊 支持多种房屋特征输入（面积、户型、楼层、装修等）
- 🤖 使用 XGBoost 算法进行房价预测
- 🌐 基于 Streamlit 的简洁 Web 界面
- ⚡ 实时预测，快速响应

## 在线访问

👉 [点击这里访问在线应用](https://house-price-prediction-data.streamlit.app/)

## 本地运行

### 1. 克隆项目

```bash
git clone https://github.com/你的用户名/房价预测.git
cd 房价预测
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 运行应用

```bash
streamlit run app.py
```

## 输入参数

| 参数 | 说明 | 示例 |
|------|------|------|
| 建筑面积 | 房屋的建筑面积（平方米） | 120.0 |
| 套内面积 | 房屋的套内使用面积（平方米） | 100.0 |
| 得房率 | 套内面积/建筑面积 | 0.83 |
| 户型 | 房屋的户型结构 | 3室2厅 |
| 朝向 | 房屋的主要朝向 | 南北 |
| 楼层 | 房屋所在的楼层 | 10 |
| 总楼层 | 楼宇的总楼层数 | 20 |
| 房龄 | 房屋的建成年限 | 5 |
| 装修情况 | 房屋的装修程度 | 精装 |
| 地段 | 房屋所在的地段位置 | 商圈附近 |
| 学区等级 | 房屋所属的学区等级 | 重点学区 |
| 距地铁距离 | 距离最近地铁站的距离（米） | 500 |

## 技术栈

- **前端**: Streamlit
- **机器学习**: XGBoost, scikit-learn
- **数据处理**: pandas, numpy

## 项目结构

```
房价预测/
├── app.py                      # Streamlit 应用主文件
├── house_price_prediction.py   # 模型训练和预测逻辑
├── house_price.xlsx           # 房价数据集
├── requirements.txt           # 依赖包列表
├── .gitignore                # Git 忽略文件
└── README.md                 # 项目说明
```

## 作者

大话数据分析

## 许可证

MIT License
