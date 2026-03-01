# 充电宝合规检测系统 (PowerBank Compliance Detection System)

基于 Python 和 FastAPI 构建的充电宝外壳合规自动检测解决方案 Demo。

## 项目概述
本系统能够对充电宝外壳上的 **3C 认证标志**和**标注容量（毫安数）**进行自动识别与合规判断。
- 支持基于置信度和实时毫安提取合规双校验。
- 采用 YOLOv8（针对 3C 标志）+ 智谱 GLM-OCR（识别毫安数）组合拳。
- 含有基于 FastAPI + SQLite + Web 原生 HTML 的管理后台，支持大屏实时监控与报警审计。

## 目录结构
```
powerbank/
├── algorithm/               # 算法核心模块
│   ├── detector.py          # 主流水线代码 (预处理/Yolo接口/合规引擎)
│   ├── examples.py          # 算法端到端测试用例
│   └── assets/              # 3C 备用检测模板图
├── backend/                 # API 服务层
│   ├── main.py              # FastAPI 启动入口及所有端点
│   ├── database.py          # SQLite 库封装与迁移
│   └── powerbank.db         # [动态生成] 本地数据库
├── frontend/                # Web 展示层
│   └── index.html           # SPA 纯前端面板
├── snapshots/               # [动态生成] 违规截图自动留存文件夹
├── weights/                 # [用户需挂载] YOLO 推理模型目录 (预留空)
├── requirements.txt         # 运行依赖
├── .env                     # 环境变量及密钥存放
└── README.md                # 本说明文档
```

## 环境安装与运行

### 1. 准备环境
确保安装 Python 3.10 或更高版本。

```bash
# 激活/创建虚拟环境
python -m venv myenv

# Windows 下激活
.\myenv\Scripts\activate.bat
# Linux/Mac 下激活
source myenv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置密钥
本系统默认优先使用 [GLM-OCR 大模型](https://docs.bigmodel.cn/cn/guide/models/vlm/glm-ocr) 提取文字，识别率和鲁棒性均当前最优：
在根目录的 `.env` 中填写您的智谱 AI Key：
```env
GLM_OCR_API_KEY=your_glm_ocr_api_key_here
```
> **如果未配置，将降级到系统内置的 Mock 数据流模式以保证系统不崩溃跑通流程。**

### 3. 加入 YOLO AI 模型 (待办事项)
因为 3C 标志是一个专门定制的检测任务，官方模型不可能携带 3C 这个分类。
**待办**：您需使用 LabelImg 自行圈定 50~200 张 3C 电池图，并跑通 YOLOv8 ONNX 或 RKNN 离线权重。
**放置**：将导出的 `3c_logo.rknn` 放入根目录预留好的 `weights/` 中。然后在 `algorithm/detector.py` 的 `_load_yolo_model` 取消注释激活模式。
> **如果未配置，系统将优雅降级到使用 OpenCV 遍历对比度执行传统全尺寸模板匹配。**

### 4. 启动服务

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
服务成功拉起后并在控制台常驻，浏览器直接访问 `http://localhost:8000` 即可开始使用。

## 技术栈选型
- **算法部分**：OpenCV / ultralytics (规划预留) / 智谱 GLM-OCR API。
- **后台部分**：FastAPI / SQLite / WebSocket (帧级回推)。
- **前台部分**：纯 HTML5 / CSS3 / ES6 (免节点打包)。

## 界面概览与核心功能点
1. **📸 实时监控 (Live Monitor)**: 支持摄像头抓拍流预留接入、本地单图仿真压测。
2. **📜 历史记录 (History)**: 从数据库中直接导出操作审计和通过率。
3. **🚨 报警管理 (Alarms)**: 不合格品图像自动截取和记录。
4. **⚙️ 规则设置 (Rules)**: 可零宕机通过浏览器前端后台下发明文合规标准 (毫安上线 / 是否严审 3C 等)。
