# 充电宝合规检测系统
## PowerBank Compliance Detection System

**开发交付文档 · Development Handoff Document v1.0**

---

| 字段 | 内容 |
|---|---|
| 交付团队 | 反重力 |
| 文档版本 | v1.0 |
| 文档日期 | 2026年2月 |
| 项目阶段 | 算法框架已完成，YOLO模型待训练接入 |
| 算法代码 | detector.py（随文档附件交付） |

---

## 目录

1. [项目概述](#1-项目概述)
2. [系统整体架构](#2-系统整体架构)
3. [硬件选型方案](#3-硬件选型方案)
4. [算法方案详细设计](#4-算法方案详细设计)
5. [后台管理系统设计](#5-后台管理系统设计)
6. [开发环境-依赖安装](#6-开发环境--依赖安装)
7. [开发实施计划](#7-开发实施计划)
8. [风险评估--验收标准](#8-风险评估--验收标准)
9. [附件说明](#9-附件说明)

---

## 1. 项目概述

本系统是一套基于嵌入式硬件的充电宝合规自动检测解决方案，能够对充电宝外壳上的 3C 认证标志和标注容量（毫安数）进行自动识别与合规判断，并通过 Web 后台管理系统进行实时监控、历史记录查询和规则配置。

### 1.1 核心检测目标

- **3C 认证标志检测**：判断充电宝是否印有国家强制认证标志
- **毫安数识别（mAh）**：读取容量数值，与设定阈值对比判断是否超标
- **辅助信息识别**：识别品牌、型号、输入输出参数等文字信息

### 1.2 当前代码交付状态

> 📌 算法层框架（`detector.py`）已完成。YOLO 模型训练完成后，仅需填入两处 TODO 接口即可激活深度学习检测，**无需修改其他代码**。

| 模块 | 状态 | 说明 |
|---|---|---|
| `ImagePreprocessor` 图像预处理 | ✅ 已完成 | CLAHE / 反光抑制 / 摩尔纹消除，可直接使用 |
| `LogoDetector3C` 3C标志检测 | ⚙️ 框架就绪 | YOLO 接口预留，当前自动降级为模板匹配 |
| `MahOCRReader` OCR毫安数识别 | ✅ 已完成 | PaddleOCR + 正则，支持全部 mAh 格式 |
| `ComplianceEngine` 合规规则引擎 | ✅ 已完成 | 支持运行时动态修改规则，无需重启 |
| `PowerBankDetector` 主流水线 | ✅ 已完成 | 串联所有模块，含可视化叠加输出 |
| FastAPI 后端 / SQLite / WebSocket | 🔲 待开发 | 接口规范见第 5 章，表结构见 5.2 节 |
| 前端管理界面 | 🔲 待开发 | 功能规范见第 5.4 节 |

---

## 2. 系统整体架构

系统由四层构成：硬件采集层、算法处理层、业务逻辑层、管理展示层。各层职责清晰、低耦合，便于后期独立升级。

### 2.1 架构总览

```
┌─────────────────────────────────────────────────────────┐
│           第四层：管理展示层（Web 前端）                  │
│     实时监控  ·  历史记录  ·  报警管理  ·  规则设置       │
├─────────────────────────────────────────────────────────┤
│           第三层：业务逻辑层（FastAPI 后端）              │
│         REST API  ·  SQLite  ·  WebSocket 推送           │
├─────────────────────────────────────────────────────────┤
│      第二层：算法处理层（Python · detector.py）           │
│  预处理 → 3C检测（YOLO/模板）→ OCR识别 → 合规判断        │
├─────────────────────────────────────────────────────────┤
│              第一层：硬件采集层                           │
│   RK3588（6TOPS NPU）  ·  IMX415摄像头  ·  环形LED补光   │
└─────────────────────────────────────────────────────────┘
```

### 2.2 各层说明

#### 第一层：硬件采集层

- **主控芯片**：瑞芯微 RK3588，自带 6TOPS NPU 用于 AI 推理加速
- **摄像头**：IMX415（800万像素），保证文字识别所需分辨率
- **补光**：环形 LED 补光灯，解决 LCD 屏反光与印刷区域光照不均问题
- **供电**：5V/3A USB-C，整体功耗约 5W，可移动电源供电

#### 第二层：算法处理层（已交付代码）

- 图像预处理：CLAHE 对比度增强 + 高亮反光抑制 + 摩尔纹消除
- 3C 标志检测：YOLOv8n（无模型自动降级为多尺度模板匹配）
- 毫安数识别：PaddleOCR，支持中英文混合，轻量版适配嵌入式
- 合规判断：规则引擎，阈值可通过后台动态修改

#### 第三层：业务逻辑层（待开发）

- FastAPI 后端服务：接收检测结果，提供 RESTful API
- SQLite 数据库：存储检测历史、报警记录、规则配置
- WebSocket 服务：将检测结果实时推送前端，无需手动刷新

#### 第四层：管理展示层（待开发）

- **实时监控页面**：摄像头实时画面 + 当前检测结果叠加
- **历史记录页面**：检测时间、毫安数值、合规结果、截图留存
- **报警记录页面**：不合规记录列表，支持时间/原因筛选
- **规则设置页面**：可配置毫安上限、是否强制要求 3C 标志

---

## 3. 硬件选型方案

### 3.1 推荐方案：RK3588

综合考虑算力需求（YOLO + OCR 同时运行）、功耗、体积、预算，最终推荐方案如下：

| 硬件 | 型号 / 规格 | 选型理由 |
|---|---|---|
| 主控 | 瑞芯微 RK3588 | 6TOPS NPU，YOLO+OCR 同时运行，<50ms 总延迟 |
| 摄像头 | IMX415 8MP | 800万像素，满足毫安数文字识别分辨率要求 |
| 补光灯 | 环形 LED 补光 | 消除 LCD 反光，均匀照亮印刷区域 |
| 供电 | 5V/3A USB-C | 整体功耗约 5W，支持移动电源供电，便于现场部署 |

### 3.2 备选方案对比

| 方案 | 算力 | 功耗 | 价格 | 适用场景 |
|---|---|---|---|---|
| **RK3588（推荐）** | 6 TOPS NPU | 约 5W | 中 | 量产部署首选 |
| Jetson Nano | 472 GFLOPS | 10W | 高 | 算力冗余，功耗偏高 |
| 树莓派 4B | 无 NPU | 约 3W | 低 | 仅适合模板匹配降级模式 |

---

## 4. 算法方案详细设计

### 4.1 整体检测流程

```
① 图像输入  →  ② 预处理  →  ③ 3C检测  →  ④ OCR识别  →  ⑤ 合规判断
```

> 📌 **设计思路**：YOLO 是「侦察兵」，负责定位 3C 标志区域；OCR 是「阅读器」，负责读取毫安数文字。两者分工合作，缺一不可。毫安数每台充电宝都不一样，YOLO 无法穷举分类，必须靠 OCR 读取实际数值。

---

### 4.2 图像预处理模块（`ImagePreprocessor`）

| 步骤 | 处理方式 | 解决的问题 |
|---|---|---|
| 1 | 尺寸标准化 | 输入图像最长边超过 1280px 时自动缩放，保持推理速度稳定 |
| 2 | CLAHE 对比度增强 | 仅对 LAB 色彩空间的 L（亮度）通道处理，增强印刷文字清晰度，不影响色彩 |
| 3 | 反光抑制 | 检测亮度值 >240 的高亮区域，对该区域做局部高斯模糊，平滑反光点 |
| 4 | 摩尔纹消除 | 高斯模糊去摩尔纹 → USM 锐化恢复文字边缘（针对屏幕显示内容翻拍场景） |

---

### 4.3 3C 标志检测：`LogoDetector3C`

检测器实现了**自动降级策略**：优先使用 YOLO 深度学习模型，若模型文件不存在则自动切换至多尺度模板匹配方案。

#### 模式一：YOLOv8n 深度学习（推荐 · 待接入）

- 模型：YOLOv8n 训练后导出 ONNX，再用 RKNN Toolkit 转为 `.rknn` 格式
- 目标推理速度：**<5ms**（RK3588 NPU 加速后）
- 训练数据：收集 50~200 张含 3C 标志的充电宝图片，用 LabelImg 标注

```bash
# 训练
yolo train model=yolov8n.pt data=dataset.yaml epochs=50 imgsz=640

# 导出 ONNX
yolo export model=best.pt format=onnx

# 转 RKNN（RK3588 NPU 加速）
# 参考 rknn-toolkit2 官方文档
```

#### 模式二：多尺度模板匹配（当前运行模式）

- 无需训练，放一张标准 3C 标志图片（`assets/3c_template.png`）即可使用
- 对 `0.5x、0.7x、1.0x、1.3x、1.5x` 五个尺度遍历，匹配阈值 0.75
- 适合摄像头固定、充电宝摆放角度固定的场景

#### ⚠️ YOLO 接入方法（两处 TODO）

训练完成后，只需在 `detector.py` 中填入以下两个方法，**其余代码无需改动**。

**第一处 —— `_load_yolo_model()`（约第 110 行）：**

```python
# ONNX / Ultralytics 方式
from ultralytics import YOLO
self._model = YOLO(model_path)
self._mode = 'yolo'

# 或 RKNN 方式（RK3588 NPU 加速）
from rknnlite.api import RKNNLite
self._model = RKNNLite()
self._model.load_rknn(model_path)
self._model.init_runtime()
self._mode = 'yolo'
```

**第二处 —— `_run_yolo_inference()`（约第 130 行）：**

```python
# Ultralytics 解析示例
results = self._model(image, conf=self.yolo_conf_thresh)
boxes = []
for r in results[0].boxes:
    x1, y1, x2, y2 = map(int, r.xyxy[0])
    boxes.append(DetectionBox(x1, y1, x2, y2, float(r.conf[0])))
return boxes
```

---

### 4.4 毫安数识别：`MahOCRReader`

使用 PaddleOCR 对整张图做全文字识别后，通过正则表达式提取 mAh 相关数值，并进行范围合法性校验（**1000 ~ 50000 mAh**）。

**支持识别的毫安数格式：**

| 格式示例 | 说明 |
|---|---|
| `10000mAh` / `10000MAH` | 最常见，带单位 |
| `10,000mAh` | 带千分位逗号 |
| `10000 毫安时` | 中文格式 |
| `Capacity: 10000` | 英文标注格式 |
| `10000`（纯四位以上数字） | 兜底规则 |

---

### 4.5 合规判断规则：`ComplianceEngine`

| 规则参数 | 默认值 | 类型 | 说明 |
|---|---|---|---|
| `mah_limit` | `20000` | int | 毫安数上限，超出则判定不合规 |
| `require_3c` | `True` | bool | 是否强制要求印有 3C 认证标志 |

规则支持通过 API 在**运行时动态更新**，无需重启服务：

```python
detector.update_rules(mah_limit=30000, require_3c=False)
```

---

## 5. 后台管理系统设计

### 5.1 技术栈选型

| 层次 | 技术选型 | 说明 |
|---|---|---|
| 算法层 | Python 3.10+ | `detector.py`，已交付 |
| OCR 引擎 | PaddleOCR | `pip install paddleocr paddlepaddle` |
| 后端框架 | FastAPI | `pip install fastapi uvicorn python-multipart` |
| 数据库 | SQLite | 轻量，无需额外安装，内置于 Python 标准库 |
| 实时推送 | WebSocket | FastAPI 内置 WebSocket 支持 |
| 前端 | Vue 3 / React（自选） | 主要需求见 5.4 节，技术栈不限 |

---

### 5.2 数据库表结构

#### 检测记录表（`detections`）

| 字段名 | 类型 | 约束 | 说明 |
|---|---|---|---|
| `id` | INTEGER | PK, AUTO | 主键 |
| `detected_at` | DATETIME | NOT NULL | 检测时间（UTC） |
| `has_3c_logo` | BOOLEAN | NOT NULL | 是否检测到 3C 标志 |
| `mah_value` | INTEGER | NULLABLE | 识别到的毫安数，NULL 表示未识别 |
| `is_compliant` | BOOLEAN | NOT NULL | 最终合规判断结果 |
| `non_compliant_reasons` | TEXT | NULLABLE | 不合规原因，JSON 数组字符串 |
| `detection_mode` | VARCHAR(20) | NOT NULL | 检测模式：`yolo` / `template` / `none` |
| `ocr_raw_texts` | TEXT | NULLABLE | OCR 原始识别文本，JSON 数组字符串 |
| `snapshot_path` | VARCHAR(255) | NULLABLE | 截图文件路径（不合规时保存） |

#### 规则配置表（`rules`）

| 字段名 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `id` | INTEGER | 1 | 固定一行配置 |
| `mah_limit` | INTEGER | 20000 | 毫安数上限（mAh） |
| `require_3c` | BOOLEAN | 1（True） | 是否强制要求 3C 标志 |
| `updated_at` | DATETIME | — | 最后修改时间 |

---

### 5.3 API 接口规范

| 方法 | 路径 | 功能 | 备注 |
|---|---|---|---|
| `POST` | `/api/detect` | 上传图片执行检测 | `multipart/form-data`，返回 `DetectionResult` JSON |
| `GET` | `/api/detections` | 查询历史检测记录 | 支持 `?page=1&size=20&date=2026-02-01&compliant=false` 筛选 |
| `GET` | `/api/detections/{id}` | 查询单条记录详情 | 含截图路径、OCR 原文 |
| `GET` | `/api/alarms` | 查询不合规报警记录 | 从 `detections` 表过滤 `is_compliant=False` |
| `GET` | `/api/rules` | 获取当前规则配置 | 返回 `mah_limit` 和 `require_3c` |
| `PUT` | `/api/rules` | 更新规则配置 | 调用 `detector.update_rules()`，立即生效 |
| `WS` | `/ws/live` | 实时检测结果推送 | WebSocket，推送最新 `DetectionResult` JSON |

---

### 5.4 前端页面功能需求

#### ① 实时监控页面
- 摄像头实时画面展示（调用 `/ws/live` WebSocket）
- 画面上叠加检测结果：**绿色边框 = 合规，红色边框 = 不合规**
- 右侧显示当前帧检测摘要：3C 状态 / 毫安数 / 合规结论

#### ② 历史记录页面
- 时间轴列表，显示检测时间、毫安数、3C状态、合规结果
- 支持按日期范围、合规/不合规状态筛选
- 点击单条记录可查看截图和 OCR 原始文本

#### ③ 报警管理页面
- 专属不合规记录列表，含截图缩略图、时间、不合规原因
- 支持按时间倒序排列，支持关键词搜索
- 支持导出 CSV 报表

#### ④ 规则设置页面
- 表单控件：毫安上限（数字输入）、是否强制 3C（开关按钮）
- 保存后调用 `PUT /api/rules`，**规则立即生效，无需重启服务**
- 显示当前生效规则和最后修改时间

---

## 6. 开发环境 & 依赖安装

### 6.1 Python 环境

```bash
# 创建虚拟环境
python3 -m venv venv && source venv/bin/activate

# 安装算法依赖
pip install paddleocr paddlepaddle opencv-python

# 安装后端依赖
pip install fastapi uvicorn python-multipart websockets

# YOLO 模型训练（可在 PC 上操作，训练完再转 RKNN 放到设备上）
pip install ultralytics
```

### 6.2 目录结构建议

```
powerbank/
├── algorithm/
│   ├── detector.py              ← 已交付
│   ├── examples.py              ← 已交付
│   └── assets/
│       └── 3c_template.png      ← 放标准3C标志图片
├── backend/
│   ├── main.py                  ← FastAPI 入口
│   ├── database.py              ← SQLite 操作封装
│   └── routers/
│       ├── detect.py
│       ├── detections.py
│       └── rules.py
├── frontend/                    ← Vue/React 前端
├── weights/                     ← 训练好的 YOLO 模型放这里
│   └── 3c_logo.rknn
└── snapshots/                   ← 不合规截图保存目录
```

### 6.3 启动命令

```bash
# 开发模式（支持热重载）
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# 生产部署
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1
```

> ⚠️ RK3588 上的 NPU 推理不支持多进程，`workers` 必须设为 `1`。

---

## 7. 开发实施计划

| 周次 | 阶段 | 交付内容 |
|---|---|---|
| W1 | 环境搭建 & 算法验证 | 配置 Python 环境，运行 `detector.py`，验证 OCR + 模板匹配可正常运行 |
| W2 | YOLO 数据采集 & 标注 | 采集 100+ 张充电宝图片，LabelImg 标注 3C 标志区域，整理 `dataset.yaml` |
| W3 | YOLO 训练 & 接入 | 训练 YOLOv8n，导出 ONNX，填入 `detector.py` 两处 TODO，验证 YOLO 模式正常运行 |
| W4 | FastAPI 后端开发 | 实现 5.3 节全部 API 接口，完成 SQLite 建表与 CRUD，WebSocket 推送 |
| W5 | 前端管理界面开发 | 实现 5.4 节四个页面：实时监控、历史记录、报警管理、规则设置 |
| W6 | RK3588 硬件部署 & 联调 | 系统部署到 RK3588 设备，接入 IMX415 摄像头，转换 RKNN 模型，端到端联调 |
| W7 | 测试 & 验收 | 功能测试、性能测试（目标 <50ms 端到端延迟）、压力测试、问题修复 |

---

## 8. 风险评估 & 验收标准

### 8.1 主要风险点

| 风险 | 等级 | 应对措施 |
|---|---|---|
| 3C 标志被贴纸遮挡或磨损 | 🟡 中 | 训练时纳入遮挡样本；低置信度时标记「待人工复核」 |
| 毫安数印刷字体过小或模糊 | 🟡 中 | 预处理 CLAHE 增强；摄像头对焦范围需固定；识别失败时明确提示 |
| LCD 屏反光干扰 | 🟢 低 | 预处理反光抑制 + 摩尔纹消除已覆盖此场景 |
| RKNN 转换兼容性问题 | 🟡 中 | 先验证 ONNX 模式正确，再转 RKNN；失败时回退 ONNX 模式 |
| 训练数据量不足 | 🟢 低 | 3C 标志形状固定，50 张即可；使用数据增强（旋转、亮度、模糊）扩充 |

### 8.2 验收标准

| 验收项 | 通过标准 |
|---|---|
| 3C 标志检测准确率 | 测试集 50 张图，准确率 ≥ 90% |
| 毫安数识别准确率 | 测试集 50 张图，识别准确率 ≥ 90%（含格式多样性测试） |
| 端到端检测延迟 | RK3588 设备上，单帧处理时间 ≤ 50ms |
| API 响应时间 | `POST /api/detect` 响应时间 ≤ 200ms（含算法运行时间） |
| 规则动态更新 | `PUT /api/rules` 后，下一次检测立即使用新规则，无需重启 |
| 前端实时监控 | WebSocket 推送延迟 ≤ 500ms，断线自动重连 |
| 历史记录查询 | 支持按日期范围、合规状态筛选；10000 条记录下查询 ≤ 1s |

---

## 9. 附件说明

### 随文档附件列表

| 文件名 | 内容说明 |
|---|---|
| `detector.py` | 算法核心框架，含预处理、3C检测、OCR、合规规则引擎、主流水线，YOLO 接口已预留 |
| `examples.py` | 5 个使用示例，包含模板匹配模式、YOLO 模式、实时摄像头流、规则更新、FastAPI 集成 |
| `README.md` | 算法层快速上手说明、YOLO 接入步骤、依赖安装命令 |

> ✅ 以上三个代码文件随本文档一并交付。接到文档后请**优先运行 `examples.py` 验证环境是否正常**，再开始后续开发工作。

---

*文档完 / END OF DOCUMENT*

*充电宝合规检测系统 · 开发交付文档 v1.0 · 2026*
