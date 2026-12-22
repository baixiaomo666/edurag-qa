# -*- coding: utf-8 -*-
"""Render the current full-system architecture in the repository's diagram style."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "system_flow_langgraph.png"
SCALE = 2
W, H = 1800, 1580
REG = r"C:\Windows\Fonts\msyh.ttc"
BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

INK = (31, 41, 55)
GREY = (75, 85, 99)
MUTED = (107, 114, 128)
LINE = (148, 163, 184)
KIND = {
    "start": ((31, 41, 55), (31, 41, 55), (255, 255, 255)),
    "proc": ((255, 255, 255), (148, 163, 184), INK),
    "faq": ((220, 252, 231), (22, 163, 74), INK),
    "rag": ((219, 234, 254), (37, 99, 235), INK),
    "direct": ((254, 243, 199), (217, 119, 6), INK),
    "fb": ((254, 226, 226), (220, 38, 38), INK),
    "db": ((237, 233, 254), (124, 58, 237), INK),
    "dec": ((254, 249, 195), (245, 158, 11), INK),
}

im = Image.new("RGB", (W * SCALE, H * SCALE), (255, 255, 255))
d = ImageDraw.Draw(im)


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, int(size * SCALE))


def box(x0, y0, x1, y1, fill, outline, radius=12, width=2):
    d.rounded_rectangle((x0*SCALE, y0*SCALE, x1*SCALE, y1*SCALE),
                        radius=radius*SCALE, fill=fill, outline=outline,
                        width=width*SCALE)


def text(x, y, value, size=13, bold=False, color=INK, anchor="mm"):
    d.text((x*SCALE, y*SCALE), value, font=font(size, bold), fill=color, anchor=anchor)


def panel(y0, y1, title, fill, outline, title_color):
    box(30, y0, W-30, y1, fill, outline, radius=14, width=2)
    text(52, y0+22, title, 15, True, title_color, anchor="lm")


def node(cx, cy, width, height, title, subtitle=None, kind="proc", size=12.5):
    fill, outline, fg = KIND[kind]
    box(cx-width/2, cy-height/2, cx+width/2, cy+height/2, fill, outline)
    if subtitle:
        text(cx, cy-8, title, size, False, fg)
        text(cx, cy+12, subtitle, 9.5, False, MUTED)
    else:
        text(cx, cy, title, size, False, fg)


def arrow(points, color=LINE, width=2):
    scaled = [(int(x*SCALE), int(y*SCALE)) for x, y in points]
    d.line(scaled, fill=color, width=width*SCALE, joint="curve")
    (x0, y0), (x1, y1) = scaled[-2], scaled[-1]
    dx, dy = x1-x0, y1-y0
    length = max((dx*dx+dy*dy)**0.5, 1)
    ux, uy = dx/length, dy/length
    base_x, base_y = x1-12*SCALE*ux, y1-12*SCALE*uy
    px, py = -uy*6*SCALE, ux*6*SCALE
    d.polygon([(x1, y1), (int(base_x+px), int(base_y+py)),
               (int(base_x-px), int(base_y-py))], fill=color)


# Title
text(W/2, 32, "考研就业智能问答系统 · 当前完整流程", 25, True)
text(W/2, 66,
     "FastAPI + WebSocket · LangGraph StateGraph · BM25/FAQ · Milvus 混合检索 · Tool Calling · MySQL + Redis",
     10.5, False, MUTED)

# Offline knowledge pipeline
panel(88, 245, "① 离线知识库构建（审核元数据后可重复 upsert）",
      (255, 251, 235), (251, 191, 36), (180, 83, 9))
offline = [
    (190, "文档加载 / OCR", "TXT · PDF · Office · 图片"),
    (520, "文档元数据", "source · effective_year · doc_type"),
    (850, "父子分层分块", "父块补上下文 · 子块定位"),
    (1180, "BGE-M3 向量化", "dense 语义 + sparse 词项"),
    (1510, "Milvus upsert", "动态元数据 · 混合检索索引"),
]
for i, (cx, title, sub) in enumerate(offline):
    node(cx, 160, 260, 58, title, sub, "db" if i == 4 else "proc")
    if i < len(offline)-1:
        arrow([(cx+130, 160), (offline[i+1][0]-130, 160)])
text(W/2, 220, "effective_year 仅从人工审核清单写入；timestamp 只表示入库时间，不作为知识有效年份",
     10, False, GREY)

# Online graph top and its early branches
panel(265, 1400, "② 在线问答主链（LangGraph StateGraph）",
      (239, 246, 255), (96, 165, 250), (29, 78, 216))
top = [
    (180, "用户请求", "问题 + session_id"),
    (500, "FastAPI WebSocket", "start → token → end"),
    (850, "LangGraph 入口", "IntegratedQASystem.query"),
    (1190, "加载会话记忆", "摘要 + 最近 5 轮"),
    (1540, "入口路由", "问候 / 工具 / FAQ"),
]
for i, (cx, title, sub) in enumerate(top):
    node(cx, 350, 250, 58, title, sub, "start" if i == 0 else "rag")
    if i < len(top)-1:
        arrow([(cx+125, 350), (top[i+1][0]-125, 350)])

# Greeting / direct tool / FAQ entry branches
node(240, 475, 250, 58, "问候语匹配", "命中则固定应答", "dec")
node(850, 475, 300, 58, "FAQ 检索", "BM25 + Redis 缓存 + MySQL 题库", "faq")
node(1470, 475, 300, 58, "分数线问题直达工具代理", "识别学校 + 分数线/招生意图", "direct")
arrow([(1540, 379), (1540, 425), (1470, 425), (1470, 446)])
arrow([(1540, 379), (1540, 415), (850, 415), (850, 446)])
arrow([(1540, 379), (1540, 415), (240, 415), (240, 446)])
text(240, 525, "命中", 9, False, (21, 128, 61))
node(240, 585, 250, 48, "固定问候回答", None, "proc")
arrow([(240, 504), (240, 561)])

# FAQ decision branches
node(850, 580, 280, 54, "FAQ 命中判定", "BM25 分数 / 0.68 阈值 / 学科与实体闸门", "dec")
arrow([(850, 504), (850, 553)])
node(480, 690, 260, 52, "FAQ 标准答案", "不调用 LLM", "faq")
node(1000, 690, 260, 52, "意图分类", "三级意图树 + 缓存；失败回退 BERT", "dec")
node(1420, 690, 250, 52, "无答案兜底", "need_rag = false", "fb")
arrow([(850, 607), (850, 640), (480, 640), (480, 664)])
text(610, 635, "命中", 9.5, False, (21, 128, 61))
arrow([(850, 607), (850, 664)])
text(860, 638, "未命中 / 需 RAG", 9.5, False, GREY, anchor="lm")
arrow([(850, 607), (850, 640), (1420, 640), (1420, 664)])
text(1230, 635, "无可用问题", 9.5, False, (220, 38, 38))

# Intent branches
node(380, 800, 250, 52, "高歧义 → 澄清", "近似意图时不硬答", "dec")
node(900, 800, 260, 52, "专业咨询 → 改写与检索", "仅专业问题进入 RAG", "rag")
node(1430, 800, 250, 52, "通用知识 → 生成代理", "跳过知识库检索", "direct")
arrow([(1000, 716), (1000, 750), (380, 750), (380, 774)])
arrow([(1000, 716), (1000, 774)])
arrow([(1000, 716), (1000, 750), (1430, 750), (1430, 774)])

# RAG retrieval detail
panel(870, 1100, "③ 专业咨询检索（实验开关可控；图示包含启用后的完整路径）",
      (239, 246, 255), (37, 99, 235), (29, 78, 216))
rag_nodes = [
    (220, "查询改写", "失败回退原问题"),
    (535, "置信度路由", "全局 / 定向 / 并行"),
    (850, "Milvus 混合召回", "dense + sparse"),
    (1165, "融合与重排", "去重 · 归一化 · reranker"),
    (1480, "证据上下文", "父块补全 · 子问题分组"),
]
for i, (cx, title, sub) in enumerate(rag_nodes):
    node(cx, 1000, 250, 58, title, sub, "rag")
    if i < len(rag_nodes)-1:
        arrow([(cx+125, 1000), (rag_nodes[i+1][0]-125, 1000)])
arrow([(900, 826), (900, 846), (220, 846), (220, 971)])
text(550, 856, "改写默认关闭；置信度路由默认关闭", 9.5, False, GREY)
text(W/2, 1060,
     "分类驱动 source / effective_year 过滤默认关闭；元数据补齐并重入库后启用。用户显式 source_filter 可直接限定学科。",
     9.5, False, GREY)

# Agent, tools, persistence, output
node(900, 1180, 320, 64, "生成代理", "KB 严格依据证据 · 通用场景跳过检索", "rag")
arrow([(1480, 1029), (1480, 1135), (1060, 1135), (1060, 1148)])
arrow([(1430, 826), (1430, 1120), (1060, 1120), (1060, 1148)])
arrow([(1470, 504), (1640, 504), (1640, 1180), (1060, 1180)])
node(1450, 1180, 260, 58, "参数校验", "学校 · 专业 · 明确年份", "dec")
node(1450, 1270, 260, 58, "ToolNode", "query_score_line → MySQL", "db")
node(1120, 1270, 260, 58, "工具结果生成", "查无数据不编数字", "rag")
arrow([(1060, 1180), (1320, 1180)])
text(1180, 1162, "需要工具", 9, False, GREY)
arrow([(1450, 1209), (1450, 1241)])
arrow([(1320, 1270), (1250, 1270)])
node(720, 1270, 260, 58, "保存本轮会话", "历史 + 摘要写入 MySQL", "db")
arrow([(900, 1212), (900, 1240), (720, 1240), (720, 1241)])
text(810, 1231, "无需工具 / 缺少参数时澄清", 8.5, False, GREY)
arrow([(990, 1270), (850, 1270)])
arrow([(1120, 1300), (850, 1300)])
node(350, 1270, 220, 58, "流式返回", "token → end", "start")
arrow([(590, 1270), (460, 1270)])
text(900, 1365,
     "问候、FAQ、澄清、兜底、RAG 与工具答案最终汇入保存/流式响应；应用层记录分类、检索延迟和错误等 trace。",
     9.5, False, GREY)
# Fixed answer branches rejoin the save node
arrow([(240, 609), (240, 1330), (590, 1330), (590, 1285)])
arrow([(480, 716), (480, 735), (660, 735), (660, 1241)])
arrow([(380, 826), (380, 1240), (590, 1240)])
arrow([(1420, 716), (1630, 716), (1630, 1330), (850, 1330), (850, 1285)])

# Supporting services and evaluation
panel(1420, 1550, "④ 支撑服务与评估",
      (245, 243, 255), (167, 139, 250), (109, 40, 217))
support = [
    (260, "MySQL", "FAQ · 会话历史 · 摘要 · 分数线"),
    (680, "Redis", "BM25/意图缓存 · FAQ 答案缓存"),
    (1100, "Milvus", "文档向量与动态元数据"),
    (1520, "评估与观测", "RAGAS · trace · bad cases"),
]
for cx, title, sub in support:
    node(cx, 1490, 340, 54, title, sub, "db")

OUT.parent.mkdir(parents=True, exist_ok=True)
im.save(OUT)
print(f"Wrote {OUT} ({im.size[0]}x{im.size[1]})")
