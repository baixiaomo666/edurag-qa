# -*- coding: utf-8 -*-
"""Render the current LangGraph StateGraph nodes and conditional routes."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "qa_graph_langgraph.png"
S = 2
W, H = 1800, 1440
REG = r"C:\Windows\Fonts\msyh.ttc"
BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
INK, GREY, MUTED, LINE = (31, 41, 55), (75, 85, 99), (107, 114, 128), (148, 163, 184)
COLORS = {
    "start": ((31, 41, 55), (31, 41, 55), (255, 255, 255)),
    "proc": ((255, 255, 255), (148, 163, 184), INK),
    "faq": ((220, 252, 231), (22, 163, 74), INK),
    "rag": ((219, 234, 254), (37, 99, 235), INK),
    "direct": ((254, 243, 199), (217, 119, 6), INK),
    "fb": ((254, 226, 226), (220, 38, 38), INK),
    "db": ((237, 233, 254), (124, 58, 237), INK),
    "dec": ((254, 249, 195), (245, 158, 11), INK),
}
im = Image.new("RGB", (W*S, H*S), (255, 255, 255))
d = ImageDraw.Draw(im)


def f(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, int(size*S))


def text(x, y, value, size=13, bold=False, color=INK, anchor="mm"):
    d.text((x*S, y*S), value, font=f(size, bold), fill=color, anchor=anchor)


def box(x0, y0, x1, y1, fill, outline, radius=12, width=2):
    d.rounded_rectangle((x0*S, y0*S, x1*S, y1*S), radius=radius*S,
                        fill=fill, outline=outline, width=width*S)


def node(cx, cy, w, h, title, sub=None, kind="proc", size=12.5):
    fill, outline, fg = COLORS[kind]
    box(cx-w/2, cy-h/2, cx+w/2, cy+h/2, fill, outline)
    if sub:
        text(cx, cy-8, title, size, False, fg)
        text(cx, cy+12, sub, 9.5, False, MUTED)
    else:
        text(cx, cy, title, size, False, fg)


def path(points, color=LINE, width=2):
    pts = [(int(x*S), int(y*S)) for x, y in points]
    d.line(pts, fill=color, width=width*S, joint="curve")
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    dx, dy = x1-x0, y1-y0
    length = max((dx*dx+dy*dy)**0.5, 1)
    ux, uy = dx/length, dy/length
    bx, by = x1-12*S*ux, y1-12*S*uy
    px, py = -uy*6*S, ux*6*S
    d.polygon([(x1, y1), (int(bx+px), int(by+py)),
               (int(bx-px), int(by-py))], fill=color)


def panel(y0, y1, title, fill, outline, title_color):
    box(30, y0, W-30, y1, fill, outline, radius=14)
    text(52, y0+21, title, 15, True, title_color, anchor="lm")


text(W/2, 35, "问答链路 · 当前 LangGraph StateGraph", 25, True)
text(W/2, 69, "入口分流 · FAQ/RAG · ToolNode · 会话保存 · 流式输出", 11, False, MUTED)

panel(95, 250, "① 图入口与请求分流", (248, 250, 252), (148, 163, 184), GREY)
entry = [(200, "START", None, "start"),
         (560, "load_memory", "摘要 + 最近 5 轮", "db"),
         (920, "route_request", "问候 / 分数线工具 / FAQ", "dec")]
for i, (cx, title, sub, kind) in enumerate(entry):
    node(cx, 170, 250, 58, title, sub, kind)
    if i < len(entry)-1:
        path([(cx+125, 170), (entry[i+1][0]-125, 170)])

panel(270, 675, "② 高频应答与意图分支", (239, 246, 255), (96, 165, 250), (29, 78, 216))
# route_request fan-out
node(250, 365, 260, 60, "fixed_answer", "问候语命中 → 固定回答", "proc")
node(900, 365, 300, 60, "faq_search", "BM25 / Redis / MySQL", "faq")
node(1530, 365, 300, 60, "tool_agent", "分数线请求可直接进入", "direct")
path([(920, 199), (920, 230), (250, 230), (250, 335)])
path([(920, 199), (920, 335)])
path([(920, 199), (920, 230), (1530, 230), (1530, 335)])
text(400, 222, "greeting", 9, False, GREY)
text(950, 222, "faq", 9, False, GREY)
text(1300, 222, "tool", 9, False, GREY)

node(900, 485, 270, 58, "route_faq", "命中 / classify / no_answer", "dec")
path([(900, 395), (900, 456)])
node(430, 600, 260, 52, "faq_answer", "命中：返回标准答案", "faq")
node(950, 600, 260, 52, "classify", "意图树；失败回退 BERT", "dec")
node(1450, 600, 250, 52, "no_answer", "未进入 RAG 的空结果", "fb")
path([(900, 514), (900, 550), (430, 550), (430, 574)])
path([(900, 514), (900, 574)])
path([(900, 514), (900, 550), (1450, 550), (1450, 574)])
text(590, 544, "FAQ 命中", 9, False, (21, 128, 61))
text(910, 544, "需分类", 9, False, GREY)
text(1260, 544, "无需 RAG", 9, False, (220, 38, 38))

panel(695, 1040, "③ 分类路由与 RAG 检索", (239, 246, 255), (37, 99, 235), (29, 78, 216))
node(400, 795, 250, 58, "clarification", "高歧义意图先澄清", "dec")
node(920, 795, 270, 58, "rewrite", "专业问题改写；开关控制", "rag")
node(1450, 795, 250, 58, "tool_agent", "通用知识跳过检索", "direct")
path([(950, 626), (950, 680), (400, 680), (400, 766)])
path([(950, 626), (950, 766)])
path([(950, 626), (950, 680), (1450, 680), (1450, 766)])
text(520, 675, "待澄清", 9, False, GREY)
text(960, 675, "专业咨询", 9, False, (29, 78, 216))
text(1300, 675, "通用知识", 9, False, GREY)

retrieval = [(250, "retrieve", "全局 / 定向 / 并行可配置"),
             (700, "Milvus hybrid search", "dense + sparse"),
             (1150, "merge_and_rerank", "去重 / 归一化 / reranker"),
             (1600, "format_context", "证据编号 / 子问题分组")]
for i, (cx, title, sub) in enumerate(retrieval):
    node(cx, 930, 300, 58, title, sub, "rag")
    if i < len(retrieval)-1:
        path([(cx+150, 930), (retrieval[i+1][0]-150, 930)])
path([(920, 824), (920, 875), (250, 875), (250, 901)])
text(560, 862, "查询改写失败时回退原问题；分类过滤与置信度路由按配置启用", 9.2, False, GREY)

panel(1060, 1350, "④ 工具代理、统一写回与结束", (248, 250, 252), (31, 41, 55), INK)
node(950, 1135, 340, 62, "tool_agent", "KB 严格依据证据；支持分数线工具", "rag")
path([(1450, 824), (1450, 1065), (1120, 1065), (1120, 1104)])
path([(1600, 959), (1690, 1000), (1690, 1090), (1120, 1090), (1120, 1104)])
path([(1530, 395), (1740, 395), (1740, 1085), (1120, 1085), (1120, 1104)])
text(495, 1015, "RAG 证据", 9, False, GREY)

node(1450, 1135, 250, 58, "ToolNode", "query_score_line", "db")
node(1450, 1250, 250, 52, "tool_final_answer", "工具结果生成", "rag")
node(500, 1250, 250, 52, "save", "历史与摘要写入 MySQL", "db")
node(950, 1250, 250, 52, "END", "保存后结束本轮", "start")
path([(1120, 1135), (1325, 1135)])
text(1235, 1118, "tool_calls", 9, False, GREY)
path([(1450, 1164), (1450, 1224)])
path([(820, 1135), (625, 1135), (625, 1250)])
text(700, 1120, "无需工具 / 缺参数澄清", 8.7, False, GREY)
path([(1450, 1276), (1450, 1320), (500, 1320), (500, 1276)])
text(980, 1310, "工具结果", 8.7, False, GREY)
path([(625, 1250), (825, 1250)])
text(W/2, 1380,
     "固定问候、FAQ、澄清、无答案兜底、RAG 与工具结果均汇入 save → END；答案由 custom stream writer 分片返回 WebSocket。",
     9.5, False, GREY)
# All early terminal branches join save through the outer return bus.
path([(120, 365), (75, 365), (75, 1180), (375, 1180), (375, 1224)])
path([(300, 600), (75, 600), (75, 1180)])
path([(1450, 626), (1720, 626), (1720, 1180), (625, 1180), (625, 1224)])
path([(275, 795), (75, 795), (75, 1180)])

OUT.parent.mkdir(parents=True, exist_ok=True)
im.save(OUT)
print(f"Wrote {OUT} ({im.size[0]}x{im.size[1]})")
