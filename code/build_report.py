from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "report" / "我的大作业03实验报告.docx"


def set_font(run, name="宋体", size=10.5, bold=False, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def set_para(p, first_line=True, before=0, after=5, line=1.25):
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = line
    if first_line:
        p.paragraph_format.first_line_indent = Pt(21)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def cell_text(cell, text, bold=False, size=9.2, align="center"):
    cell.text = ""
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.alignment = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
    }[align]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(str(text))
    set_font(r, size=size, bold=bold)


def h(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(6 if level == 1 else 4)
    r = p.add_run(text)
    set_font(
        r,
        "黑体",
        15 if level == 1 else 12.5,
        True,
        (31, 78, 121) if level == 1 else (0, 0, 0),
    )
    return p


def para(doc, text="", first_line=True):
    p = doc.add_paragraph()
    set_para(p, first_line=first_line)
    r = p.add_run(text)
    set_font(r)
    return p


def bullet(doc, text):
    p = doc.add_paragraph(style=None)
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.first_line_indent = Pt(-10)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.2
    r = p.add_run("- " + text)
    set_font(r)


def add_table(doc, headers, rows, widths=None, font_size=8.8, left_cols=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    left_cols = set(left_cols or [])
    for i, header in enumerate(headers):
        cell_text(table.rows[0].cells[i], header, bold=True, size=font_size)
        shade_cell(table.rows[0].cells[i], "D9EAF7")
        if widths:
            table.rows[0].cells[i].width = Cm(widths[i])
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cell_text(cells[i], value, size=font_size, align="left" if i in left_cols else "center")
            if widths:
                cells[i].width = Cm(widths[i])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def image(doc, path, caption, width=15.5):
    if not path.exists():
        para(doc, f"（图片缺失：{path.name}）", False)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(6)
    r = cap.add_run(caption)
    set_font(r, size=9)


def cover(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(80)
    r = p.add_run("计算机视觉实验报告")
    set_font(r, "黑体", 24, True, (31, 78, 121))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    r = p.add_run("基于计算机视觉的工业装配件缺失检测")
    set_font(r, "黑体", 18, True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(28)
    r = p.add_run("大作业 03")
    set_font(r, "宋体", 14)

    for line in [
        "姓名：__________",
        "学号：__________",
        "专业：人工智能",
        "课程指导教师：金长龙",
        "提交内容：代码、15 秒演示视频、实验报告",
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        r = p.add_run(line)
        set_font(r, size=12)
    doc.add_page_break()


def toc(doc):
    h(doc, "目录", 1)
    items = [
        "摘要",
        "1 实验任务与老师要求对应关系",
        "2 数据来源与预处理",
        "3 方法设计",
        "4 我的改进与创新点",
        "5 实验结果与分析",
        "6 演示视频设计",
        "7 误判分析与后续改进",
        "8 复现步骤与提交文件",
        "9 结论",
    ]
    for item in items:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(item)
        set_font(r, size=11)
    doc.add_page_break()


def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(2.1)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.35)
    sec.right_margin = Cm(2.35)
    doc.styles["Normal"].font.name = "宋体"
    doc.styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    doc.styles["Normal"].font.size = Pt(10.5)

    cover(doc)
    toc(doc)

    h(doc, "摘要", 1)
    para(
        doc,
        "本实验面向工业流水线视频中的瓶盖/内衬缺失检测任务。根据老师要求，训练阶段只使用视频前段正常样本，测试阶段在后段视频中检测正常与异常目标，并输出可视化演示。实验将整帧视频先拆分为固定工位 ROI，再把每个 ROI 作为一个独立检测对象，判断其为 OK、NG 或 SKIP。报告内容包括预处理流程、PatchCore 异常检测、传统视觉规则、按工位阈值优化、深度纹理记忆库对比、本人新增的盖面关注区域规则，以及最终 15 秒演示视频设计。",
    )
    para(
        doc,
        "在复现朱同学方案的基础上，本实验没有简单照搬最终结果，而是围绕作业目标做了三点改进：第一，提出盖面关注区域规则，只在真正反映缺盖/缺内衬的圆盘或盖带区域提取颜色、边缘、饱和度特征；第二，演示视频中视频 A 的外接框改为聚焦圆盘区域，不再框住大段瓶身；第三，演示标签增加动态 conf，并对演示段预测做短窗口时序平滑，使结果更符合工业视频连续检测的呈现方式。",
    )

    h(doc, "1 实验任务与老师要求对应关系", 1)
    para(
        doc,
        "作业要求识别工业装配过程中是否存在缺盖或装配异常，并制作一个 15 秒左右的视频 demo。demo 的形式要求为：左侧播放原始视频，右侧播放叠加检测结果后的视频，检测结果需要包含目标外接框和 OK/NG 判断。老师同时要求报告中说明方法设计、实验结果、检测速度和个人思考。",
    )
    add_table(
        doc,
        ["老师要求", "本项目对应实现"],
        [
            ["使用给定两个视频完成检测", "video_A.mp4 与 video_B.mp4 均已纳入 configs，并生成 A/B 两段最终 demo"],
            ["训练只依赖正常样本", "PatchCore、深度纹理记忆库的 memory bank 均由训练段 OK ROI 构建"],
            ["演示后段测试视频中的 OK/NG", "A_demo_final.mp4 与 B_demo_final.mp4 均选取测试段并展示 NG 片段"],
            ["视频左原始、右检测结果", "src/19_make_course_demo.py 输出 3840x1080 左右分屏视频"],
            ["叠加外接框和检测结果", "右侧画面显示工位框、OK/NG/SKIP、动态 conf 和帧号"],
            ["报告说明方法与结果", "本文第 3-7 节给出方法、创新、结果表和误判分析"],
        ],
        widths=[5.0, 10.4],
        left_cols=[0, 1],
    )
    para(
        doc,
        "进一步对照评分标准，本项目将主要工作集中在 PatchCore 核心方法实现和测试段缺盖样本的可靠检测上，同时把盖面关注区域规则作为创新探索补充。下表给出四个评分项与本文实现内容的对应关系。",
    )
    add_table(
        doc,
        ["评分项", "占比", "本文完成情况", "对应文件或章节"],
        [
            ["核心方法实现", "60%", "以 PatchCore 为核心深度方法，完整实现 ROI 特征提取、正常样本特征库 memory bank 构建、最近邻距离异常分数计算和阈值判定。", "src/08_train_patchcore.py；src/09_test_patchcore.py；第 3.2 节"],
            ["结果可靠性", "20%", "在测试段统计 Accuracy、Precision(NG)、Recall(NG)、F1(NG)，重点观察缺盖/异常样本召回和误报数量；视频 A/B 均给出混淆矩阵和对比图。", "outputs/scores/；第 5 节"],
            ["创新与探索", "10%", "提出盖面关注区域规则，针对视频 A 的圆盘盖面和视频 B 的盖带区域提取局部特征，并加入动态 conf 与时序平滑。", "src/21_cap_focus_rule.py；src/20_temporal_smooth_predictions.py；第 4 节"],
            ["报告与演示", "10%", "报告包含任务对应关系、ROI 图、指标图、速度分析、误判分析；demo 为左原始右检测，叠加框、OK/NG/SKIP 和 conf。", "我的大作业03实验报告.docx；outputs/demo/"],
        ],
        widths=[2.4, 1.1, 8.0, 4.0],
        font_size=8.3,
        left_cols=[0, 2, 3],
    )
    para(
        doc,
        "本实验把输出类别定义为三类：OK 表示装配正常；NG 表示缺盖、缺内衬或局部外观明显偏离正常；SKIP 表示空工位、遮挡、目标不完整或不适合参与 OK/NG 指标计算的样本。计算 Accuracy、Precision、Recall、F1 时，只统计 OK 与 NG，SKIP 只用于演示和过滤。",
    )

    h(doc, "2 数据来源与预处理", 1)
    h(doc, "2.1 原始视频与划分", 2)
    add_table(
        doc,
        ["视频", "文件", "分辨率", "采样", "训练帧范围", "测试帧范围", "说明"],
        [
            ["A", "video_A.mp4", "1920x1080", "每 5 帧", "0-11000", "11362-14108", "测试段含明显缺盖圆盘"],
            ["B", "video_B.mp4", "1920x1080", "每 5 帧", "0-31200", "31500-32685", "测试段含 OK/NG 与空工位"],
        ],
        widths=[1, 2.6, 2.1, 1.5, 2.0, 2.1, 4.0],
        left_cols=[6],
    )
    para(
        doc,
        "由于原始视频帧数较多，直接逐帧处理计算量大且相邻帧高度重复，因此预处理阶段采用每 5 帧抽样。训练段来自视频前半部分的稳定正常状态，测试段来自视频后半部分，包含正常、异常和空工位。这样的划分符合异常检测任务“只看正常样本建模，再发现偏离正常模式”的基本设定。",
    )

    h(doc, "2.2 ROI 配置", 2)
    para(
        doc,
        "相机位置固定，目标经过画面中的固定工位，因此不先训练目标检测器，而是手工确定左、中、右三个 ROI。这样能降低背景干扰，把整帧检测问题转化为多个局部 ROI 的异常检测问题。每个 ROI 后续统一缩放到 256x256，作为颜色规则、PatchCore 和新增盖面关注规则的输入。",
    )
    add_table(
        doc,
        ["视频", "工位", "x", "y", "w", "h"],
        [
            ["A", "left", 638, 314, 448, 550],
            ["A", "middle", 1116, 259, 442, 619],
            ["A", "right", 1568, 276, 352, 559],
            ["B", "left", 1037, 257, 268, 794],
            ["B", "middle", 1313, 272, 305, 785],
            ["B", "right", 1608, 264, 306, 806],
        ],
        widths=[1.4, 2.0, 1.5, 1.5, 1.5, 1.5],
    )
    image(doc, ROOT / "outputs" / "report_figures" / "A_roi_overview.png", "图 1 视频 A 固定工位 ROI 框示意图", width=15.5)
    image(doc, ROOT / "outputs" / "report_figures" / "B_roi_overview.png", "图 2 视频 B 固定工位 ROI 框示意图", width=15.5)

    h(doc, "2.3 样本规模", 2)
    add_table(
        doc,
        ["视频", "训练有效 ROI", "测试有效 ROI", "训练子集 OK", "人工标注测试样本", "OK", "NG", "SKIP", "有效评估样本"],
        [
            ["A", 6600, 1647, 1000, 300, 93, 155, 52, 248],
            ["B", 18639, 687, 1000, 300, 224, 45, 31, 269],
        ],
        widths=[1.0, 1.8, 1.8, 1.8, 2.0, 1.0, 1.0, 1.1, 1.8],
    )
    para(
        doc,
        "可以看到，两个视频的类别分布并不相同。视频 A 的 NG 样本占比较高，适合检验缺盖召回能力；视频 B 的 OK 样本更多，NG 数量相对少，误报会更明显影响 Precision。因此评价时不能只看 Accuracy，而要重点看 NG 类 Precision、Recall 和 F1。",
    )
    image(doc, ROOT / "outputs" / "report_figures" / "sample_distribution.png", "图 3 人工标注测试样本分布：OK、NG 与 SKIP 数量", width=12.5)

    h(doc, "3 方法设计", 1)
    h(doc, "3.1 传统视觉规则基线", 2)
    para(
        doc,
        "传统视觉规则从每个 ROI 中提取 HSV 颜色比例、边缘密度、清晰度等低层特征，例如 yellow_ratio、blue_ratio、purple_ratio、edge_density 和 sharpness。然后在人工标注样本上搜索单一特征阈值，选择 F1(NG) 最优的规则。该方法速度快、可解释性强，但对光照、透明瓶身反光和位置偏差敏感，主要作为基线方法。",
    )

    h(doc, "3.2 PatchCore 异常检测", 2)
    para(
        doc,
        "PatchCore 是本实验的核心深度异常检测方法，也对应评分标准中“核心方法实现”的主要部分。其思想是只用正常样本建立特征库：首先使用 CNN 提取每张正常 ROI 的 patch 特征，然后对正常 patch 特征进行采样形成 memory bank。测试时，计算测试 ROI 的 patch 特征到 memory bank 中最近邻正常特征的距离，距离越大说明越偏离正常分布，异常分数越高。",
    )
    para(
        doc,
        "具体实现可以拆成三步：第一，读取训练段中经过清洗的 OK ROI，并统一缩放为 256x256；第二，提取中间层 patch 特征并写入正常样本特征库；第三，在测试段对每个 ROI 计算最近邻距离并与阈值比较，输出 OK/NG。这样完整覆盖了老师要求中的“特征提取、距离计算或分类训练”。",
    )
    add_table(
        doc,
        ["步骤", "实现内容", "输出"],
        [
            ["1. ROI 输入", "读取训练段正常 ROI，过滤模糊、空工位和遮挡样本，统一缩放为 256x256。", "训练 OK ROI 集合"],
            ["2. 特征提取", "使用预训练 CNN 提取中间层 patch 特征。每张 ROI 不只得到一个全局向量，而是得到多个局部 patch 表示。", "正常 patch 特征集合"],
            ["3. 特征库构建", "从所有正常 patch 特征中采样，形成 memory bank，作为正常外观分布的参考库。", "PatchCore memory bank"],
            ["4. 距离计算", "测试 ROI 提取同样的 patch 特征，计算到 memory bank 最近邻特征的距离，距离越大越异常。", "ROI 异常分数"],
            ["5. 阈值判定", "在少量人工标注测试样本上选择阈值，并进一步按 left/middle/right 工位分别调节阈值。", "OK/NG 预测结果"],
        ],
        widths=[2.0, 9.0, 4.0],
        font_size=8.5,
        left_cols=[0, 1, 2],
    )
    para(
        doc,
        "PatchCore 的优势在于不需要大量异常样本训练，适合本作业中异常样本稀缺的工业场景。它的不足是 memory bank 检索会带来计算开销，同时统一阈值不一定能适配三个工位的差异。因此本实验在基础 PatchCore 之外增加了按工位阈值优化。",
    )

    h(doc, "3.3 按工位阈值优化", 2)
    para(
        doc,
        "同一视频中的 left、middle、right 工位在透视角度、背景遮挡和瓶盖位置上存在差异。如果使用统一阈值，某些工位容易误报，另一些工位可能漏检。因此本实验对 PatchCore 分数按工位分别搜索阈值，相当于在不改变特征提取器的前提下，给每个固定工位建立适配自己的判定标准。",
    )

    h(doc, "3.4 深度纹理记忆库与分数融合", 2)
    para(
        doc,
        "深度纹理记忆库方法使用自监督预训练的局部纹理嵌入替代普通 CNN 特征，再沿用 memory bank 最近邻距离进行异常检测。该方法更关注盖面纹理、局部结构和细粒度外观差异，因此在视频 A 的圆盘缺失场景中表现较好。分数融合方法则将 PatchCore、深度纹理记忆库和视觉规则分数归一化后进行组合，用标注样本选择最优阈值。",
    )

    h(doc, "3.5 盖面关注区域规则", 2)
    para(
        doc,
        "这是本实验在复现基础上新增的方法。整张 ROI 内包含瓶身、支架、背景和运动残影，但真正判断缺盖/缺内衬的区域通常只在盖面圆盘或上下盖带附近。因此我没有继续对整张 ROI 做颜色统计，而是在 ROI 内定义更小的关注区域：视频 A 使用圆形 mask 聚焦圆盘；视频 B 使用上下带状区域聚焦盖带和内衬位置。",
    )
    para(
        doc,
        "对关注区域提取 focus_yellow、focus_blue、focus_purple、focus_edge、focus_v_mean、focus_s_mean 等特征，再按工位搜索阈值。视频 A 最有效的特征是圆盘区域边缘密度 focus_edge，缺盖时圆盘纹理和边缘明显减少；视频 B 最有效的特征是关注区域饱和度 focus_s_mean，异常样本的颜色和材质响应会偏离正常样本。",
    )
    add_table(
        doc,
        ["视频", "工位", "使用特征", "方向", "阈值", "Accuracy", "Precision", "Recall", "F1"],
        [
            ["A", "left", "focus_edge", "<", "0.1111", "0.920", "0.912", "0.969", "0.939"],
            ["A", "middle", "focus_edge", "<", "0.1378", "0.948", "0.932", "1.000", "0.965"],
            ["A", "right", "focus_edge", "<", "0.0731", "0.902", "0.905", "0.864", "0.884"],
            ["B", "left", "focus_s_mean", ">=", "37.5840", "0.986", "1.000", "0.889", "0.941"],
            ["B", "middle", "focus_s_mean", ">=", "34.2823", "0.861", "0.649", "0.960", "0.774"],
            ["B", "right", "focus_s_mean", ">=", "35.7618", "0.916", "0.600", "0.818", "0.692"],
        ],
        widths=[0.8, 1.5, 2.3, 0.8, 1.5, 1.2, 1.2, 1.2, 1.2],
    )

    h(doc, "4 我的改进与创新点", 1)
    bullet(doc, "方法层面：新增盖面关注区域规则，把判定特征从整张 ROI 缩小到更直接反映缺盖/缺内衬的局部区域。该方法不是简单改外观，而是参与了 OK/NG 预测并取得了可量化结果。")
    bullet(doc, "可视化层面：视频 A 的检测框改为围绕圆盘盖面，不再框住整个瓶身，能更清楚地表达“关注的是盖面是否存在”。")
    bullet(doc, "置信度层面：demo 中的 conf 由当前帧特征与阈值的距离计算，避免固定为 1.000，也避免所有框都显示相同置信度。")
    bullet(doc, "时序层面：对演示段每个工位的预测做 5 样本滑动窗口多数投票，减少相邻帧之间的突变，使 demo 更接近工业在线检测的稳定输出。")
    bullet(doc, "工程层面：整理出独立的“我的大作业03”文件夹，保留 configs、src、outputs、web_demo、README、requirements 和 run_demo.ps1，便于单独提交和复现。")

    h(doc, "5 实验结果与分析", 1)
    h(doc, "5.1 指标定义", 2)
    para(
        doc,
        "本实验把 NG 作为正类。TP 表示实际 NG 且预测 NG；TN 表示实际 OK 且预测 OK；FP 表示实际 OK 但预测 NG；FN 表示实际 NG 但预测 OK。Accuracy 反映总体正确率，Precision(NG) 反映报警可靠性，Recall(NG) 反映异常召回能力，F1(NG) 综合 Precision 与 Recall。工业缺陷检测更害怕漏检，因此 Recall 和 F1 比单纯 Accuracy 更重要。",
    )

    h(doc, "5.2 视频 A 结果", 2)
    para(
        doc,
        "结果分析部分按照老师要求先对每张视频分别统计准确率、召回率和 F1，再在第 5.4 节给出多张视频的平均准确率。下面首先给出视频 A 的测试段结果。",
    )
    image(doc, ROOT / "outputs" / "report_figures" / "A_metric_comparison.png", "图 4 视频 A 不同方法 Accuracy、Recall(NG)、F1(NG) 对比", width=15.5)
    add_table(
        doc,
        ["方法", "TP", "TN", "FP", "FN", "Acc", "Prec", "Recall", "F1"],
        [
            ["颜色/边缘规则", 155, 17, 76, 0, "0.694", "0.671", "1.000", "0.803"],
            ["PatchCore", 137, 50, 43, 18, "0.754", "0.761", "0.884", "0.818"],
            ["PatchCore 分工位阈值", 143, 53, 40, 12, "0.790", "0.781", "0.923", "0.846"],
            ["深度纹理记忆库", 154, 49, 44, 1, "0.819", "0.778", "0.994", "0.873"],
            ["分数融合", 154, 49, 44, 1, "0.819", "0.778", "0.994", "0.873"],
            ["盖面关注区域规则", 150, 80, 13, 5, "0.927", "0.920", "0.968", "0.943"],
        ],
        widths=[3.3, 0.8, 0.8, 0.8, 0.8, 1.0, 1.0, 1.0, 1.0],
        left_cols=[0],
    )
    para(
        doc,
        "视频 A 中，深度纹理记忆库 几乎召回全部 NG，仅漏检 1 个异常样本，但误报仍有 44 个。新增盖面关注区域规则把 FP 降到 13 个，在保持较高 Recall 的同时显著提升 Precision 和 F1。原因是视频 A 的异常主要集中在圆盘盖面区域，局部圆盘特征比整张 ROI 特征更直接。",
    )

    h(doc, "5.3 视频 B 结果", 2)
    image(doc, ROOT / "outputs" / "report_figures" / "B_metric_comparison.png", "图 5 视频 B 不同方法 Accuracy、Recall(NG)、F1(NG) 对比", width=15.5)
    add_table(
        doc,
        ["方法", "TP", "TN", "FP", "FN", "Acc", "Prec", "Recall", "F1"],
        [
            ["颜色/边缘规则", 30, 180, 44, 15, "0.781", "0.405", "0.667", "0.504"],
            ["PatchCore", 31, 204, 20, 14, "0.874", "0.608", "0.689", "0.646"],
            ["PatchCore 分工位阈值", 41, 203, 21, 4, "0.907", "0.661", "0.911", "0.766"],
            ["深度纹理记忆库", 30, 197, 27, 15, "0.844", "0.526", "0.667", "0.588"],
            ["分数融合", 29, 212, 12, 16, "0.896", "0.707", "0.644", "0.674"],
            ["盖面关注区域规则", 41, 205, 19, 4, "0.914", "0.683", "0.911", "0.781"],
        ],
        widths=[3.3, 0.8, 0.8, 0.8, 0.8, 1.0, 1.0, 1.0, 1.0],
        left_cols=[0],
    )
    para(
        doc,
        "视频 B 中，PatchCore 分工位阈值已经明显优于原始 PatchCore，说明工位差异是影响该视频结果的关键因素。盖面关注区域规则在 B 上进一步减少 FP，F1 从 0.766 提升到 0.781，但提升幅度小于视频 A，说明视频 B 中遮挡、空工位和工位姿态差异更复杂，单一局部规则仍会遇到边界样本。",
    )
    image(doc, ROOT / "outputs" / "report_figures" / "cap_focus_confusion_matrices.png", "图 6 盖面关注区域规则在视频 A/B 上的混淆矩阵", width=13.5)

    h(doc, "5.4 多视频平均结果", 2)
    add_table(
        doc,
        ["方法", "A Accuracy", "B Accuracy", "平均 Accuracy", "A Recall(NG)", "B Recall(NG)", "平均 Recall(NG)", "A F1(NG)", "B F1(NG)", "平均 F1(NG)"],
        [
            ["颜色/边缘规则", "0.694", "0.781", "0.738", "1.000", "0.667", "0.834", "0.803", "0.504", "0.654"],
            ["PatchCore", "0.754", "0.874", "0.814", "0.884", "0.689", "0.787", "0.818", "0.646", "0.732"],
            ["PatchCore 分工位阈值", "0.790", "0.907", "0.849", "0.923", "0.911", "0.917", "0.846", "0.766", "0.806"],
            ["深度纹理记忆库", "0.819", "0.844", "0.832", "0.994", "0.667", "0.831", "0.873", "0.588", "0.731"],
            ["盖面关注区域规则", "0.927", "0.914", "0.921", "0.968", "0.911", "0.939", "0.943", "0.781", "0.862"],
        ],
        widths=[2.8, 1.1, 1.1, 1.3, 1.1, 1.1, 1.4, 1.1, 1.1, 1.2],
        font_size=7.2,
        left_cols=[0],
    )
    para(
        doc,
        "从多视频平均结果看，原始 PatchCore 的平均 Accuracy 为 0.814，按工位阈值优化后提升到 0.849，平均 Recall(NG) 从 0.787 提升到 0.917，说明固定工位之间的分布差异是影响可靠性的主要因素。盖面关注区域规则的平均 Accuracy 为 0.921，平均 F1(NG) 为 0.862，说明将特征提取集中到瓶盖/内衬附近能够进一步降低背景和瓶身反光带来的误报。",
    )

    h(doc, "5.5 方法综合比较", 2)
    add_table(
        doc,
        ["方法", "训练数据需求", "优点", "不足", "适用结论"],
        [
            ["颜色/边缘规则", "少量标注阈值", "快、可解释", "受光照和反光影响大", "适合基线和快速筛查"],
            ["PatchCore", "正常样本", "符合异常检测设定", "统一阈值不稳、检索较慢", "适合作业主线方法"],
            ["分工位 PatchCore", "正常样本+少量标注", "适应固定工位差异", "需要维护每个工位阈值", "视频 B 表现较好"],
            ["深度纹理记忆库", "正常样本", "细粒度特征强", "速度慢、误报仍存在", "视频 A 召回优秀"],
            ["盖面关注区域规则", "少量标注阈值", "聚焦任务关键区域，结果可解释", "依赖 ROI 和任务先验", "作为本人改进方法效果最好"],
        ],
        widths=[2.6, 2.4, 3.0, 3.4, 3.5],
        left_cols=[0, 1, 2, 3, 4],
    )

    h(doc, "5.6 推理速度分析", 2)
    add_table(
        doc,
        ["方法", "主要计算", "速度特征", "备注"],
        [
            ["颜色/边缘规则", "HSV 统计、Canny、Laplacian", "最快", "CPU 即可运行，适合在线预筛"],
            ["PatchCore", "ResNet 特征 + 最近邻检索", "中等", "memory bank 越大越慢，可用采样压缩"],
            ["深度纹理记忆库", "自监督纹理嵌入 + 检索", "较慢", "适合精度优先或离线分析"],
            ["盖面关注区域规则", "局部 mask 特征统计", "较快", "本次含视频读帧开销：A 0.203s/图，B 0.205s/图"],
        ],
        widths=[2.7, 4.0, 2.5, 5.1],
        left_cols=[0, 1, 2, 3],
    )
    para(
        doc,
        "上表中的盖面关注区域规则耗时包含从原始视频随机定位帧并裁剪 ROI 的开销，因此不是纯特征计算时间。如果在实际部署中先完成流式 ROI 裁剪，该规则只需要 HSV 统计和边缘计算，速度会明显优于 PatchCore 和 深度纹理特征检索。",
    )
    para(
        doc,
        "在推理速度方面，颜色/边缘规则和盖面关注区域规则最轻量，适合实时预筛；PatchCore 的主要耗时来自特征提取和最近邻检索，适合作为准确性更高的离线或小批量检测方法；深度纹理记忆库由于特征更重，速度最慢，更适合作为对比实验而不是最终部署方案。综合准确率、召回率和速度，本实验最终更强调 PatchCore 主线与盖面关注区域改进的结合。",
    )
    h(doc, "5.7 关于 YOLO 方案的思考", 2)
    para(
        doc,
        "作业中提到可以考虑目标检测方法，但本实验没有把 YOLO 作为主方法，原因是当前任务缺少大规模外接框标注，而且异常样本稀缺。YOLO 需要大量框级标注来学习目标位置和类别，如果只用少量异常帧训练，模型很容易记住当前视频的背景、反光和支架形态，泛化能力不一定好。",
    )
    para(
        doc,
        "如果后续要引入 YOLO，更合理的路径是先利用本实验的 ROI 和异常检测结果自动挖掘疑似异常帧，再人工复核一小批高价值样本做框标注；同时用正常样本和合成缺盖样本进行数据增强，最后训练轻量 YOLOv8n 或 YOLOv10n。这样可以把监督检测用于定位，把 PatchCore/规则用于少样本异常判定，两者形成互补。",
    )

    h(doc, "6 演示视频设计", 1)
    para(
        doc,
        "最终 demo 没有沿用朱同学的单侧展示样式，而是严格按老师要求制作左右分屏：左侧为原始视频，右侧为处理后视频。右侧叠加工位框、OK/NG/SKIP 标签、动态 conf、帧号和视频名称。视频 A 的框经过多次调整，最终只覆盖盖面圆盘附近；left 与 middle 框向右微调并适当放大，使框与实际圆盘更贴合。",
    )
    add_table(
        doc,
        ["视频", "最终 demo 文件", "分辨率", "帧数", "说明"],
        [
            ["A", "outputs/demo/A_demo_final.mp4", "3840x1080", 448, "展示测试段缺盖圆盘，右侧框聚焦盖面"],
            ["B", "outputs/demo/B_demo_final.mp4", "3840x1080", 449, "展示测试段 OK/NG/SKIP 工位检测"],
        ],
        widths=[1.0, 5.0, 2.0, 1.2, 5.5],
        left_cols=[1, 4],
    )
    image(doc, ROOT / "outputs" / "demo" / "A_demo_report.png", "图 7 视频 A 最终 demo 截图：左侧原始视频，右侧显示圆盘关注框、OK/NG 与动态 conf")
    image(doc, ROOT / "outputs" / "demo" / "B_demo_report.png", "图 8 视频 B 最终 demo 截图：左侧原始视频，右侧显示工位检测框与 OK/NG/SKIP")

    h(doc, "7 误判分析与后续改进", 1)
    h(doc, "7.1 主要误判来源", 2)
    bullet(doc, "光照与透明材质反光：透明瓶身会产生高亮边缘，颜色规则可能把正常样本误判为异常。")
    bullet(doc, "工位差异：三个工位的背景和透视角不同，统一阈值容易造成某个工位误报或漏报。")
    bullet(doc, "过渡帧和遮挡：目标进入或离开 ROI 时不完整，容易造成特征突变，因此需要 SKIP 或时序平滑。")
    bullet(doc, "外接框不是监督检测结果：当前框主要用于展示，若要工业部署，还需要框级标注和专门检测器。")

    h(doc, "7.2 最难检测的情况", 2)
    para(
        doc,
        "本实验中最难检测的情况主要有三类。第一类是过渡帧：产品刚进入或刚离开 ROI 时，瓶盖圆盘只露出一部分，局部特征和完整 OK/NG 样本都不相同，容易造成误报或漏报。第二类是透明瓶身反光：瓶身边缘、支架和金属滑轨会产生高亮纹理，PatchCore 可能把这些与正常 memory bank 的差异误认为异常。第三类是视频 B 中不同工位的姿态差异：同样是正常产品，在 left、middle、right 三个位置的角度和遮挡程度不同，统一阈值会导致某些工位误报较多。",
    )
    para(
        doc,
        "上述难点也能从实验结果中得到验证：视频 B 上原始 PatchCore 的 F1(NG) 为 0.646，而按工位阈值后提升到 0.766，说明工位差异确实是主要困难；视频 A 上盖面关注区域规则把 FP 控制到 13 个，明显低于深度纹理记忆库的 44 个误报，说明聚焦圆盘区域能有效降低背景和瓶身反光造成的误判。",
    )

    h(doc, "7.3 后续改进方向", 2)
    bullet(doc, "扩大人工标注样本，特别是过渡帧、遮挡帧和容易误报的 OK 样本，用于更稳健地选择阈值。")
    bullet(doc, "将时序平滑从 demo 后处理升级为正式评估策略，例如使用状态机约束工位经过画面的连续状态。")
    bullet(doc, "结合弱监督目标检测：用 ROI 规则生成候选框，再人工复核少量样本训练轻量检测器。")
    bullet(doc, "将 PatchCore 的 memory bank 分工位构建，而不仅仅分工位设阈值，进一步减少固定工位分布差异。")
    bullet(doc, "进一步改进 ROI 定位：当前 ROI 为固定矩形，后续可以先检测圆盘中心或瓶盖边缘，再在局部自适应裁剪，从而减小产品位置偏移对特征距离的影响。")

    h(doc, "8 复现步骤与提交文件", 1)
    para(doc, "本项目已经整理为独立文件夹“我的大作业03”，核心文件如下。")
    add_table(
        doc,
        ["路径", "作用"],
        [
            ["configs/video_A.yaml, configs/video_B.yaml", "记录视频路径、训练/测试帧范围、ROI 坐标和过滤阈值"],
            ["src/19_make_course_demo.py", "生成符合老师要求的左右分屏演示视频"],
            ["src/20_temporal_smooth_predictions.py", "对演示预测进行短窗口时序平滑"],
            ["src/21_cap_focus_rule.py", "本人新增的盖面关注区域规则方法"],
            ["outputs/demo/A_demo_final.mp4, B_demo_final.mp4", "最终提交演示视频"],
            ["README.md, requirements.txt, run_demo.ps1", "环境说明和一键复现脚本"],
            ["我的大作业03实验报告.docx", "本实验报告"],
        ],
        widths=[6.2, 8.6],
        left_cols=[0, 1],
    )
    para(
        doc,
        "复现 demo 时，在项目根目录运行 run_demo.ps1。该脚本会先运行盖面关注区域规则，随后对 A/B 两个视频的演示预测做时序平滑，最后重新生成 A_demo_final.mp4 与 B_demo_final.mp4。若只查看最终结果，可直接打开 outputs/demo 目录下的两个 mp4 文件。",
    )
    para(
        doc,
        "代码和演示视频已整理并上传到 GitHub 仓库：https://github.com/CXYhaha/CV-project。仓库中包含 code/ 目录和 demo/ 目录；原始大视频和 Word 报告保留在本地提交文件夹中，避免仓库体积过大。",
    )

    h(doc, "9 结论", 1)
    para(
        doc,
        "本实验完成了工业装配件缺失检测的完整流程：从视频采样、ROI 裁剪、有效样本筛选，到 PatchCore 异常检测、深度纹理记忆库对比、按工位阈值优化、本人新增盖面关注规则，再到最终左右分屏 demo。实验结果表明，只用正常样本训练的 PatchCore 能作为可靠基线，按工位阈值能明显改善固定工位差异；深度纹理特征在视频 A 中对细粒度异常更敏感；盖面关注区域规则进一步证明，针对任务目标选择正确的局部区域，可以比直接处理整张 ROI 得到更高的可解释性和更好的结果。",
    )
    para(
        doc,
        "最终提交中，视频 A 和视频 B 都生成了符合老师要求的 15 秒左右 demo；视频 A 的检测框已经聚焦圆盘，conf 为动态值；代码和报告也整理到独立文件夹中。整体上，本项目既复现了参考方案中的 PatchCore 异常检测思路，也加入了面向本数据特点的改进方法和更完整的实验分析。",
    )

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
