"""توليد تقرير المشروع كملف Word."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "Project_Report_Epidemic_ABM.docx"


def set_run_font(run, size=12, bold=False, color=None):
    run.font.name = "Arial"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def set_rtl_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.RIGHT):
    paragraph.alignment = align
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pPr = paragraph._p.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    bidi.set(qn("w:val"), "1")
    pPr.append(bidi)


def add_heading_ar(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    set_rtl_paragraph(h, WD_ALIGN_PARAGRAPH.RIGHT)
    for run in h.runs:
        set_run_font(run, size=16 if level == 1 else 14, bold=True, color=RGBColor(4, 120, 87))
    return h


def add_para(doc, text, bold=False, size=12, center=False):
    p = doc.add_paragraph()
    set_rtl_paragraph(p, WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.RIGHT)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        set_rtl_paragraph(p)
        p.clear()
        run = p.add_run(item)
        set_run_font(run, size=12)


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        set_rtl_paragraph(p, WD_ALIGN_PARAGRAPH.CENTER)
        run = p.add_run(h)
        set_run_font(run, size=11, bold=True)
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            set_rtl_paragraph(p, WD_ALIGN_PARAGRAPH.CENTER)
            run = p.add_run(str(val))
            set_run_font(run, size=11)
    doc.add_paragraph()


def build():
    OUT.parent.mkdir(exist_ok=True)
    doc = Document()

    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.right_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)

    # =========================
    # 1. صفحة الغلاف
    # =========================
    add_para(doc, "الجمهورية العربية السورية", bold=True, size=14, center=True)
    add_para(doc, "جامعة ........................", bold=True, size=13, center=True)
    add_para(doc, "كلية ........................ — قسم ........................", size=12, center=True)
    add_para(doc, "مقرر: النمذجة والمحاكاة (Modeling & Simulation)", size=12, center=True)
    for _ in range(2):
        doc.add_paragraph()

    add_para(doc, "تقرير مشروع", bold=True, size=16, center=True)
    add_para(
        doc,
        "محاكاة قائمة على الوكلاء لانتشار الأوبئة في الشبكات الاجتماعية",
        bold=True,
        size=18,
        center=True,
    )
    add_para(
        doc,
        "Agent-Based Epidemic Spread on Social Networks",
        bold=False,
        size=13,
        center=True,
    )
    for _ in range(2):
        doc.add_paragraph()

    add_para(doc, "أسماء الفريق:", bold=True, size=12, center=True)
    add_para(doc, "1) ........................", size=12, center=True)
    add_para(doc, "2) ........................", size=12, center=True)
    add_para(doc, "3) ........................", size=12, center=True)
    add_para(doc, "رقم المجموعة: ........................", size=12, center=True)
    add_para(doc, f"التاريخ: {date.today().strftime('%Y/%m/%d')}", size=12, center=True)
    add_para(doc, "المشرف: ........................", size=12, center=True)
    doc.add_page_break()

    # =========================
    # 2. المقدمة
    # =========================
    add_heading_ar(doc, "1. المقدمة", 1)
    add_heading_ar(doc, "1.1 المشكلة", 2)
    add_para(
        doc,
        "تختلف سرعة واتساع انتشار الأوبئة باختلاف بنية العلاقات الاجتماعية. النماذج التجميعية "
        "الكلاسيكية (مثل SIR المتجانس) تفترض خلطاً كاملاً بين الأفراد، وهذا لا يعكس الواقع حيث "
        "تتم العدوى عبر الجيران في شبكة اجتماعية. لذلك نحتاج نموذجاً قائماً على الوكلاء يراعي "
        "طوبولوجيا الشبكة ويسمح بمقارنة عادلة بين بنى شبكية مختلفة.",
    )
    add_heading_ar(doc, "1.2 الأهداف", 2)
    add_bullets(
        doc,
        [
            "بناء محاكاة SIR قائمة على الوكلاء (ABM) فوق شبكة اجتماعية.",
            "توليد ثلاث شبكات: عشوائية (ER)، عالم صغير (WS)، وخالية من المقياس (BA).",
            "مقارنة ديناميكيات الوباء عند تثبيت معاملات المرض وتقريب متوسط درجة الاتصال ⟨k⟩.",
            "قياس مؤشرات علمية: معدل الهجوم، ذروة الإصابة، زمن الذروة، ومدة الوباء.",
            "إجراء تحليل حساسية للمعاملات β و γ ونوع الشبكة.",
            "توفير واجهة تفاعلية عربية (Streamlit) لتشغيل التجارب وعرض النتائج.",
        ],
    )
    add_heading_ar(doc, "1.3 نطاق العمل", 2)
    add_para(
        doc,
        "يغطي المشروع محاكاة رقمية تعليمية لمقرر النمذجة والمحاكاة، وليس نظاماً وبائياً تنبؤياً "
        "للواقع الصحي. النطاق يشمل: وكيل لكل فرد، حالات S/I/R، عدوى محلية عبر الجيران، ثلاث "
        "طوبولوجيات شبكية، تجارب متكررة، مقارنة وحساسية، وواجهة تفاعلية مع تصدير النتائج.",
    )
    doc.add_page_break()

    # =========================
    # 3. تعريف النظام
    # =========================
    add_heading_ar(doc, "2. تعريف النظام وفرضياته", 1)
    add_heading_ar(doc, "2.1 حدود النظام", 2)
    add_bullets(
        doc,
        [
            "السكان مغلقون: لا ولادة ولا هجرة أثناء المحاكاة.",
            "الشبكة ثابتة وغير موجّهة طوال التجربة.",
            "المناعة دائمة بعد التعافي (لا عودة من R إلى S).",
            "المعاملان β و γ ثابتان أثناء التشغيل الواحد.",
            "الزمن متقطع بخطوات متزامنة.",
        ],
    )
    add_heading_ar(doc, "2.2 المدخلات", 2)
    add_table(
        doc,
        ["المدخل", "الرمز / الاسم", "الوصف"],
        [
            ["حجم السكان", "N", "عدد العقد / الوكلاء"],
            ["احتمال العدوى", "β", "احتمال انتقال العدوى من جار مصاب في خطوة"],
            ["احتمال التعافي", "γ", "احتمال تعافي المصاب في كل خطوة"],
            ["مصابون أوليون", "I0", "عدد المصابين عند t = 0"],
            ["نوع الشبكة", "ER / WS / BA", "طوبولوجيا العلاقات الاجتماعية"],
            ["متوسط الدرجة المستهدف", "⟨k⟩", "لجعل المقارنة بين الشبكات عادلة"],
            ["البذرة العشوائية", "seed", "لإعادة إنتاج النتائج"],
            ["التكرارات", "n_repetitions", "لتقليل أثر العشوائية"],
        ],
    )
    add_heading_ar(doc, "2.3 المخرجات", 2)
    add_bullets(
        doc,
        [
            "سلاسل زمنية لـ S(t), I(t), R(t).",
            "مؤشرات: معدل الهجوم، الذروة، زمن الذروة، مدة الوباء.",
            "رسوم الشبكة والحالات، منحنيات المقارنة، وخرائط الحساسية.",
            "ملفات CSV للتصدير من الواجهة.",
        ],
    )
    add_heading_ar(doc, "2.4 التبسيطات", 2)
    add_bullets(
        doc,
        [
            "لا أعراض كامنة (لا حالة Exposed كما في SEIR).",
            "لا تطعيم ولا تدخلات وقائية أثناء التشغيل.",
            "لا اختلاف في قابلية الإصابة بين الأفراد سوى موقعهم في الشبكة.",
            "العدوى تتم فقط عبر الحواف الموجودة؛ لا اختلاط عشوائي عام.",
        ],
    )
    doc.add_page_break()

    # =========================
    # 4. النموذج الرياضي
    # =========================
    add_heading_ar(doc, "3. النموذج الرياضي", 1)
    add_heading_ar(doc, "3.1 الحالات والرموز", 2)
    add_table(
        doc,
        ["الرمز", "المعنى"],
        [
            ["S", "قابل للإصابة (Susceptible)"],
            ["I", "مصاب وناقل (Infected)"],
            ["R", "متعافٍ وممنّع (Recovered)"],
            ["N", "إجمالي الأفراد، ويتحقق دائماً: S + I + R = N"],
            ["β", "احتمال العدوى لكل جار مصاب في خطوة زمنية"],
            ["γ", "احتمال التعافي لكل مصاب في خطوة زمنية"],
            ["k_i", "عدد الجيران المصابين للوكيل i في الخطوة الحالية"],
            ["P_i", "احتمال إصابة الوكيل i في الخطوة الحالية"],
        ],
    )
    add_heading_ar(doc, "3.2 معادلات الانتقال", 2)
    add_para(
        doc,
        "إذا كان الوكيل i في الحالة S ولديه k_i جاراً مصاباً، فإن احتمال إصابته في الخطوة هو:",
    )
    add_para(doc, "P_i = 1 − (1 − β)^k_i", bold=True, center=True)
    add_para(
        doc,
        "هذا التعبير يفترض استقلال محاولات العدوى من الجيران المصابين. إذا لم يكن لديه جيران "
        "مصابون فإن P_i = 0.",
    )
    add_para(
        doc,
        "أما التعافي: كل وكيل في الحالة I ينتقل إلى R باحتمال γ في نهاية الخطوة (ولا يتعافى "
        "المصاب الجديد في نفس خطوة إصابته).",
    )
    add_heading_ar(doc, "3.3 قاعدة التحديث", 2)
    add_bullets(
        doc,
        [
            "التحديث متزامن: تُحسب قرارات جميع الوكلاء من الحالة الحالية ثم تُطبَّق معاً.",
            "هذا يمنع اعتماد نتيجة وكيل على تحديث وكيل آخر داخل نفس الخطوة.",
        ],
    )
    add_heading_ar(doc, "3.4 مصادر النموذج", 2)
    add_bullets(
        doc,
        [
            "نموذج SIR الكلاسيكي (Kermack–McKendrick) كأساس للحالات الثلاث.",
            "نماذج الشبكات الاجتماعية: Erdős–Rényi، Watts–Strogatz، Barabási–Albert.",
            "مقاربة Agent-Based Modeling لمحاكاة التفاعلات المحلية بدل المعادلات التجميعية فقط.",
        ],
    )
    doc.add_page_break()

    # =========================
    # 5. التنفيذ
    # =========================
    add_heading_ar(doc, "4. التنفيذ", 1)
    add_heading_ar(doc, "4.1 وصف الخوارزمية", 2)
    add_para(doc, "خطوات تشغيل محاكاة واحدة:", bold=True)
    add_bullets(
        doc,
        [
            "توليد الشبكة حسب النوع والمعاملات (أو إعادة استخدام شبكة جاهزة).",
            "إنشاء وكيل لكل عقدة، وتهيئة I0 مصابين عشوائياً حسب البذرة.",
            "في كل خطوة زمنية: حساب الجيران المصابين، ثم قرارات العدوى والتعافي.",
            "تطبيق التحديثات بشكل متزامن وتسجيل S, I, R.",
            "التوقف عند انعدام المصابين أو بلوغ الحد الأقصى للخطوات.",
            "حساب المؤشرات من السجل الزمني.",
        ],
    )
    add_para(
        doc,
        "للمقارنة العادلة تُشتق معاملات الشبكات بحيث يكون متوسط الدرجة متقارباً: "
        "في ER: p ≈ ⟨k⟩/(N−1)، في WS: k ≈ ⟨k⟩، في BA: m ≈ ⟨k⟩/2.",
    )
    add_heading_ar(doc, "4.2 بنية الشيفرة", 2)
    add_table(
        doc,
        ["الملف", "الدور"],
        [
            ["main.py", "واجهة Streamlit العربية (تبويبات التشغيل والنتائج)"],
            ["app.py", "نقطة تشغيل بديلة تستدعي الواجهة"],
            ["src/agent.py", "تعريف الوكيل وحالاته الصحية"],
            ["src/network.py", "توليد الشبكات الثلاث وإحصائياتها"],
            ["src/epidemic.py", "محرك المحاكاة SIR المتزامن"],
            ["src/experiments.py", "تكرارات، مقارنة شبكات، تحليل حساسية"],
            ["src/metrics.py", "حساب مؤشرات الوباء"],
            ["src/plots.py", "الرسوم التفاعلية (Plotly)"],
            ["tests/", "اختبارات pytest للوحدات الأساسية"],
        ],
    )
    add_heading_ar(doc, "4.3 التقنيات المستخدمة", 2)
    add_bullets(
        doc,
        [
            "Python + NetworkX لتوليد الشبكات.",
            "NumPy / Pandas للحساب والبيانات.",
            "Plotly للرسوم، Streamlit للواجهة.",
            "pytest للاختبارات الآلية.",
        ],
    )
    add_heading_ar(doc, "4.4 الاختبارات والتحقق البرمجي", 2)
    add_bullets(
        doc,
        [
            "اختبارات الوكلاء والحالات.",
            "اختبارات توليد الشبكات والإحصائيات.",
            "اختبارات المحاكاة (مثل حفظ S+I+R = N).",
            "اختبارات المؤشرات الوبائية.",
        ],
    )
    add_para(doc, "تشغيل الاختبارات: pytest -v", bold=False)
    doc.add_page_break()

    # =========================
    # 6. النتائج
    # =========================
    add_heading_ar(doc, "5. النتائج", 1)
    add_heading_ar(doc, "5.1 إعدادات العرض المقترحة", 2)
    add_table(
        doc,
        ["المعامل", "قيمة مقترحة"],
        [
            ["N", "60–80"],
            ["الشبكة", "عالم صغير (Watts–Strogatz)"],
            ["β", "0.3"],
            ["γ", "0.1"],
            ["مصابون أوليون", "2"],
            ["تكرارات", "5"],
            ["البذرة", "42"],
            ["⟨k⟩ المستهدف في المقارنة", "≈ 4"],
        ],
    )
    add_heading_ar(doc, "5.2 الرسوم والجداول المتوقعة", 2)
    add_bullets(
        doc,
        [
            "رسم الشبكة ملوّناً حسب S / I / R قبل وبعد المحاكاة.",
            "منحنيات S(t), I(t), R(t) لمحاكاة واحدة أو متوسط التكرارات.",
            "جدول مقارنة الشبكات: معدل الهجوم، الذروة، زمن الذروة، متوسط الدرجة.",
            "أعمدة مقارنة المؤشرات بين ER و WS و BA.",
        ],
    )
    add_heading_ar(doc, "5.3 تحليل المخرجات", 2)
    add_para(
        doc,
        "عند تثبيت β و γ و N وتقريب ⟨k⟩، يظهر أثر الطوبولوجيا بوضوح: الشبكات ذات العناقيد "
        "(عالم صغير) أو الـ hubs (خالية من المقياس) قد تختلف في سرعة الوصول للذروة واتساع "
        "الانتشار مقارنة بالشبكة العشوائية المتجانسة نسبياً. لذلك المقارنة العادلة بالمتوسط "
        "الدرجي ضرورية حتى لا يُعزى الفرق إلى كثافة الروابط فقط.",
    )
    add_heading_ar(doc, "5.4 التحقق من الصحة", 2)
    add_bullets(
        doc,
        [
            "حفظ التوازن الحسابي: S + I + R = N في كل خطوة.",
            "عند β = 0 لا تحدث إصابات جديدة.",
            "عند γ مرتفع جداً تتقلص مدة الوباء بسرعة.",
            "تثبيت البذرة يعيد نفس المسار لنفس الإعدادات.",
            "زيادة التكرارات تقلل تذبذب المتوسطات.",
        ],
    )
    add_para(
        doc,
        "ملاحظة: يُستحسن لصق لقطات الشاشة والجداول الفعلية من الواجهة في هذا القسم بعد تشغيل "
        "التجارب النهائية للتسليم.",
    )
    doc.add_page_break()

    # =========================
    # 7. الحساسية
    # =========================
    add_heading_ar(doc, "6. تحليل الحساسية والسيناريوهات", 1)
    add_heading_ar(doc, "6.1 مسح β × γ لشبكة واحدة", 2)
    add_para(
        doc,
        "يُثبَّت نوع الشبكة و N، وتُمسَح قيم متعددة لـ β و γ مع تكرارات لكل نقطة. الناتج "
        "خريطة حرارية (heatmap) لمعدل الهجوم أو الذروة تُظهر أن زيادة β توسّع الانتشار عموماً، "
        "بينما زيادة γ تحدّ منه عبر تسريع التعافي.",
    )
    add_heading_ar(doc, "6.2 مقارنة الشبكات عبر β", 2)
    add_para(
        doc,
        "يُثبَّت γ وتُقارن الشبكات الثلاث عبر قيم β مختلفة. هذا السيناريو يوضح أي بنية أكثر "
        "حساسية لارتفاع احتمال العدوى عند نفس متوسط الدرجة تقريباً.",
    )
    add_heading_ar(doc, "6.3 أثر العوامل المهمة", 2)
    add_table(
        doc,
        ["العامل", "الأثر المتوقع"],
        [
            ["β", "رفع احتمال العدوى يزيد الذروة ومعدل الهجوم"],
            ["γ", "رفع التعافي يقلل مدة الوباء ويحدّ من الانتشار"],
            ["N", "يؤثر على استقرار الإحصاء وتفاصيل المسارات"],
            ["⟨k⟩", "زيادة الاتصال تسهّل الانتشار إذا ثبتت باقي العوامل"],
            ["نوع الشبكة", "يغيّر مسارات العدوى عبر العناقيد أو الـ hubs"],
            ["البذرة / التكرارات", "تتحكم بإعادة الإنتاج وتقليل الضوضاء العشوائية"],
        ],
    )
    doc.add_page_break()

    # =========================
    # 8. الخلاصة
    # =========================
    add_heading_ar(doc, "7. الخلاصة والتوصيات", 1)
    add_heading_ar(doc, "7.1 الخلاصة", 2)
    add_para(
        doc,
        "تم بناء نموذج قائم على الوكلاء لانتشار وباء SIR على ثلاث شبكات اجتماعية، مع واجهة "
        "تفاعلية وتجارب مقارنة وحساسية. أظهرت المنهجية أن بنية الشبكة عامل جوهري في ديناميكيات "
        "الوباء حتى عند تثبيت معاملات المرض وتقريب متوسط الدرجة.",
    )
    add_heading_ar(doc, "7.2 الدروس المستفادة", 2)
    add_bullets(
        doc,
        [
            "المنحنيات التجميعية ناتج عن تفاعل الوكلاء وليست بديلاً عن المحاكاة.",
            "المقارنة غير العادلة (درجات مختلفة) قد تضلل تفسير النتائج.",
            "العشوائية تتطلب بذرة وتكرارات عند العرض والدفاع.",
        ],
    )
    add_heading_ar(doc, "7.3 التحسينات المستقبلية", 2)
    add_bullets(
        doc,
        [
            "إضافة حالة Exposed (نموذج SEIR) أو فترة حضانة.",
            "سياسات تدخل: تباعد، تطعيم، عزل عقد عالية الدرجة.",
            "شبكات ديناميكية تتغير مع الزمن.",
            "معايرة أولية على بيانات وبائية مبسطة إن توفرت.",
        ],
    )
    doc.add_page_break()

    # =========================
    # 9. المراجع والملحق
    # =========================
    add_heading_ar(doc, "8. المراجع", 1)
    add_bullets(
        doc,
        [
            "Kermack, W. O., & McKendrick, A. G. (1927). A contribution to the mathematical theory of epidemics.",
            "Erdős, P., & Rényi, A. (1959). On random graphs.",
            "Watts, D. J., & Strogatz, S. H. (1998). Collective dynamics of ‘small-world’ networks. Nature.",
            "Barabási, A.-L., & Albert, R. (1999). Emergence of scaling in random networks. Science.",
            "NetworkX Documentation: https://networkx.org/",
            "Streamlit Documentation: https://docs.streamlit.io/",
        ],
    )

    add_heading_ar(doc, "9. ملحق الشيفرة", 1)
    add_para(
        doc,
        "يُرفق مع التسليم مجلد المشروع الكامل. أهم أوامر التشغيل:",
        bold=False,
    )
    add_para(doc, "python -m venv .venv", center=False)
    add_para(doc, ".\\.venv\\Scripts\\Activate.ps1", center=False)
    add_para(doc, "pip install -r requirements.txt", center=False)
    add_para(doc, "streamlit run main.py", center=False)
    add_para(doc, "pytest -v", center=False)
    add_para(
        doc,
        "يمكن إرفاق مقتطفات مختارة من: src/epidemic.py (قانون العدوى والتحديث المتزامن)، "
        "src/network.py (comparable_parameters)، وsrc/experiments.py (compare_networks / "
        "sensitivity_analysis) كملحق مطبوع إن طلب المشرف ذلك.",
    )

    add_para(
        doc,
        "نهاية التقرير — يُرجى تعبئة أسماء الفريق ورقم المجموعة والجامعة قبل التسليم.",
        bold=True,
        center=True,
    )

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
