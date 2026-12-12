# SIR Network Simulation

**محاكاة انتشار الأوبئة على الشبكات الاجتماعية**

مشروع مقرر **النمذجة والمحاكاة** — نموذج SIR قائم على الوكلاء (Agent-Based) فوق ثلاث شبكات اجتماعية:
إردوش–ريني (Erdős–Rényi)، واتس–ستروغاتز (Watts–Strogatz / عالم صغير)، وباراباسي–ألبرت (Barabási–Albert / خالية من المقياس).

**Agent-based SIR epidemic simulation on ER, Watts–Strogatz, and Barabási–Albert networks**, built with Python, Streamlit, NetworkX and Plotly.

Repository: [https://github.com/khjo4/sir-network-simulation](https://github.com/khjo4/sir-network-simulation)

> كل فرد = وكيل مستقل. العدوى تتم عبر الجيران فقط، ومنحنيات SIR ناتج عن المحاكاة وليست بديلاً عنها.

---

## الفكرة

كيف تختلف ديناميكيات الوباء بين:

1. شبكة عشوائية
2. شبكة عالم صغير
3. شبكة خالية من المقياس

عند تثبيت معاملات المرض وتقريب متوسط درجة الاتصال؟

---

## النموذج باختصار

| الرمز | المعنى |
|-------|--------|
| N | عدد الأفراد |
| β | احتمال انتقال العدوى من جار مصاب |
| γ | احتمال التعافي في كل خطوة |

\[
P_i = 1 - (1-\beta)^{k_i}
\]

- التحديث **متزامن**
- المصاب الجديد لا يتعافى في نفس الخطوة
- المتعافي لا يُصاب مجدداً
- دائماً: S + I + R = N

---

## هيكل المشروع

```
sir-network-simulation/
├── app.py               # نقطة التشغيل (تشغّل main.py)
├── main.py              # الواجهة التفاعلية (ملف واحد + تبويبات)
├── src/                 # منطق المحاكاة
│   ├── agent.py         # الوكيل وحالاته
│   ├── network.py       # توليد الشبكات الثلاث
│   ├── epidemic.py      # محرك المحاكاة
│   ├── experiments.py   # تكرارات ومقارنة وحساسية
│   ├── metrics.py       # مؤشرات الوباء
│   ├── plots.py         # الرسوم
│   └── fonts.py         # خط Cairo المضمّن
├── tests/               # اختبارات pytest
├── scripts/             # توليد أمثلة وتقرير
├── outputs/             # نتائج التصدير
├── assets/              # الأيقونة والخطوط
├── requirements.txt
└── README.md
```

---

## التشغيل

**المتطلبات:** Python 3.10 أو أحدث، و [Git](https://git-scm.com/) (أو نزّل المشروع كملف ZIP).

### 1) الحصول على المشروع

```bash
git clone https://github.com/khjo4/sir-network-simulation.git
cd sir-network-simulation
```

أو بدون Git: افتح [صفحة المشروع](https://github.com/khjo4/sir-network-simulation) ← زر **Code** ← **Download ZIP** ← فك الضغط ← ادخل مجلد `sir-network-simulation-main`.

### 2) إنشاء البيئة الافتراضية وتثبيت المكتبات

**ويندوز (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

إذا منع PowerShell تفعيل البيئة (execution policy)، استخدم بدلاً منه `.venv\Scripts\activate.bat` في موجه الأوامر CMD، أو شغّل الأوامر مباشرة عبر `.venv\Scripts\python.exe`.

**لينكس و macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3) تشغيل التطبيق

```bash
streamlit run app.py
```

ثم افتح المتصفح على: [http://localhost:8501](http://localhost:8501)
(عادةً يفتح المتصفح تلقائياً.)

لإيقاف التطبيق: اضغط `Ctrl + C` في نافذة الأوامر.

### 4) تشغيل الاختبارات

```bash
python -m pytest
```

اختياري — توليد ملفات أمثلة في مجلد `outputs/`:

```bash
python scripts/generate_examples.py
```

إذا ظهر خطأ `app.py` غير موجود أو صفحة فاضية، تأكد أنك داخل مجلد المشروع `sir-network-simulation` وأن البيئة الافتراضية مفعّلة والمكتبات مثبّتة.

---

## تجربة سريعة للعرض

| المعامل | قيمة مقترحة |
|---------|-------------|
| N | 60–80 |
| الشبكة | عالم صغير |
| β | 0.3 |
| γ | 0.1 |
| مصابون أوليون | 2 |
| تكرارات | 5 |
| البذرة | 42 |

ثم قارن الشبكات الثلاث من تبويب **مقارنة الشبكات**.

---

## الفرق عن SIR التقليدي

| هذا المشروع (ABM) | SIR التجميعي |
|-------------------|--------------|
| وكيل لكل فرد | معادلات للمجاميع فقط |
| عدوى عبر الجيران | خلط متجانس |
| الشبكة مهمة | لا شبكة |

---

## القيود

- مناعة دائمة بعد التعافي
- β و γ ثابتتان أثناء التشغيل
- شبكة ثابتة غير موجّهة
- النتائج عشوائية → استخدم البذرة والتكرارات

---

## ملاحظات للدفاع

- اشرح قانون \(P_i = 1-(1-\beta)^{k_i}\)
- وضّح التحديث المتزامن
- بيّن لماذا نقارب متوسط الدرجة عند المقارنة
- اعرض اختلافاً واحداً واضحاً بين الشبكات (مثلاً سرعة الذروة)

---

## إعداد الطالبة

**خديجة خليل الصالح** — Khadeja Al-Saleh
