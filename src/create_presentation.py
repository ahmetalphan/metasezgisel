"""Koyu/kurumsal ve modern tasarımlı Türkçe PowerPoint sunumu üretim modülü."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Kurumsal Koyu Tema Renkleri
C_BG = RGBColor(0x0B, 0x13, 0x2B)          # Ana koyu lacivert zemin
C_CARD = RGBColor(0x13, 0x1E, 0x3A)        # Kart zemini
C_CARD_ALT = RGBColor(0x18, 0x26, 0x47)    # Alternatif kart/satır zemini
C_BORDER = RGBColor(0x23, 0x35, 0x54)      # İnce çerçeve
C_CYAN = RGBColor(0x00, 0xD4, 0xFF)        # NSGA-II / Ana vurgu
C_AMBER = RGBColor(0xFF, 0x9F, 0x1C)       # MOPSO / İkincil vurgu
C_EMERALD = RGBColor(0x10, 0xB9, 0x81)     # Markowitz / Pozitif vurgu
C_PURPLE = RGBColor(0xA7, 0x8B, 0xFA)      # Üçüncül vurgu
C_WHITE = RGBColor(0xF1, 0xF5, 0xF9)       # Ana metin
C_SILVER = RGBColor(0xCB, 0xD5, 0xE1)      # İkincil metin
C_MUTED = RGBColor(0x94, 0xA3, 0xB8)       # Soluk metin / alt bilgi

FONT_MAIN = "Calibri"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def _set_slide_bg(slide, color: RGBColor = C_BG) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    border_color: Optional[RGBColor] = None,
    border_width_pt: float = 1.0,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_width_pt)
    else:
        shape.line.fill.background()
    return shape


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: float = 14,
    bold: bool = False,
    color: RGBColor = C_WHITE,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    font_name: str = FONT_MAIN,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: List[Tuple[str, str]],
    font_size: float = 13.0,
    bullet_color: RGBColor = C_CYAN,
    space_after_pt: float = 7.0,
) -> None:
    """Kalın başlık + açıklama biçiminde düzenli madde listesi ekler."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after_pt)
        p.line_spacing = 1.18

        r_dot = p.add_run()
        r_dot.text = "▸ "
        r_dot.font.name = FONT_MAIN
        r_dot.font.size = Pt(font_size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = bullet_color

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_MAIN
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = C_WHITE

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_MAIN
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = C_SILVER


def _add_header_and_footer(
    slide,
    kicker: str,
    title: str,
    slide_num: int,
    total_slides: int,
    accent: RGBColor = C_CYAN,
) -> None:
    """Tüm içerik slaytlarında tutarlı kurumsal üst başlık ve alt bilgi oluşturur."""
    # Üst ince vurgu şeridi
    _add_rect(slide, 0.0, 0.0, 13.333, 0.07, accent, rounded=False)

    # Kicker
    _add_textbox(slide, 0.60, 0.24, 10.0, 0.28, kicker.upper(), font_size=10.5, bold=True, color=accent)
    # Ana başlık
    _add_textbox(slide, 0.60, 0.50, 12.1, 0.55, title, font_size=24, bold=True, color=C_WHITE)
    # İnce ayırıcı çizgi
    _add_rect(slide, 0.60, 1.10, 12.13, 0.02, C_BORDER, rounded=False)

    # Alt bilgi
    _add_rect(slide, 0.60, 7.05, 12.13, 0.015, C_BORDER, rounded=False)
    _add_textbox(
        slide,
        0.60,
        7.10,
        9.5,
        0.30,
        "BIST 30 Çok Amaçlı Finansal Portföy Optimizasyonu  |  NSGA-II vs. MOPSO",
        font_size=9.5,
        color=C_MUTED,
    )
    _add_textbox(
        slide,
        11.2,
        7.10,
        1.53,
        0.30,
        f"{slide_num} / {total_slides}",
        font_size=9.5,
        bold=True,
        color=C_MUTED,
        align=PP_ALIGN.RIGHT,
    )


def _add_picture_fit(
    slide,
    image_path: Path,
    left: float,
    top: float,
    max_width: float,
    max_height: float,
) -> None:
    """Görüntüyü en-boy oranını koruyarak verilen dikdörtgen alana ortalayarak yerleştirir."""
    with Image.open(image_path) as img:
        img_w, img_h = img.size
    aspect = img_w / img_h
    box_aspect = max_width / max_height

    if aspect >= box_aspect:
        w = max_width
        h = w / aspect
    else:
        h = max_height
        w = h * aspect

    x = left + (max_width - w) / 2.0
    y = top + (max_height - h) / 2.0
    slide.shapes.add_picture(str(image_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _style_table(
    table,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float],
    font_size: float = 11.5,
    highlight_col: Optional[int] = None,
) -> None:
    """Kurumsal koyu temalı PowerPoint tablosunu biçimlendirir."""
    for idx, w in enumerate(col_widths):
        table.columns[idx].width = Inches(w)

    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_CYAN

    for r_idx, row_vals in enumerate(rows, start=1):
        row_bg = C_CARD if r_idx % 2 == 1 else C_CARD_ALT
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            if c_idx == 0:
                r.font.bold = True
                r.font.color.rgb = C_WHITE
            elif highlight_col is not None and c_idx == highlight_col:
                r.font.bold = True
                if "NSGA-II" in val:
                    r.font.color.rgb = C_CYAN
                elif "MOPSO" in val:
                    r.font.color.rgb = C_AMBER
                else:
                    r.font.color.rgb = C_EMERALD
            else:
                r.font.color.rgb = C_SILVER


def create_presentation(
    summary_path: str | Path = "results/optimization_summary.json",
    output_path: str | Path = "BIST30_Portfoy_Optimizasyonu_Sunum.pptx",
) -> Path:
    """optimization_summary.json ve 300 DPI grafiklerden 11 slaytlık Türkçe sunum üretir."""
    summary_file = Path(summary_path)
    if not summary_file.exists():
        raise FileNotFoundError(f"Özet dosyası bulunamadı: {summary_file}. Önce main.py çalıştırın.")

    with open(summary_file, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    ds = data["dataset"]
    exp = data["experiment"]
    bench = data["benchmark"]
    nsga = data["algorithms"]["NSGA-II"]
    mopso = data["algorithms"]["MOPSO"]
    charts = {k: Path(v) for k, v in data["charts"].items()}

    speedup = nsga["runtime_sec"] / max(mopso["runtime_sec"], 1e-9)
    faster_algo = "MOPSO" if mopso["runtime_sec"] < nsga["runtime_sec"] else "NSGA-II"
    speedup_disp = speedup if faster_algo == "MOPSO" else (1.0 / speedup)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]
    total_slides = 11

    # =========================================================================
    # SLAYT 1: KAPAK SLAYDI
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s1)

    # Modern sol vurgu sütunu ve dekoratif geometrik şeritler
    _add_rect(s1, 0.0, 0.0, 0.28, 7.5, C_CYAN, rounded=False)
    _add_rect(s1, 0.28, 0.0, 0.07, 7.5, C_AMBER, rounded=False)
    _add_rect(s1, 9.6, 0.0, 3.733, 7.5, RGBColor(0x0E, 0x18, 0x36), rounded=False)
    _add_rect(s1, 9.6, 0.0, 0.025, 7.5, C_BORDER, rounded=False)

    # Üst etiket rozeti
    _add_rect(s1, 0.95, 1.05, 4.4, 0.42, C_CARD, border_color=C_CYAN, border_width_pt=1.2)
    _add_textbox(
        s1,
        1.05,
        1.10,
        4.2,
        0.34,
        "METASEZGİSEL OPTİMİZASYON & KANTİTATİF FİNANS",
        font_size=10.5,
        bold=True,
        color=C_CYAN,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Ana başlık
    _add_textbox(
        s1,
        0.95,
        1.78,
        8.2,
        1.85,
        "BIST 30 Üzerinde\nÇok Amaçlı Finansal\nPortföy Optimizasyonu",
        font_size=38,
        bold=True,
        color=C_WHITE,
    )

    # Alt başlık
    _add_textbox(
        s1,
        0.95,
        4.15,
        8.1,
        0.95,
        "Markowitz Modern Portföy Teorisi Çerçevesinde NSGA-II ve MOPSO\nMetasezgisel Algoritmalarının Bilimsel Performans Karşılaştırması",
        font_size=16.5,
        color=C_SILVER,
    )

    # Ayırıcı vurgu çubuğu
    _add_rect(s1, 0.95, 5.32, 3.4, 0.06, C_EMERALD, rounded=False)

    # Alt meta bilgi
    _add_textbox(
        s1,
        0.95,
        5.62,
        8.1,
        1.1,
        f"Veri Seti: {ds['n_assets']} Likit BIST 30 Hissesi  |  Dönem: {ds['start_date']} – {ds['end_date']} ({ds['trading_days']} İşlem Günü)\n"
        f"Deneysel Protokol: Popülasyon = {exp['pop_size']}  |  İterasyon = {exp['n_generations']}  |  Referans: Analitik Markowitz (SLSQP)",
        font_size=12.0,
        color=C_MUTED,
    )

    # Sağ panel: Öne Çıkan Sayısal Özet Kartları
    _add_textbox(s1, 10.0, 0.95, 2.9, 0.4, "PROJE ÖNE ÇIKANLARI", font_size=11.5, bold=True, color=C_MUTED)
    cover_kpis = [
        ("NSGA-II Teorik HV", f"%{nsga['hv_ratio_to_analytical'] * 100:.2f}", "Analitik Markowitz sınırına uyum", C_CYAN),
        ("MOPSO Hız Avantajı", f"{speedup_disp:.2f}x", f"{mopso['runtime_sec']:.2f} sn vs. {nsga['runtime_sec']:.2f} sn", C_AMBER),
        ("Maksimum Sharpe", f"{nsga['max_sharpe']['sharpe_ratio']:.3f}", f"Getiri %{nsga['max_sharpe']['expected_return']*100:.1f} | Risk %{nsga['max_sharpe']['risk_std']*100:.1f}", C_EMERALD),
        ("Min Varyans Riski", f"%{nsga['min_variance']['risk_std']*100:.2f}", "En düşük tekil hisseden %27 daha az risk", C_PURPLE),
    ]
    for idx, (lbl, val, sub, col) in enumerate(cover_kpis):
        y_top = 1.50 + idx * 1.38
        _add_rect(s1, 10.0, y_top, 2.85, 1.18, C_CARD, border_color=C_BORDER, border_width_pt=1.0)
        _add_rect(s1, 10.0, y_top, 0.08, 1.18, col, rounded=False)
        _add_textbox(s1, 10.22, y_top + 0.10, 2.5, 0.25, lbl, font_size=10.5, bold=True, color=C_MUTED)
        _add_textbox(s1, 10.22, y_top + 0.36, 2.5, 0.44, val, font_size=24, bold=True, color=col)
        _add_textbox(s1, 10.22, y_top + 0.84, 2.5, 0.28, sub, font_size=9.2, color=C_SILVER)

    # =========================================================================
    # SLAYT 2: YÖNETİCİ ÖZETİ
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s2)
    _add_header_and_footer(s2, "Yönetici Özeti", "Araştırmanın Amacı ve Temel Performans Bulguları", 2, total_slides)

    # 4 Üst KPI Kartı
    kpi_cards = [
        ("VERİ KAPSAMI", f"{ds['n_assets']} Hisse", f"{ds['trading_days']} günlük BIST 30 verisi", C_PURPLE),
        ("NSGA-II KALİTE LİDERİ", f"{nsga['hypervolume']:.5f}", f"Teorik Markowitz HV'nin %{nsga['hv_ratio_to_analytical']*100:.2f}'si", C_CYAN),
        ("MOPSO HIZ LİDERİ", f"{mopso['runtime_sec']:.2f} sn", f"NSGA-II'den {speedup_disp:.2f}x daha hızlı", C_AMBER),
        ("OPTİMAL SHARPE ORANI", f"{nsga['max_sharpe']['sharpe_ratio']:.3f}", f"%{nsga['max_sharpe']['expected_return']*100:.1f} getiri / %{nsga['max_sharpe']['risk_std']*100:.1f} risk", C_EMERALD),
    ]
    for i, (k_lbl, k_val, k_sub, k_col) in enumerate(kpi_cards):
        x = 0.60 + i * 3.10
        _add_rect(s2, x, 1.38, 2.88, 1.48, C_CARD, border_color=C_BORDER)
        _add_rect(s2, x, 1.38, 2.88, 0.07, k_col, rounded=False)
        _add_textbox(s2, x + 0.16, 1.54, 2.56, 0.25, k_lbl, font_size=10.0, bold=True, color=C_MUTED)
        _add_textbox(s2, x + 0.16, 1.82, 2.56, 0.52, k_val, font_size=26, bold=True, color=k_col)
        _add_textbox(s2, x + 0.16, 2.40, 2.56, 0.36, k_sub, font_size=10.5, color=C_SILVER)

    # İki alt özet kartı
    _add_rect(s2, 0.60, 3.12, 5.92, 3.68, C_CARD, border_color=C_BORDER)
    _add_textbox(s2, 0.85, 3.28, 5.4, 0.38, "Temel Bilimsel Bulgular", font_size=16, bold=True, color=C_CYAN)
    _add_bullets(
        s2,
        0.85,
        3.74,
        5.45,
        2.95,
        [
            ("Yüksek Yakınsama:", f"Her iki metasezgisel de analitik Markowitz etkin sınırına %99'un üzerinde Hypervolume uyumu (NSGA-II: %{nsga['hv_ratio_to_analytical']*100:.2f}, MOPSO: %{mopso['hv_ratio_to_analytical']*100:.2f}) sağladı."),
            ("Kalite vs. Hız Ödünleşimi:", f"NSGA-II daha düşük IGD ({nsga['igd']:.5f} vs. {mopso['igd']:.5f}) ve daha homojen Spacing ({nsga['spacing']:.5f}) sunarken; MOPSO {speedup_disp:.2f}x daha hızlı çalıştı."),
            ("Çeşitlendirme Kazancı:", f"En düşük oynaklıklı tekil hisse (THYAO: %31.97) yerine optimal Min Varyans portföyü ile risk %{nsga['min_variance']['risk_std']*100:.2f} seviyesine indirildi."),
        ],
        font_size=12.5,
        bullet_color=C_CYAN,
    )

    _add_rect(s2, 6.81, 3.12, 5.92, 3.68, C_CARD, border_color=C_BORDER)
    _add_textbox(s2, 7.06, 3.28, 5.4, 0.38, "Finansal ve Pratik Çıkarımlar", font_size=16, bold=True, color=C_AMBER)
    _add_bullets(
        s2,
        7.06,
        3.74,
        5.45,
        2.95,
        [
            ("Sektörel Konsantrasyon Dengesi:", "Max Sharpe portföyü 4 düşük korelasyonlu sektöre (Savunma, Enerji, Bankacılık, Perakende) odaklandı: ASELS, TUPRS, GARAN ve BIMAS."),
            ("Tutarlı Varlık Seçimi:", "Farklı arama mekanizmalarına sahip NSGA-II ve MOPSO, en iyi Sharpe noktasında aynı 4 ana hisseyi neredeyse özdeş oranlarla seçti."),
            ("Karar Verici Esnekliği:", "Tek bir çalıştırmada ~150 Pareto-optimal portföy üretilerek muhafazakâr, dengeli ve agresif yatırımcılara hazır menü sunuldu."),
        ],
        font_size=12.5,
        bullet_color=C_AMBER,
    )

    # =========================================================================
    # SLAYT 3: PROBLEM TANIMI (MARKOWITZ)
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s3)
    _add_header_and_footer(s3, "Problem Tanımı", "Markowitz Modern Portföy Teorisi ve Çok Amaçlı Formülasyon", 3, total_slides)

    # Sol Kart: Matematiksel Model
    _add_rect(s3, 0.60, 1.38, 6.20, 5.42, C_CARD, border_color=C_BORDER)
    _add_textbox(s3, 0.85, 1.56, 5.7, 0.38, "Matematiksel Optimizasyon Modeli", font_size=16.5, bold=True, color=C_CYAN)

    # Formül kutusu 1: Amaçlar
    _add_rect(s3, 0.85, 2.08, 5.70, 1.55, C_CARD_ALT, border_color=C_CYAN, border_width_pt=1.0)
    _add_textbox(
        s3,
        1.02,
        2.16,
        5.36,
        1.40,
        "Çift Amaçlı Hedef Fonksiyonları:\n"
        "  •  Minimizasyon (Risk / Varyans):   min  f₁(w) = √( wᵀ · Σ · w )\n"
        "  •  Maksimizasyon (Beklenen Getiri):  max  f₂(w) = wᵀ · μ  (≡ min -wᵀ · μ)\n"
        "  •  Risk-Getiri Performansı (Sharpe):  S(w) = (wᵀ · μ − R_f) / √(wᵀ · Σ · w)",
        font_size=12.5,
        color=C_WHITE,
    )

    # Formül kutusu 2: Kısıtlar
    _add_rect(s3, 0.85, 3.82, 5.70, 1.25, C_CARD_ALT, border_color=C_EMERALD, border_width_pt=1.0)
    _add_textbox(
        s3,
        1.02,
        3.90,
        5.36,
        1.10,
        "Portföy Kısıtları (Simpleks Uzayı):\n"
        "  •  Tam Yatırım (Bütçe) Kısıtı:   ∑ᵢ₌₁ᴺ wᵢ = 1\n"
        "  •  Açığa Satış Yasağı (Long-Only):   0 ≤ wᵢ ≤ 1,   ∀ i ∈ {1, …, 20}",
        font_size=12.5,
        color=C_WHITE,
    )

    _add_textbox(
        s3,
        0.85,
        5.26,
        5.70,
        1.35,
        "Notasyon:  w ∈ ℝ²⁰ portföy ağırlık vektörünü, μ ∈ ℝ²⁰ yıllıklandırılmış beklenen "
        "getiri vektörünü (252 işlem günü), Σ ∈ ℝ²⁰ˣ²⁰ yıllıklandırılmış kovaryans matrisini "
        "ve R_f = %0 risksiz faiz oranını temsil eder.",
        font_size=11.5,
        color=C_MUTED,
    )

    # Sağ Kart: Neden Çok Amaçlı Metasezgiseller?
    _add_rect(s3, 7.08, 1.38, 5.65, 5.42, C_CARD, border_color=C_BORDER)
    _add_textbox(s3, 7.33, 1.56, 5.15, 0.38, "Neden Çok Amaçlı Metasezgiseller?", font_size=16.5, bold=True, color=C_AMBER)
    _add_bullets(
        s3,
        7.33,
        2.10,
        5.15,
        4.45,
        [
            ("Çatışan Amaçlar:", "Yüksek beklenen getiri kaçınılmaz olarak daha yüksek portföy oynaklığı gerektirir; tek bir 'mutlak en iyi' çözüm yerine Pareto Etkin Sınırı aranır."),
            ("Tek Koşuda Tüm Cephe:", "Klasik ağırlıklandırılmış toplam yöntemleri her risk seviyesi için ayrı çözüm gerektirirken, NSGA-II ve MOPSO tek çalıştırmada tüm cepheyi yakalar."),
            ("Gerçek Dünya Genişletilebilirliği:", "Kardinalite kısıtı (en fazla K hisse), minimum işlem tutarı, sektör tavanı veya dışbükey olmayan CVaR gibi kısıtlarda klasik QP çözücüler zorlanır; metasezgiseller kolayca uyarlanır."),
            ("Bilimsel Doğrulama:", "Bu çalışmada konveks Markowitz problemi, analitik SLSQP çözümüyle birebir kıyaslanarak metasezgisellerin yakınsama doğruluğu nesnel biçimde ölçülmüştür."),
        ],
        font_size=12.5,
        bullet_color=C_AMBER,
        space_after_pt=10.0,
    )

    # =========================================================================
    # SLAYT 4: VERİ SETİ (BIST 30)
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s4)
    _add_header_and_footer(s4, "Veri Seti & Ön İşleme", "BIST 30 Hisse Senedi Evreni ve İstatistiksel Profil", 4, total_slides)

    # Sol panel: Veri kartı
    _add_rect(s4, 0.60, 1.35, 3.85, 5.48, C_CARD, border_color=C_BORDER)
    _add_textbox(s4, 0.80, 1.52, 3.45, 0.36, "Veri Hazırlama Süreci", font_size=15.0, bold=True, color=C_CYAN)
    _add_bullets(
        s4,
        0.80,
        1.96,
        3.45,
        4.70,
        [
            ("Kaynak:", "Yahoo Finance (yfinance) düzeltilmiş günlük kapanış fiyatları."),
            ("Zaman Aralığı:", f"{ds['start_date']} – {ds['end_date']} ({ds['trading_days']} işlem günü, son 3 yıl)."),
            ("Kapsam:", "10 farklı sektörden 20 yüksek likiditeli BIST 30 hissesi (Bankacılık, Savunma, Enerji, Perakende, Holding, Ulaştırma, Telekom, Otomotiv, Sanayi, GYO)."),
            ("Temizlik & Önbellek:", "Eksik veri kontrolü, ffill/bfill hizalama ve results/ altına CSV/JSON önbellekleme."),
            ("Öne Çıkan Gözlem:", "Bankacılık hisseleri kendi içinde yüksek korelasyonlu iken, ASELS ve TUPRS düşük korelasyonla güçlü çeşitlendirme sunar."),
        ],
        font_size=11.3,
        bullet_color=C_CYAN,
        space_after_pt=7.0,
    )

    # Sağ panel: Grafik 4
    _add_rect(s4, 4.65, 1.35, 8.08, 5.48, C_CARD, border_color=C_BORDER)
    if charts["dataset_overview"].exists():
        _add_picture_fit(s4, charts["dataset_overview"], 4.75, 1.43, 7.88, 5.32)

    # =========================================================================
    # SLAYT 5: KULLANILAN METASEZGİSELLER (NSGA-II & MOPSO)
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s5)
    _add_header_and_footer(s5, "Metodoloji", "Kullanılan Metasezgisel Algoritmalar: NSGA-II ve MOPSO", 5, total_slides)

    # NSGA-II Kartı
    _add_rect(s5, 0.60, 1.36, 5.92, 4.48, C_CARD, border_color=C_CYAN, border_width_pt=1.3)
    _add_rect(s5, 0.60, 1.36, 5.92, 0.54, RGBColor(0x0D, 0x2B, 0x45), rounded=False)
    _add_textbox(s5, 0.82, 1.43, 5.5, 0.38, "Algoritma 1: NSGA-II (Deb et al., 2002)", font_size=16, bold=True, color=C_CYAN)
    _add_bullets(
        s5,
        0.82,
        2.06,
        5.48,
        3.65,
        [
            ("Paradigma:", "Evrimsel / Genetik Algoritma tabanlı çok amaçlı arama."),
            ("Baskılanmayan Sıralama:", "Popülasyonu Pareto üstünlüğüne göre katmanlara (F₁, F₂, …) ayırır; elitist (μ + λ) çevresel seçim uygular."),
            ("Yığılma Mesafesi:", "Aynı Pareto katmanındaki çözümleri amaç uzayındaki boşluklara göre sıralayarak cephe çeşitliliğini korur."),
            ("Genetik Operatörler:", "İkili turnuva seçimi, SBX çaprazlama (p_c = 0.9, η_c = 15) ve polinom mutasyon (p_m = 1/N, η_m = 20)."),
            ("Güçlü Yönü:", "Pareto cephesi boyunca çok yüksek hassasiyetli yerel iyileştirme ve homojen yayılım sağlar."),
        ],
        font_size=12.0,
        bullet_color=C_CYAN,
        space_after_pt=7.0,
    )

    # MOPSO Kartı
    _add_rect(s5, 6.81, 1.36, 5.92, 4.48, C_CARD, border_color=C_AMBER, border_width_pt=1.3)
    _add_rect(s5, 6.81, 1.36, 5.92, 0.54, RGBColor(0x33, 0x24, 0x12), rounded=False)
    _add_textbox(s5, 7.03, 1.43, 5.5, 0.38, "Algoritma 2: MOPSO (Coello Coello et al., 2004)", font_size=16, bold=True, color=C_AMBER)
    _add_bullets(
        s5,
        7.03,
        2.06,
        5.48,
        3.65,
        [
            ("Paradigma:", "Parçacık Sürü Optimizasyonu (Swarm Intelligence) tabanlı arama."),
            ("Harici Pareto Arşivi:", "Baskılanmayan çözümleri harici bir arşivde saklar; arşiv dolduğunda yığılma mesafesi en düşük çözümleri budar."),
            ("Lider Seçimi (gbest):", "Her parçacık için arşivden yığılma mesafesi ağırlıklı turnuva ile seyrek bölgelerdeki liderler seçilir."),
            ("Hız & Konum Dinamiği:", "Doğrusal azalan eylemsizlik (w: 0.72 → 0.35), bilişsel/sosyal katsayılar (c₁ = c₂ = 1.5) ve azalan türbülans mutasyonu."),
            ("Güçlü Yönü:", "Vektörize matris güncellemeleri sayesinde son derece hızlı çalışır ve ilk iterasyonlarda hızla etkin bölgeye yönelir."),
        ],
        font_size=12.0,
        bullet_color=C_AMBER,
        space_after_pt=7.0,
    )

    # Alt ortak kısıt bandı
    _add_rect(s5, 0.60, 6.02, 12.13, 0.82, C_CARD_ALT, border_color=C_EMERALD, border_width_pt=1.0)
    _add_textbox(
        s5,
        0.84,
        6.10,
        11.65,
        0.66,
        "Ortak Kısıt Yönetimi (Simpleks Onarım Operatörü):  Her iki algoritmada da yeni üretilen aday çözümler "
        "wᵢ ← max(0, wᵢ) ile negatif değerlerden arındırılır ve wᵢ ← wᵢ / ∑wⱼ normalizasyonuyla "
        "∑wᵢ = 1, 0 ≤ wᵢ ≤ 1 kısıtlarını %100 kesinlikle sağlar.",
        font_size=12.0,
        color=C_WHITE,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # =========================================================================
    # SLAYT 6: DENEYSEL KURULUM VE METRİKLER
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s6)
    _add_header_and_footer(s6, "Deneysel Tasarım", "Adil Kıyaslama Protokolü ve Değerlendirme Metrikleri", 6, total_slides)

    # Sol: Deney Parametreleri Tablosu
    _add_textbox(s6, 0.60, 1.32, 5.8, 0.36, "Deneysel Konfigürasyon (Birebir Eşit Bütçe)", font_size=15.0, bold=True, color=C_CYAN)
    tbl_shape = s6.shapes.add_table(9, 2, Inches(0.60), Inches(1.75), Inches(5.85), Inches(4.95))
    _style_table(
        tbl_shape.table,
        headers=["Parametre", "Değer / Ayar"],
        rows=[
            ["Popülasyon / Sürü Boyutu", f"{exp['pop_size']} birey / parçacık"],
            ["İterasyon / Nesil Sayısı", f"{exp['n_generations']} nesil"],
            ["Toplam Amaç Değerlendirmesi", f"{exp['n_evaluations']:,} (Her iki algoritma için eşit)".replace(",", ".")],
            ["Başlangıç Popülasyonu", "Ortak karma Dirichlet + köşe matrisi (X₀)"],
            ["Rastgelelik Tohumu (Seed)", f"{exp['seed']} (Tekrarlanabilir deney)"],
            ["Risksiz Faiz Oranı (R_f)", f"%{exp['risk_free_rate']*100:.1f} (Nominal getiri/risk bazlı)"],
            ["Analitik Referans", "SLSQP Kuadratik Optimizasyon (80 nokta)"],
            ["HV Referans Noktası", f"Risk: %{bench['reference_point_risk']*100:.2f}, Getiri: %{bench['reference_point_return']*100:.2f}"],
        ],
        col_widths=[2.75, 3.10],
        font_size=11.0,
    )

    # Sağ: Değerlendirme Metrikleri
    _add_rect(s6, 6.75, 1.35, 5.98, 5.40, C_CARD, border_color=C_BORDER)
    _add_textbox(s6, 7.00, 1.52, 5.5, 0.36, "Bilimsel Performans Metrikleri", font_size=15.0, bold=True, color=C_EMERALD)
    _add_bullets(
        s6,
        7.00,
        2.02,
        5.50,
        4.60,
        [
            ("Hypervolume (HV) ↑:", "Pareto cephesi ile ortak referans noktası arasındaki kesin 2B alanı ölçer. Hem yakınsamayı hem de cephe yayılımını tek sayıda birleştiren altın standart metriktir."),
            ("Teorik HV Oranı (%) ↑:", "Algoritmanın elde ettiği HV'nin analitik Markowitz HV'sine oranıdır (%100 = kusursuz teorik sınır)."),
            ("IGD (Inverted Generational Distance) ↓:", "Analitik Markowitz cephesindeki her noktanın algoritmanın ürettiği en yakın çözüme ortalama uzaklığıdır."),
            ("Spacing (Schott Metriği) ↓:", "Ardışık Pareto çözümleri arasındaki mesafelerin standart sapmasını ölçer; düşük değer daha düzgün dağılım demektir."),
            ("Finansal Portföy Metrikleri:", "Maksimum Sharpe Oranı portföyü, Minimum Varyans portföyü ve çalışma süresi (sn)."),
        ],
        font_size=11.8,
        bullet_color=C_EMERALD,
        space_after_pt=8.5,
    )

    # =========================================================================
    # SLAYT 7: SONUÇLAR 1 — PARETO FRONT KARŞILAŞTIRMASI
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s7)
    _add_header_and_footer(s7, "Deneysel Sonuçlar • 1/3", "Pareto Front Karşılaştırması: Risk vs. Beklenen Getiri", 7, total_slides)

    _add_rect(s7, 0.55, 1.28, 9.05, 5.56, C_CARD, border_color=C_BORDER)
    if charts["pareto_front"].exists():
        _add_picture_fit(s7, charts["pareto_front"], 0.62, 1.34, 8.91, 5.44)

    # Sağ analiz sütunu
    _add_rect(s7, 9.80, 1.28, 2.95, 5.56, C_CARD, border_color=C_CYAN, border_width_pt=1.0)
    _add_textbox(s7, 9.98, 1.44, 2.60, 0.36, "Grafik Analizi", font_size=14.5, bold=True, color=C_CYAN)
    _add_bullets(
        s7,
        9.98,
        1.88,
        2.62,
        4.85,
        [
            ("Sınır Uyumu:", "NSGA-II ve MOPSO cepheleri, kesikli yeşil Teorik Markowitz eğrisiyle neredeyse üst üste örtüşmektedir."),
            ("Çeşitlendirme Gücü:", "Tüm bireysel hisseler Pareto cephesinin belirgin biçimde altında kalarak portföy çeşitlendirmesinin üstünlüğünü kanıtlar."),
            ("Min Varyans:", f"NSGA-II %{nsga['min_variance']['risk_std']*100:.2f} risk ile %{nsga['min_variance']['expected_return']*100:.2f} getiri sunar."),
            ("Max Sharpe:", f"NSGA-II {nsga['max_sharpe']['sharpe_ratio']:.3f}, MOPSO {mopso['max_sharpe']['sharpe_ratio']:.3f} Sharpe oranına ulaşır."),
        ],
        font_size=11.0,
        bullet_color=C_CYAN,
        space_after_pt=9.0,
    )

    # =========================================================================
    # SLAYT 8: SONUÇLAR 2 — MAX SHARPE AĞIRLIK DAĞILIMLARI
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s8)
    _add_header_and_footer(s8, "Deneysel Sonuçlar • 2/3", "Maksimum Sharpe Portföyü Hisse Ağırlık Dağılımları", 8, total_slides)

    _add_rect(s8, 0.55, 1.26, 12.23, 4.46, C_CARD, border_color=C_BORDER)
    if charts["max_sharpe_weights"].exists():
        _add_picture_fit(s8, charts["max_sharpe_weights"], 0.63, 1.32, 12.07, 4.34)

    # Alt yorum şeridi (3 sütunlu özet)
    insights_s8 = [
        ("Dört Sektörlü Optimal Yapı", "Savunma (ASELS), Enerji (TUPRS), Bankacılık (GARAN) ve Perakende (BIMAS) hisseleri toplam ağırlığın >%98'ini oluşturur.", C_CYAN),
        ("Yüksek Algoritma Tutarlılığı", "NSGA-II (%44.6 ASELS, %26.3 TUPRS, %17.1 GARAN, %11.9 BIMAS) ile MOPSO (%46.9, %25.7, %16.3, %9.9) aynı çekirdeğe yakınsar.", C_AMBER),
        ("Düşük Korelasyon Avantajı", "Dört hisse arasındaki düşük korelasyon sayesinde %55.6 beklenen getiri yalnızca %28.5 oynaklıkla (Sharpe 1.955) elde edilir.", C_EMERALD),
    ]
    for i, (h_t, b_t, col) in enumerate(insights_s8):
        x = 0.55 + i * 4.15
        _add_rect(s8, x, 5.86, 3.93, 1.04, C_CARD_ALT, border_color=C_BORDER)
        _add_rect(s8, x, 5.86, 0.08, 1.04, col, rounded=False)
        _add_textbox(s8, x + 0.16, 5.92, 3.68, 0.28, h_t, font_size=11.0, bold=True, color=col)
        _add_textbox(s8, x + 0.16, 6.20, 3.68, 0.66, b_t, font_size=9.7, color=C_SILVER)

    # =========================================================================
    # SLAYT 9: SONUÇLAR 3 — PERFORMANS, HYPERVOLUME VE HIZ
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s9)
    _add_header_and_footer(s9, "Deneysel Sonuçlar • 3/3", "Hypervolume Yakınsama, Çalışma Süresi ve Metrik Karşılaştırması", 9, total_slides)

    _add_rect(s9, 0.55, 1.26, 9.25, 5.62, C_CARD, border_color=C_BORDER)
    if charts["performance_comparison"].exists():
        _add_picture_fit(s9, charts["performance_comparison"], 0.62, 1.32, 9.11, 5.50)

    # Sağ değerlendirme paneli
    _add_rect(s9, 9.98, 1.26, 2.80, 5.62, C_CARD, border_color=C_AMBER, border_width_pt=1.0)
    _add_textbox(s9, 10.15, 1.42, 2.46, 0.36, "Kıyaslama Özeti", font_size=14.5, bold=True, color=C_AMBER)
    _add_bullets(
        s9,
        10.15,
        1.86,
        2.48,
        4.90,
        [
            ("Yakınsama Hızı (Nesil):", "NSGA-II ~60. nesilde teorik HV'nin %99.7'sine ulaşarak çok hızlı olgunlaşır."),
            ("İşlem Hızı (Saniye):", f"MOPSO vektörize hız güncellemeleriyle {mopso['runtime_sec']:.2f} sn'de bitirerek {speedup_disp:.2f}x daha hızlıdır."),
            ("Cephe Kalitesi:", f"NSGA-II, IGD'de %{((mopso['igd']-nsga['igd'])/mopso['igd'])*100:.0f} daha düşük hata ile analitik sınıra daha yakındır."),
            ("Arşiv Kapsamı:", "MOPSO harici arşivi tam kapasitede (150 çözüm) doldurur."),
        ],
        font_size=10.8,
        bullet_color=C_AMBER,
        space_after_pt=9.5,
    )

    # =========================================================================
    # SLAYT 10: YATIRIMCI PROFİLLERİNE GÖRE PORTFÖY KARŞILAŞTIRMASI
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s10)
    _add_header_and_footer(s10, "Portföy Stratejileri", "Yatırımcı Risk Profillerine Göre Optimal Portföy Tablosu", 10, total_slides)

    def _top_holdings_str(weights_dict: Dict[str, float], top_k: int = 3) -> str:
        items = list(weights_dict.items())[:top_k]
        return ", ".join([f"{k} %{v*100:.0f}" for k, v in items])

    tbl10_shape = s10.shapes.add_table(7, 7, Inches(0.60), Inches(1.42), Inches(12.13), Inches(3.85))
    _style_table(
        tbl10_shape.table,
        headers=[
            "Strateji & Algoritma",
            "Beklenen Getiri",
            "Risk (Volatilite)",
            "Varyans (σ²)",
            "Sharpe Oranı",
            "Aktif Hisse (≥%1)",
            "En Büyük 3 Ağırlık",
        ],
        rows=[
            [
                "Min Varyans — NSGA-II",
                f"%{nsga['min_variance']['expected_return']*100:.2f}",
                f"%{nsga['min_variance']['risk_std']*100:.2f}",
                f"{nsga['min_variance']['variance']:.4f}",
                f"{nsga['min_variance']['sharpe_ratio']:.3f}",
                f"{nsga['min_variance']['n_active_assets']}",
                _top_holdings_str(nsga["min_variance"]["weights"]),
            ],
            [
                "Min Varyans — MOPSO",
                f"%{mopso['min_variance']['expected_return']*100:.2f}",
                f"%{mopso['min_variance']['risk_std']*100:.2f}",
                f"{mopso['min_variance']['variance']:.4f}",
                f"{mopso['min_variance']['sharpe_ratio']:.3f}",
                f"{mopso['min_variance']['n_active_assets']}",
                _top_holdings_str(mopso["min_variance"]["weights"]),
            ],
            [
                "Max Sharpe — NSGA-II",
                f"%{nsga['max_sharpe']['expected_return']*100:.2f}",
                f"%{nsga['max_sharpe']['risk_std']*100:.2f}",
                f"{nsga['max_sharpe']['variance']:.4f}",
                f"{nsga['max_sharpe']['sharpe_ratio']:.3f}",
                f"{nsga['max_sharpe']['n_active_assets']}",
                _top_holdings_str(nsga["max_sharpe"]["weights"]),
            ],
            [
                "Max Sharpe — MOPSO",
                f"%{mopso['max_sharpe']['expected_return']*100:.2f}",
                f"%{mopso['max_sharpe']['risk_std']*100:.2f}",
                f"{mopso['max_sharpe']['variance']:.4f}",
                f"{mopso['max_sharpe']['sharpe_ratio']:.3f}",
                f"{mopso['max_sharpe']['n_active_assets']}",
                _top_holdings_str(mopso["max_sharpe"]["weights"]),
            ],
            [
                "Max Getiri — NSGA-II",
                f"%{nsga['max_return']['expected_return']*100:.2f}",
                f"%{nsga['max_return']['risk_std']*100:.2f}",
                f"{nsga['max_return']['variance']:.4f}",
                f"{nsga['max_return']['sharpe_ratio']:.3f}",
                f"{nsga['max_return']['n_active_assets']}",
                _top_holdings_str(nsga["max_return"]["weights"]),
            ],
            [
                "Max Getiri — MOPSO",
                f"%{mopso['max_return']['expected_return']*100:.2f}",
                f"%{mopso['max_return']['risk_std']*100:.2f}",
                f"{mopso['max_return']['variance']:.4f}",
                f"{mopso['max_return']['sharpe_ratio']:.3f}",
                f"{mopso['max_return']['n_active_assets']}",
                _top_holdings_str(mopso["max_return"]["weights"]),
            ],
        ],
        col_widths=[2.25, 1.35, 1.35, 1.15, 1.15, 1.38, 3.50],
        font_size=10.5,
    )

    # 3 Yatırımcı Profili Kartı (Alt kısım)
    profiles = [
        ("Muhafazakâr Profil (Min Varyans)", "9–10 hisseye yayılmış geniş çeşitlendirme ile oynaklığı %23.3 seviyesinde tutar; sermaye korumaya odaklanır.", C_EMERALD),
        ("Dengeli Profil (Max Sharpe)", "Birim risk başına en yüksek getiriyi (Sharpe ~1.95) 4 düşük korelasyonlu sektör lideriyle yakalar.", C_CYAN),
        ("Agresif Profil (Max Getiri)", "Tekil en yüksek tarihsel getiriye (%75.7 ASELS) yoğunlaşır; ancak risk %43.7'ye yükselir.", C_AMBER),
    ]
    for idx, (pt, pb, pc) in enumerate(profiles):
        x = 0.60 + idx * 4.13
        _add_rect(s10, x, 5.50, 3.88, 1.32, C_CARD, border_color=pc, border_width_pt=1.0)
        _add_textbox(s10, x + 0.16, 5.60, 3.56, 0.30, pt, font_size=12.0, bold=True, color=pc)
        _add_textbox(s10, x + 0.16, 5.94, 3.56, 0.80, pb, font_size=10.5, color=C_SILVER)

    # =========================================================================
    # SLAYT 11: SONUÇ VE ÖNERİLER
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    _set_slide_bg(s11)
    _add_header_and_footer(s11, "Sonuç & Yol Haritası", "Genel Değerlendirme, Algoritma Seçim Rehberi ve Gelecek Çalışmalar", 11, total_slides)

    # Sol Kart: Karar Rehberi
    _add_rect(s11, 0.60, 1.38, 5.92, 4.46, C_CARD, border_color=C_CYAN, border_width_pt=1.1)
    _add_textbox(s11, 0.85, 1.56, 5.42, 0.38, "Hangi Algoritma Ne Zaman Tercih Edilmeli?", font_size=15.5, bold=True, color=C_CYAN)
    _add_bullets(
        s11,
        0.85,
        2.06,
        5.42,
        3.62,
        [
            ("NSGA-II Önerilen Senaryolar:", "Kurumsal portföy komiteleri, haftalık/aylık yeniden dengeleme ve yüksek kesinlik gerektiren analizler (Teorik HV %99.97, en iyi IGD ve Max Sharpe)."),
            ("MOPSO Önerilen Senaryolar:", f"Düşük gecikmeli karar destek sistemleri, çoklu senaryo simülasyonları (Monte Carlo stres testi) ve hızlı prototipleme ({speedup_disp:.2f}x hız avantajı, %{mopso['hv_ratio_to_analytical']*100:.2f} HV)."),
            ("Hibrit Yaklaşım Fırsatı:", "İlk fazda MOPSO ile hızlı küresel keşif yapılıp, son fazda NSGA-II veya yerel arama ile hassas ince ayar uygulanması her iki dünyanın avantajını birleştirebilir."),
        ],
        font_size=12.0,
        bullet_color=C_CYAN,
        space_after_pt=10.0,
    )

    # Sağ Kart: Gelecek Çalışmalar
    _add_rect(s11, 6.81, 1.38, 5.92, 4.46, C_CARD, border_color=C_EMERALD, border_width_pt=1.1)
    _add_textbox(s11, 7.06, 1.56, 5.42, 0.38, "Gelecek Çalışmalar ve Genişletme Önerileri", font_size=15.5, bold=True, color=C_EMERALD)
    _add_bullets(
        s11,
        7.06,
        2.06,
        5.42,
        3.62,
        [
            ("Gerçekçi Piyasa Kısıtları:", "Kardinalite kısıtı (ör. tam K=6 hisse), alım-satım işlem maliyetleri ve hisse bazlı üst ağırlık sınırı (ör. wᵢ ≤ %25) eklenmesi."),
            ("Alternatif Risk Ölçütleri:", "Varyans yerine kuyruk riskini yakalayan CVaR (Conditional Value-at-Risk) ve yarı-varyans (semi-variance) ile 3 amaçlı optimizasyon."),
            ("Örneklem Dışı Doğrulama (Backtesting):", "Kayan pencere (rolling-window) yaklaşımıyla gerçek piyasa koşullarında gerçekleşen Sharpe ve maksimum düşüş (Max Drawdown) testi."),
            ("Yeni Metasezgiseller:", "MOEA/D, SPEA2 ve NSGA-III algoritmalarının kıyaslama havuzuna dahil edilmesi."),
        ],
        font_size=12.0,
        bullet_color=C_EMERALD,
        space_after_pt=9.0,
    )

    # Kapanış bannerı
    _add_rect(s11, 0.60, 6.02, 12.13, 0.80, C_CARD_ALT, border_color=C_BORDER)
    _add_textbox(
        s11,
        0.85,
        6.12,
        11.63,
        0.60,
        "Teşekkürler  |  Tüm kaynak kodlar, önbelleğe alınmış BIST 30 verileri ve 300 DPI grafikler proje deposunda eksiksiz ve tekrarlanabilir biçimde sunulmuştur.",
        font_size=12.5,
        bold=True,
        color=C_WHITE,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    out = Path(output_path)
    prs.save(str(out))
    return out


if __name__ == "__main__":
    path = create_presentation()
    print(f"Sunum oluşturuldu: {path}")
