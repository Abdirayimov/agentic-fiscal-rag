"""Generate the synthetic clean-room law corpus.

This writes ``.docx`` documents that *imitate the structure* of consolidated
tax-code articles (article headings as Word heading styles, rate tables as real
Word tables) WITHOUT reproducing any real legislative text. Article numbers,
wording and rates are invented for the reference implementation — they are not
the actual Tax Code of any jurisdiction.

For each document it emits three artifacts from one in-code source of truth:

* ``<name>.docx``        — the document the ingestion layer parses.
* ``<name>.meta.json``   — curated sidecar: effective-date / version / domain
  per article (in production these come from amendment metadata; in the MVP
  they are hand-curated, exactly as the architecture prescribes).
* ``<name>.golden.json`` — the "gold standard" annotation the quality gate
  checks parsing accuracy against.

The corpus deliberately contains **two versions of two articles** (the VAT-rate
article and the income-tax-rate article) so the effective-date post-filter has
something real to do.

Run:  ``python corpus/generate_corpus.py``
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document
from docx.shared import Pt

OPEN_ENDED = "9999-12-31"
HERE = Path(__file__).resolve().parent
DOCX_DIR = HERE / "docx"
GOLDEN_DIR = HERE / "golden"


@dataclass
class Article:
    """One synthetic article (with an optional 2-column rate table)."""

    modda: str
    title: str
    bob: str
    domain: str
    version: str
    valid_from: str
    valid_to: str
    body: list[str]
    # rows of (param_key, value, human_readable_note)
    table: list[tuple[str, float, str]] = field(default_factory=list)
    # marker appended to the heading for non-current versions, so the join key
    # is unique even when two versions share a `modda`.
    version_note: str = ""

    @property
    def heading(self) -> str:
        base = f"{self.modda}-modda. {self.title}"
        return f"{base} ({self.version_note})" if self.version_note else base


# --------------------------------------------------------------------------- #
# QQS (VAT) domain — the "source" transfer domain: crisp, low-ambiguity.
# --------------------------------------------------------------------------- #
QQS: list[Article] = [
    Article(
        "248",
        "Qo'shilgan qiymat solig'i to'lovchilari",
        "55-bob",
        "qqs",
        "v2020",
        "2020-01-01",
        OPEN_ENDED,
        [
            "Qo'shilgan qiymat solig'i to'lovchilari deb tovarlarni (xizmatlarni) "
            "realizatsiya qilish bo'yicha aylanmani amalga oshiruvchi yuridik "
            "shaxslar va yakka tartibdagi tadbirkorlar e'tirof etiladi.",
            "Soliq to'lovchi sifatida ro'yxatga olish ushbu bobda belgilangan "
            "tartibda amalga oshiriladi.",
        ],
    ),
    Article(
        "250",
        "Soliq to'lovchi sifatida majburiy ro'yxatga olish chegarasi",
        "55-bob",
        "qqs",
        "v2022",
        "2022-01-01",
        OPEN_ENDED,
        [
            "Soliq solinadigan aylanma miqdori bir moliyaviy yil davomida quyidagi "
            "chegaradan oshib ketgan taqdirda, soliq to'lovchi majburiy ravishda "
            "ro'yxatga olinadi."
        ],
        table=[("royxat_chegarasi_som", 1_000_000_000, "majburiy ro'yxat chegarasi, so'm")],
    ),
    Article(
        "256",
        "Soliq solinadigan aylanma",
        "56-bob",
        "qqs",
        "v2020",
        "2020-01-01",
        OPEN_ENDED,
        [
            "Soliq solinadigan aylanma tovarlarni (xizmatlarni) realizatsiya qilish "
            "bo'yicha aylanmani hamda soliq to'lovchi tomonidan amalga oshirilgan "
            "boshqa aylanmalarni o'z ichiga oladi."
        ],
    ),
    Article(
        "257",
        "Soliq bazasi",
        "56-bob",
        "qqs",
        "v2020",
        "2020-01-01",
        OPEN_ENDED,
        [
            "Soliq bazasi realizatsiya qilinayotgan tovarlar (xizmatlar) qiymati "
            "asosida, ushbu soliqni hisobga olmagan holda aniqlanadi.",
            "Soliq bazasiga aksiz solig'i summasi (aksiz osti tovarlari bo'yicha) kiritiladi.",
        ],
    ),
    Article(
        "258",
        "Qo'shilgan qiymat solig'i stavkasi",
        "56-bob",
        "qqs",
        "v2023",
        "2023-01-01",
        OPEN_ENDED,
        [
            "Qo'shilgan qiymat solig'i stavkasi soliq bazasiga nisbatan quyidagi "
            "miqdorda belgilanadi."
        ],
        table=[("stavka_foiz", 12.0, "QQS stavkasi, foizda")],
    ),
    Article(  # prior redaction — same modda, earlier validity, higher rate
        "258",
        "Qo'shilgan qiymat solig'i stavkasi",
        "56-bob",
        "qqs",
        "v2019",
        "2019-10-01",
        "2022-12-31",
        [
            "Qo'shilgan qiymat solig'i stavkasi soliq bazasiga nisbatan quyidagi "
            "miqdorda belgilanadi."
        ],
        table=[("stavka_foiz", 15.0, "QQS stavkasi, foizda")],
        version_note="2019-2022 tahriri",
    ),
    Article(
        "260",
        "Nol darajali stavka qo'llaniladigan aylanmalar",
        "56-bob",
        "qqs",
        "v2020",
        "2020-01-01",
        OPEN_ENDED,
        [
            "Tovarlarni eksport qilish bo'yicha aylanmalar nol darajali stavka "
            "bo'yicha soliqqa tortiladi."
        ],
        table=[("stavka_foiz", 0.0, "nol darajali stavka, foizda")],
    ),
    Article(
        "263",
        "Qo'shilgan qiymat solig'idan ozod etilgan aylanmalar",
        "57-bob",
        "qqs",
        "v2021",
        "2021-01-01",
        OPEN_ENDED,
        [
            "Tibbiy xizmatlar, ta'lim xizmatlari va moliyaviy xizmatlar bo'yicha "
            "ayrim aylanmalar qo'shilgan qiymat solig'idan ozod etiladi."
        ],
    ),
    Article(
        "266",
        "Hisobvaraq-faktura",
        "58-bob",
        "qqs",
        "v2021",
        "2021-01-01",
        OPEN_ENDED,
        [
            "Soliq to'lovchi tovarlarni realizatsiya qilishda elektron "
            "hisobvaraq-fakturani rasmiylashtirishi shart."
        ],
    ),
    Article(
        "269",
        "Soliqni hisobga olish (zachyot)",
        "58-bob",
        "qqs",
        "v2021",
        "2021-01-01",
        OPEN_ENDED,
        [
            "Soliq to'lovchi olingan tovarlar (xizmatlar) bo'yicha to'langan soliq "
            "summasini hisobga olish huquqiga ega."
        ],
    ),
]

# --------------------------------------------------------------------------- #
# Ish haqi (payroll / income tax) domain — the "target" transfer domain:
# higher interpretive ambiguity (deductions, agents, thresholds).
# --------------------------------------------------------------------------- #
ISH_HAQI: list[Article] = [
    Article(
        "371",
        "Jismoniy shaxslardan olinadigan daromad solig'i to'lovchilari",
        "70-bob",
        "ish_haqi",
        "v2020",
        "2020-01-01",
        OPEN_ENDED,
        [
            "Jismoniy shaxslardan olinadigan daromad solig'i to'lovchilari deb "
            "O'zbekiston Respublikasi rezidentlari va norezidentlari e'tirof "
            "etiladi."
        ],
    ),
    Article(
        "373",
        "Soliq solinadigan daromad",
        "70-bob",
        "ish_haqi",
        "v2020",
        "2020-01-01",
        OPEN_ENDED,
        [
            "Soliq solinadigan daromad mehnat shartnomasi bo'yicha olingan ish "
            "haqi va unga tenglashtirilgan to'lovlarni o'z ichiga oladi."
        ],
    ),
    Article(
        "381",
        "Daromad solig'i stavkasi",
        "71-bob",
        "ish_haqi",
        "v2019",
        "2019-01-01",
        OPEN_ENDED,
        ["Jismoniy shaxslardan olinadigan daromad solig'i yagona stavka bo'yicha hisoblanadi."],
        table=[("stavka_foiz", 12.0, "daromad solig'i yagona stavkasi, foizda")],
    ),
    Article(  # prior redaction — pre-2019 progressive top rate (synthetic)
        "381",
        "Daromad solig'i stavkasi",
        "71-bob",
        "ish_haqi",
        "v2018",
        "2018-01-01",
        "2018-12-31",
        [
            "Jismoniy shaxslardan olinadigan daromad solig'i progressiv shkala "
            "bo'yicha hisoblanadi; yuqori marja stavkasi quyidagicha."
        ],
        table=[("stavka_foiz", 22.5, "yuqori marja stavkasi, foizda")],
        version_note="2018 tahriri",
    ),
    Article(
        "387",
        "Daromad solig'i bo'yicha imtiyozlar",
        "71-bob",
        "ish_haqi",
        "v2021",
        "2021-01-01",
        OPEN_ENDED,
        [
            "Ayrim toifadagi jismoniy shaxslarning daromadlari, shu jumladan "
            "alohida ijtimoiy to'lovlar, soliqdan ozod etiladi."
        ],
    ),
    Article(
        "389",
        "Soliq agentlari tomonidan soliqni ushlab qolish",
        "71-bob",
        "ish_haqi",
        "v2020",
        "2020-01-01",
        OPEN_ENDED,
        [
            "Soliq agentlari to'lov manbaida soliqni hisoblab chiqaradi, ushlab "
            "qoladi va byudjetga o'tkazadi."
        ],
    ),
    Article(
        "390",
        "Soliqni byudjetga to'lash muddatlari",
        "71-bob",
        "ish_haqi",
        "v2020",
        "2020-01-01",
        OPEN_ENDED,
        [
            "Soliq agenti ushlab qolingan soliqni daromad to'langan oydan keyingi "
            "oyning belgilangan sanasidan kechiktirmay byudjetga o'tkazadi."
        ],
    ),
    Article(
        "403",
        "Ijtimoiy soliq to'lovchilari",
        "72-bob",
        "ish_haqi",
        "v2020",
        "2020-01-01",
        OPEN_ENDED,
        [
            "Ijtimoiy soliq to'lovchilari deb ish beruvchi yuridik shaxslar va "
            "yakka tartibdagi tadbirkorlar e'tirof etiladi."
        ],
    ),
    Article(
        "405",
        "Ijtimoiy soliq stavkasi",
        "72-bob",
        "ish_haqi",
        "v2023",
        "2023-01-01",
        OPEN_ENDED,
        [
            "Ijtimoiy soliq ish haqi va unga tenglashtirilgan to'lovlar fondiga "
            "nisbatan quyidagi stavka bo'yicha hisoblanadi."
        ],
        table=[("stavka_foiz", 12.0, "ijtimoiy soliq stavkasi, foizda")],
    ),
    Article(
        "408",
        "Majburiy individual jamg'arib boriladigan badallar",
        "72-bob",
        "ish_haqi",
        "v2022",
        "2022-01-01",
        OPEN_ENDED,
        [
            "Xodimning jamg'arib boriladigan pensiya hisobvarag'iga badal uning "
            "soliq solinadigan daromadiga nisbatan hisoblanadi."
        ],
        table=[("badal_foiz", 0.1, "majburiy jamg'arma badali, foizda")],
    ),
]


def _add_article(doc: Document, art: Article) -> None:
    """Render one article into the docx: heading style + body + rate table."""
    doc.add_heading(art.heading, level=2)
    for para in art.body:
        doc.add_paragraph(para)
    if art.table:
        # A real Word table: "Parametr | Qiymat | Izoh". The ingestion lifts
        # column 0 -> key, column 1 -> float value, never embedding it as prose.
        table = doc.add_table(rows=1, cols=3)
        hdr = table.rows[0].cells
        hdr[0].text, hdr[1].text, hdr[2].text = "Parametr", "Qiymat", "Izoh"
        for key, value, note in art.table:
            cells = table.add_row().cells
            cells[0].text = key
            cells[1].text = f"{value:g}"
            cells[2].text = note


def _write_doc(name: str, title: str, articles: list[Article]) -> None:
    DOCX_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    doc = Document()
    doc.styles["Normal"].font.size = Pt(11)
    doc.add_heading(title, level=0)
    for art in articles:
        _add_article(doc, art)
    docx_path = DOCX_DIR / f"{name}.docx"
    doc.save(str(docx_path))

    # Curated sidecar: heading -> effective-date / version / domain metadata.
    sidecar = {
        art.heading: {
            "modda": art.modda,
            "title": art.title,
            "bob": art.bob,
            "domain": art.domain,
            "version": art.version,
            "valid_from": art.valid_from,
            "valid_to": art.valid_to,
        }
        for art in articles
    }
    (DOCX_DIR / f"{name}.meta.json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Golden annotation for the quality gate.
    golden = {
        "source": f"{name}.docx",
        "n_articles": len(articles),
        "articles": [
            {
                "heading": art.heading,
                "modda": art.modda,
                "version": art.version,
                "table_params": {k: v for k, v, _ in art.table},
            }
            for art in articles
        ],
    }
    (GOLDEN_DIR / f"{name}.golden.json").write_text(
        json.dumps(golden, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {docx_path}  ({len(articles)} articles)")


def main() -> None:
    _write_doc("qqs", "Soliq qonunchiligi — Qo'shilgan qiymat solig'i (sintetik)", QQS)
    _write_doc(
        "ish_haqi",
        "Soliq qonunchiligi — Ish haqi va daromad solig'i (sintetik)",
        ISH_HAQI,
    )
    print("corpus generated.")


if __name__ == "__main__":
    main()
