
import os
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable
)


# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

REPORT_FOLDER = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_FOLDER, exist_ok=True)


# =====================================
# HELPER FUNCTION
# =====================================

def safe_text(value):

    if value is None or value == "":
        return "Not available"

    return escape(str(value))


# =====================================
# PDF REPORT GENERATOR
# =====================================

def generate_verification_report(report_data):

    evidence_id = report_data.get(
        "evidence_id", "unknown"
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    report_filename = (
        f"TRUSTVAULT_Report_{evidence_id}_{timestamp}.pdf"
    )

    report_path = os.path.join(
        REPORT_FOLDER,
        report_filename
    )

    # =================================
    # DOCUMENT SETTINGS
    # =================================

    document = SimpleDocTemplate(
        report_path,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TrustVaultTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=28,
        textColor=colors.HexColor("#287BA5"),
        alignment=TA_CENTER,
        spaceAfter=5
    )

    subtitle_style = ParagraphStyle(
        "TrustVaultSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=18,
        alignment=TA_CENTER,
        spaceAfter=15
    )

    heading_style = ParagraphStyle(
        "TrustVaultHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#287BA5"),
        spaceBefore=12,
        spaceAfter=7
    )

    normal_style = ParagraphStyle(
        "TrustVaultNormal",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        alignment=TA_LEFT,
        splitLongWords=1,
        wordWrap="CJK"
    )

    cell_style = ParagraphStyle(
        "TrustVaultCell",
        parent=normal_style,
        fontSize=8,
        leading=11,
        splitLongWords=1,
        wordWrap="CJK"
    )

    header_style = ParagraphStyle(
        "TrustVaultHeader",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.white
    )

    footer_style = ParagraphStyle(
        "TrustVaultFooter",
        parent=normal_style,
        fontSize=9,
        alignment=TA_CENTER,
        textColor=colors.grey
    )

    story = []

    # =================================
    # REPORT TITLE
    # =================================

    story.append(
        Paragraph("TRUSTVAULT", title_style)
    )

    story.append(
        Paragraph(
            "Digital Evidence Verification Report",
            subtitle_style
        )
    )

    story.append(
        HRFlowable(
            width="100%",
            thickness=1.5,
            color=colors.HexColor("#287BA5"),
            spaceAfter=15
        )
    )

    # =================================
    # 1. VERIFICATION INFORMATION
    # =================================

    story.append(
        Paragraph(
            "1. Verification Information",
            heading_style
        )
    )

    verification_data = [
        [
            Paragraph("Field", header_style),
            Paragraph("Value", header_style)
        ],
        [
            Paragraph("Evidence ID", cell_style),
            Paragraph(safe_text(evidence_id), cell_style)
        ],
        [
            Paragraph("Registered Filename", cell_style),
            Paragraph(
                safe_text(
                    report_data.get("registered_filename")
                ),
                cell_style
            )
        ],
        [
            Paragraph("Submitted Filename", cell_style),
            Paragraph(
                safe_text(
                    report_data.get("submitted_filename")
                ),
                cell_style
            )
        ],
        [
            Paragraph("Verification Time", cell_style),
            Paragraph(
                safe_text(
                    report_data.get("verified_at")
                ),
                cell_style
            )
        ],
        [
            Paragraph("Verification Result", cell_style),
            Paragraph(
                safe_text(
                    report_data.get("verification_status")
                ),
                cell_style
            )
        ]
    ]

    verification_table = Table(
        verification_data,
        colWidths=[48 * mm, 125 * mm],
        repeatRows=1
    )

    verification_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#287BA5")),

            ("BACKGROUND", (0, 1), (-1, -1),
             colors.HexColor("#EEF4F7")),

            ("GRID", (0, 0), (-1, -1),
             0.5, colors.grey),

            ("VALIGN", (0, 0), (-1, -1), "TOP"),

            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
        ])
    )

    story.append(verification_table)

    # =================================
    # 2. SHA-256 HASH COMPARISON
    # =================================

    story.append(
        Paragraph(
            "2. SHA-256 Hash Comparison",
            heading_style
        )
    )

    hash_data = [
        [
            Paragraph("Hash Type", header_style),
            Paragraph("SHA-256 Value", header_style)
        ],
        [
            Paragraph("Registered Hash", cell_style),
            Paragraph(
                safe_text(
                    report_data.get("registered_hash")
                ),
                cell_style
            )
        ],
        [
            Paragraph("Submitted Hash", cell_style),
            Paragraph(
                safe_text(
                    report_data.get("submitted_hash")
                ),
                cell_style
            )
        ]
    ]

    hash_table = Table(
        hash_data,
        colWidths=[48 * mm, 125 * mm],
        repeatRows=1
    )

    hash_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#287BA5")),

            ("GRID", (0, 0), (-1, -1),
             0.5, colors.grey),

            ("VALIGN", (0, 0), (-1, -1), "TOP"),

            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
        ])
    )

    story.append(hash_table)

    # =================================
    # 3. SECURITY VERIFICATION
    # =================================

    story.append(
        Paragraph(
            "3. Security Verification",
            heading_style
        )
    )

    security_data = [
        [
            Paragraph("Security Check", header_style),
            Paragraph("Result", header_style)
        ],
        [
            Paragraph("Digital Signature", cell_style),
            Paragraph(
                safe_text(
                    report_data.get("signature_status")
                ),
                cell_style
            )
        ],
        [
            Paragraph("Video Integrity", cell_style),
            Paragraph(
                safe_text(
                    report_data.get("integrity_status")
                ),
                cell_style
            )
        ]
    ]

    security_table = Table(
        security_data,
        colWidths=[75 * mm, 98 * mm],
        repeatRows=1
    )

    security_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#287BA5")),

            ("GRID", (0, 0), (-1, -1),
             0.5, colors.grey),

            ("VALIGN", (0, 0), (-1, -1), "TOP"),

            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
        ])
    )

    story.append(security_table)

    # =================================
    # 4. AUDIT & CHECKPOINT SECURITY
    # =================================

    story.append(
        Paragraph(
            "4. Audit & Checkpoint Security",
            heading_style
        )
    )

    audit_data = [
        [
            Paragraph("Security Check", header_style),
            Paragraph("Result", header_style)
        ],
        [
            Paragraph("Audit Hash Chain", cell_style),
            Paragraph(
                safe_text(
                    report_data.get(
                        "audit_chain_status",
                        "NOT CHECKED"
                    )
                ),
                cell_style
            )
        ],
        [
            Paragraph("Digital Checkpoint", cell_style),
            Paragraph(
                safe_text(
                    report_data.get(
                        "checkpoint_status",
                        "NOT CHECKED"
                    )
                ),
                cell_style
            )
        ]
    ]

    audit_table = Table(
        audit_data,
        colWidths=[75 * mm, 98 * mm],
        repeatRows=1
    )

    audit_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#287BA5")),

            ("GRID", (0, 0), (-1, -1),
             0.5, colors.grey),

            ("VALIGN", (0, 0), (-1, -1), "TOP"),

            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
        ])
    )

    story.append(audit_table)

    # =================================
    # FOOTER
    # =================================

    story.append(Spacer(1, 15 * mm))

    story.append(
        Paragraph(
            "This report was generated by TRUSTVAULT "
            "to document the result of digital evidence verification.",
            footer_style
        )
    )

    story.append(Spacer(1, 5 * mm))

    story.append(
        Paragraph(
            "<i>TRUSTVAULT | Digital Evidence Protection System</i>",
            footer_style
        )
    )

    # =================================
    # GENERATE PDF
    # =================================

    document.build(story)

    print("\nVERIFICATION REPORT GENERATED")
    print("Report:", report_path)

    return report_path
