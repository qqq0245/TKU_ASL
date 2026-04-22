from __future__ import annotations

import csv
import json
import ssl
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LIT_ROOT = ROOT / "literature"
PDF_DIR = LIT_ROOT / "papers" / "pdf"
META_DIR = LIT_ROOT / "papers" / "metadata"
NOTES_DIR = LIT_ROOT / "papers" / "notes"
REPORT_DIR = LIT_ROOT / "reports"

SSL_CTX = ssl.create_default_context()


def slugify(text: str) -> str:
    out = []
    for ch in text.lower():
        if ch.isalnum():
            out.append(ch)
        elif out and out[-1] != "_":
            out.append("_")
    return "".join(out).strip("_")


PAPERS: list[dict[str, Any]] = [
    {
        "input_title": "Skeleton Aware Multi-modal Sign Language Recognition (SAM-SLR)",
        "canonical_title": "Skeleton Aware Multi-Modal Sign Language Recognition",
        "authors": ["Songyao Jiang", "Bin Sun", "Lichen Wang", "Yue Bai", "Kunpeng Li", "Yun Fu"],
        "year": 2021,
        "venue": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops",
        "publication_status": "peer_reviewed",
        "paper_group": "sign-language-specific",
        "task_type": "isolated SLR",
        "modality": "multimodal",
        "backbone_model": "SL-GCN + SSTCN + RGB/depth 3D CNN ensemble",
        "key_contribution": "Challenge-winning isolated SLR system that fuses skeleton, RGB, and depth cues; introduces SL-GCN and SSTCN branches for sign-aware skeleton modeling.",
        "relevance_to_project": "Strong skeleton-branch upgrade reference and a direct multi-branch fusion template, but not a streaming system.",
        "relevance_tags": ["skeleton", "GCN", "ST-GCN", "confusion"],
        "official_page_url": "https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/html/Jiang_Skeleton_Aware_Multi-Modal_Sign_Language_Recognition_CVPRW_2021_paper.html",
        "pdf_url": "https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/papers/Jiang_Skeleton_Aware_Multi-Modal_Sign_Language_Recognition_CVPRW_2021_paper.pdf",
        "doi": "10.1109/CVPRW53098.2021.00380",
        "arxiv_id": "2103.08833",
        "verification_note": "Verified via CVF Open Access workshop page; your short title is accurate, but the formal title uses 'Multi-Modal' capitalization.",
        "notes": "Paper explicitly supports multi-modal fusion and skeleton modeling. It does not explicitly solve streaming activation/deactivation or webcam gating; those would be downstream adaptations.",
        "supports_mediapipe": "indirect",
        "supports_skeleton_graph": "yes",
        "supports_hand_topology": "partial",
        "supports_streaming": "no",
        "supports_gating": "no",
        "supports_similarity_analysis": "partial",
        "supports_boundary_analysis": "no",
        "supports_webcam_inference": "indirect",
    },
    {
        "input_title": "Multi-cue temporal modeling for skeleton-based sign language recognition",
        "canonical_title": "Multi-cue temporal modeling for skeleton-based sign language recognition",
        "authors": ["Oğulcan Özdemir", "İnci M. Baytaş", "Lale Akarun"],
        "year": 2023,
        "venue": "Frontiers in Neuroscience",
        "publication_status": "peer_reviewed",
        "paper_group": "sign-language-specific",
        "task_type": "isolated SLR",
        "modality": "multimodal",
        "backbone_model": "ST-GCN + hand CNN + face CNN + MC-LSTM",
        "key_contribution": "Demonstrates that temporal fusion across manual and non-manual cues improves isolated SLR, especially on linguistically difficult sign groups.",
        "relevance_to_project": "Very strong reference for your skeleton/location/motion style decomposition and for confusion analysis tied to cue insufficiency.",
        "relevance_tags": ["skeleton", "GCN", "ST-GCN", "confusion", "pairwise similarity"],
        "official_page_url": "https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2023.1148191/full",
        "pdf_url": "https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2023.1148191/pdf",
        "doi": "10.3389/fnins.2023.1148191",
        "arxiv_id": "",
        "verification_note": "Verified on Frontiers; this is a peer-reviewed journal article, not just a preprint.",
        "notes": "Paper clearly supports multi-cue temporal fusion and reports class-level gains where multiple articulators matter. It does not present a real-time streaming gate.",
        "supports_mediapipe": "no",
        "supports_skeleton_graph": "yes",
        "supports_hand_topology": "partial",
        "supports_streaming": "no",
        "supports_gating": "no",
        "supports_similarity_analysis": "yes",
        "supports_boundary_analysis": "partial",
        "supports_webcam_inference": "indirect",
    },
    {
        "input_title": "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition",
        "canonical_title": "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition",
        "authors": ["Sijie Yan", "Yuanjun Xiong", "Dahua Lin"],
        "year": 2018,
        "venue": "Proceedings of the AAAI Conference on Artificial Intelligence",
        "publication_status": "peer_reviewed",
        "paper_group": "cross-domain reference",
        "task_type": "generic action recognition",
        "modality": "skeleton",
        "backbone_model": "ST-GCN",
        "key_contribution": "Foundational formulation of skeleton action recognition as graph convolution over spatial joints plus temporal edges.",
        "relevance_to_project": "Core architectural baseline for any skeleton graph branch, but not sign-specific and not sufficient for fine hand distinctions by itself.",
        "relevance_tags": ["skeleton", "GCN", "ST-GCN"],
        "official_page_url": "https://aaai.org/papers/12328-spatial-temporal-graph-convolutional-networks-for-skeleton-based-action-recognition/",
        "pdf_url": "https://arxiv.org/pdf/1801.07455.pdf",
        "doi": "10.1609/aaai.v32i1.12328",
        "arxiv_id": "1801.07455",
        "verification_note": "Verified as the original ST-GCN paper; use it as a cross-domain backbone reference, not as sign-language evidence.",
        "notes": "Paper explicitly supports graph-based temporal modeling. Any claim about visually similar sign disambiguation is an inference, not a direct paper claim.",
        "supports_mediapipe": "no",
        "supports_skeleton_graph": "yes",
        "supports_hand_topology": "no",
        "supports_streaming": "no",
        "supports_gating": "no",
        "supports_similarity_analysis": "indirect",
        "supports_boundary_analysis": "no",
        "supports_webcam_inference": "indirect",
    },
    {
        "input_title": "Spatial-Temporal Graph Convolutional Networks for Sign Language Recognition",
        "canonical_title": "Spatial-Temporal Graph Convolutional Networks for Sign Language Recognition",
        "authors": ["Cleison Correia de Amorim", "David Macêdo", "Cleber Zanchettin"],
        "year": 2019,
        "venue": "International Conference on Artificial Neural Networks (ICANN)",
        "publication_status": "peer_reviewed",
        "paper_group": "sign-language-specific",
        "task_type": "isolated SLR",
        "modality": "skeleton",
        "backbone_model": "ST-GCN for sign skeleton sequences",
        "key_contribution": "Early transfer of ST-GCN into sign-language recognition, plus an ASLLVD-derived skeleton dataset contribution.",
        "relevance_to_project": "Good historical baseline for skeleton-only sign recognition; useful mainly as a lower-complexity baseline rather than a final design target.",
        "relevance_tags": ["skeleton", "GCN", "ST-GCN"],
        "official_page_url": "https://arxiv.org/abs/1901.11164",
        "pdf_url": "https://arxiv.org/pdf/1901.11164.pdf",
        "doi": "10.1007/978-3-030-30493-5_59",
        "arxiv_id": "1901.11164",
        "verification_note": "Verified on arXiv with related ICANN DOI; the paper is peer-reviewed but the downloadable OA copy is the arXiv version.",
        "notes": "Paper clearly supports skeleton-only sign recognition. It does not provide modern hand-detail, streaming, or gating mechanisms.",
        "supports_mediapipe": "no",
        "supports_skeleton_graph": "yes",
        "supports_hand_topology": "no",
        "supports_streaming": "no",
        "supports_gating": "no",
        "supports_similarity_analysis": "indirect",
        "supports_boundary_analysis": "no",
        "supports_webcam_inference": "indirect",
    },
    {
        "input_title": "Hand-aware graph convolution network for skeleton-based sign language recognition",
        "canonical_title": "Hand-aware graph convolution network for skeleton-based sign language recognition",
        "authors": ["Juan Song", "Huixuechun Wang", "Jianan Li", "Jian Zheng", "Zhifu Zhao", "Qingshan Li"],
        "year": 2025,
        "venue": "Journal of Information and Intelligence",
        "publication_status": "peer_reviewed",
        "paper_group": "sign-language-specific",
        "task_type": "isolated SLR",
        "modality": "skeleton",
        "backbone_model": "HA-GCN + adaptive DropGraph + multi-stream joints/bones/motion",
        "key_contribution": "Adds explicit hand-topology subgraphs and DropGraph regularization to improve sign recognition on AUTSL and INCLUDE.",
        "relevance_to_project": "One of the best direct references for reducing pairwise confusion caused by weak hand-detail modeling.",
        "relevance_tags": ["skeleton", "GCN", "ST-GCN", "confusion", "pairwise similarity"],
        "official_page_url": "https://www.sciencedirect.com/science/article/pii/S294971592400074X",
        "pdf_url": "",
        "doi": "10.1016/j.jiixd.2024.08.001",
        "arxiv_id": "",
        "verification_note": "Verified via ScienceDirect metadata and DOAJ. The article is open-access under CC, but no stable direct PDF URL was retrievable from this environment without hitting publisher 403 protections.",
        "notes": "Paper explicitly supports hand-topology-aware graph design. Claims about live webcam gating or transition suppression would be extrapolations beyond the paper.",
        "supports_mediapipe": "no",
        "supports_skeleton_graph": "yes",
        "supports_hand_topology": "yes",
        "supports_streaming": "no",
        "supports_gating": "no",
        "supports_similarity_analysis": "yes",
        "supports_boundary_analysis": "partial",
        "supports_webcam_inference": "indirect",
    },
    {
        "input_title": "SLRNet: A Real-Time LSTM-Based Sign Language Recognition System",
        "canonical_title": "SLRNet: A Real-Time LSTM-Based Sign Language Recognition System",
        "authors": ["Sharvari Kamble"],
        "year": 2025,
        "venue": "arXiv",
        "publication_status": "preprint",
        "paper_group": "sign-language-specific",
        "task_type": "isolated SLR",
        "modality": "MediaPipe landmarks",
        "backbone_model": "MediaPipe Holistic + LSTM",
        "key_contribution": "Lightweight webcam-oriented ASL recognition example using MediaPipe Holistic and LSTM.",
        "relevance_to_project": "Useful as a pipeline sanity check and webcam prototype reference, but weaker than graph-based papers for hard confusions.",
        "relevance_tags": ["real-time"],
        "official_page_url": "https://arxiv.org/abs/2506.11154",
        "pdf_url": "https://arxiv.org/pdf/2506.11154.pdf",
        "doi": "10.48550/arXiv.2506.11154",
        "arxiv_id": "2506.11154",
        "verification_note": "Verified on arXiv. This is a preprint by a single author, not a peer-reviewed conference or journal paper.",
        "notes": "Paper explicitly supports real-time webcam use with MediaPipe Holistic. Stronger claims about robustness to visually similar signs are not established in the paper.",
        "supports_mediapipe": "yes",
        "supports_skeleton_graph": "no",
        "supports_hand_topology": "partial",
        "supports_streaming": "partial",
        "supports_gating": "no",
        "supports_similarity_analysis": "no",
        "supports_boundary_analysis": "partial",
        "supports_webcam_inference": "yes",
    },
    {
        "input_title": "Skeleton-based sign language recognition using a dual-stream spatio-temporal dynamic graph convolutional network (DSLNet / Dual-SignLanguageNet)",
        "canonical_title": "Skeleton-based sign language recognition using a dual-stream spatio-temporal dynamic graph convolutional network",
        "authors": ["Liangjin Liu", "Haoyang Zheng", "Zhengzhong Zhu", "Pei Zhou"],
        "year": 2025,
        "venue": "arXiv",
        "publication_status": "preprint",
        "paper_group": "sign-language-specific",
        "task_type": "isolated SLR",
        "modality": "skeleton",
        "backbone_model": "Dual-SignLanguageNet (topology-aware graph stream + trajectory stream + optimal transport fusion)",
        "key_contribution": "Separates sign morphology and trajectory into two coordinate systems to address morphologically similar signs.",
        "relevance_to_project": "Extremely relevant for TEACHER/STUDENT and LEARN/WORK style confusions because the paper explicitly targets similarity-driven ambiguity.",
        "relevance_tags": ["skeleton", "GCN", "ST-GCN", "confusion", "pairwise similarity"],
        "official_page_url": "https://arxiv.org/abs/2509.08661",
        "pdf_url": "https://arxiv.org/pdf/2509.08661.pdf",
        "doi": "10.48550/arXiv.2509.08661",
        "arxiv_id": "2509.08661",
        "verification_note": "Verified on arXiv. Your alias 'DSLNet / Dual-SignLanguageNet' matches the abstract, but the canonical title is the longer one above.",
        "notes": "Paper explicitly frames the problem as morphologically similar yet semantically distinct signs. It is still a preprint, so treat performance claims with caution until peer-reviewed.",
        "supports_mediapipe": "no",
        "supports_skeleton_graph": "yes",
        "supports_hand_topology": "yes",
        "supports_streaming": "no",
        "supports_gating": "no",
        "supports_similarity_analysis": "yes",
        "supports_boundary_analysis": "partial",
        "supports_webcam_inference": "indirect",
    },
    {
        "input_title": "Proper Body Landmark Subset Enables More Accurate and 5X Faster Recognition of Isolated Signs in LIBRAS",
        "canonical_title": "Proper Body Landmark Subset Enables More Accurate and 5X Faster Recognition of Isolated Signs in LIBRAS",
        "authors": ["Daniele L. V. dos Santos", "Thiago B. Pereira", "Carlos Eduardo G. R. Alves", "Richard J. M. G. Tello", "Francisco de A. Boldt", "Thiago M. Paixão"],
        "year": 2026,
        "venue": "arXiv",
        "publication_status": "preprint",
        "paper_group": "sign-language-specific",
        "task_type": "isolated SLR",
        "modality": "MediaPipe landmarks",
        "backbone_model": "Body-landmark subset selection + imputation over MediaPipe-based landmarks",
        "key_contribution": "Shows that careful landmark subset selection plus imputation can outperform heavier OpenPose-based pipelines while yielding 5x faster processing.",
        "relevance_to_project": "Highly relevant if you want to prune landmarks, reduce inference cost, or test whether some body cues are hurting rather than helping class separation.",
        "relevance_tags": ["skeleton", "real-time", "confusion"],
        "official_page_url": "https://arxiv.org/abs/2510.24887",
        "pdf_url": "https://arxiv.org/pdf/2510.24887.pdf",
        "doi": "10.48550/arXiv.2510.24887",
        "arxiv_id": "2510.24887",
        "verification_note": "Verified on arXiv; as of March 10, 2026 this remains a preprint (v3).",
        "notes": "Paper explicitly supports MediaPipe-based isolated sign recognition and landmark subset ablations. It does not directly define webcam gating or decision smoothing.",
        "supports_mediapipe": "yes",
        "supports_skeleton_graph": "partial",
        "supports_hand_topology": "partial",
        "supports_streaming": "partial",
        "supports_gating": "no",
        "supports_similarity_analysis": "partial",
        "supports_boundary_analysis": "partial",
        "supports_webcam_inference": "yes",
    },
    {
        "input_title": "3D geometric features based real-time American sign language recognition using PointNet and MLP with MediaPipe hand skeleton detection",
        "canonical_title": "3D geometric features based real-time American sign language recognition using PointNet and MLP with MediaPipe hand skeleton detection",
        "authors": ["Yan Zhang", "Gunther Notni"],
        "year": 2025,
        "venue": "Measurement: Sensors",
        "publication_status": "peer_reviewed",
        "paper_group": "sign-language-specific",
        "task_type": "isolated SLR",
        "modality": "MediaPipe landmarks",
        "backbone_model": "3D geometric hand features + MLP + PointNet + probability machine",
        "key_contribution": "Framewise PointNet/MLP fusion over MediaPipe hand landmarks with a probability-sequence post-processor for real-time ASL letters and digits.",
        "relevance_to_project": "Very relevant for real-time inference, hand-detail features, and temporal decision heuristics, but it is hand-only rather than full-body sign modeling.",
        "relevance_tags": ["real-time", "streaming", "boundary"],
        "official_page_url": "https://publica.fraunhofer.de/entities/publication/72d61b15-3005-425a-bb28-3c5e8b5f1833",
        "pdf_url": "",
        "doi": "10.1016/j.measen.2024.101697",
        "arxiv_id": "",
        "verification_note": "Verified via the Fraunhofer institutional record and metadata. The record shows Measurement: Sensors 2025, while the DOI indicates a 2024 article-registration timeline; treat this as early-online 2024 versus issue publication 2025. A stable OA PDF link was not exposed on the institutional page, and publisher-side automated download was blocked in this environment.",
        "notes": "Paper explicitly supports MediaPipe hand landmarks, PointNet, and a probability machine for final prediction. Because it targets letters and digits with hand-only input, direct transfer to full-word ASL needs care.",
        "supports_mediapipe": "yes",
        "supports_skeleton_graph": "no",
        "supports_hand_topology": "yes",
        "supports_streaming": "yes",
        "supports_gating": "partial",
        "supports_similarity_analysis": "partial",
        "supports_boundary_analysis": "yes",
        "supports_webcam_inference": "yes",
    },
    {
        "input_title": "Duo Streamers: A Streaming Gesture Recognition Framework",
        "canonical_title": "Duo Streamers: A Streaming Gesture Recognition Framework",
        "authors": ["Boxuan Zhu", "Sicheng Yang", "Zhuo Wang", "Haining Liang", "Junxiao Shen"],
        "year": 2025,
        "venue": "arXiv",
        "publication_status": "preprint",
        "paper_group": "cross-domain reference",
        "task_type": "streaming gesture recognition",
        "modality": "skeleton",
        "backbone_model": "Three-stage sparse streaming framework + RNN-lite with external hidden state",
        "key_contribution": "Purpose-built streaming gesture framework focused on latency reduction, sparse recognition, and post-processing for online use.",
        "relevance_to_project": "Best cross-domain reference for streaming decision logic, activation/deactivation, and low-latency deployment ideas.",
        "relevance_tags": ["streaming", "gating", "boundary", "real-time"],
        "official_page_url": "https://arxiv.org/abs/2502.12297",
        "pdf_url": "https://arxiv.org/pdf/2502.12297.pdf",
        "doi": "10.48550/arXiv.2502.12297",
        "arxiv_id": "2502.12297",
        "verification_note": "Verified on arXiv. This is a gesture-recognition preprint, not sign-language-specific literature.",
        "notes": "Paper clearly supports online sparse recognition and post-processing. Using it for sign boundary control is a justified transfer, but still a cross-domain application rather than direct SLR evidence.",
        "supports_mediapipe": "no",
        "supports_skeleton_graph": "partial",
        "supports_hand_topology": "no",
        "supports_streaming": "yes",
        "supports_gating": "yes",
        "supports_similarity_analysis": "no",
        "supports_boundary_analysis": "yes",
        "supports_webcam_inference": "yes",
    },
]


def ensure_dirs() -> None:
    for path in (PDF_DIR, META_DIR, NOTES_DIR, REPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def try_download(url: str, target: Path) -> tuple[str, str]:
    if not url:
        return "not_attempted", "No PDF URL available after legal-source verification."
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=90, context=SSL_CTX) as resp:
            content_type = resp.headers.get("Content-Type", "")
            data = resp.read()
        if not data.startswith(b"%PDF"):
            return "failed_non_pdf", f"URL responded with non-PDF payload (Content-Type: {content_type or 'unknown'})."
        target.write_bytes(data)
        return "downloaded", f"Downloaded from verified legal source ({content_type or 'application/pdf'})."
    except urllib.error.HTTPError as exc:
        return "failed_http", f"HTTP {exc.code} while fetching verified legal source."
    except Exception as exc:  # noqa: BLE001
        return "failed_error", f"Download failed: {exc}"


def build_notes(paper: dict[str, Any]) -> str:
    tags = ", ".join(paper["relevance_tags"])
    authors = ", ".join(paper["authors"])
    lines = [
        f"# {paper['canonical_title']}",
        "",
        f"- Input title: {paper['input_title']}",
        f"- Verified title: {paper['canonical_title']}",
        f"- Authors: {authors}",
        f"- Year: {paper['year']}",
        f"- Venue: {paper['venue']}",
        f"- Publication status: {paper['publication_status']}",
        f"- Group: {paper['paper_group']}",
        f"- Verification note: {paper['verification_note']}",
        f"- Relevance tags: {tags}",
        "",
        "## Notes",
        paper["notes"],
        "",
        "## Project fit",
        paper["relevance_to_project"],
    ]
    return "\n".join(lines) + "\n"


def write_per_paper_files(papers: list[dict[str, Any]]) -> None:
    for paper in papers:
        slug = paper["paper_id"]
        (META_DIR / f"{slug}.json").write_text(json.dumps(paper, ensure_ascii=False, indent=2), encoding="utf-8")
        (NOTES_DIR / f"{slug}.md").write_text(build_notes(paper), encoding="utf-8")


def write_inventory_csv(papers: list[dict[str, Any]]) -> None:
    fields = [
        "paper_id",
        "canonical_title",
        "input_title",
        "authors",
        "year",
        "venue",
        "publication_status",
        "paper_group",
        "task_type",
        "modality",
        "backbone_model",
        "key_contribution",
        "relevance_to_project",
        "relevance_tags",
        "doi",
        "arxiv_id",
        "official_page_url",
        "pdf_url",
        "download_status",
        "local_pdf_path",
        "verification_note",
        "notes",
    ]
    with (REPORT_DIR / "literature_inventory.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for paper in papers:
            row = {k: paper.get(k, "") for k in fields}
            row["authors"] = "; ".join(paper["authors"])
            row["relevance_tags"] = "; ".join(paper["relevance_tags"])
            writer.writerow(row)


def write_relevance_matrix_csv(papers: list[dict[str, Any]]) -> None:
    fields = [
        "paper_id",
        "canonical_title",
        "paper_group",
        "publication_status",
        "supports_mediapipe",
        "supports_skeleton_graph",
        "supports_hand_topology",
        "supports_streaming",
        "supports_gating",
        "supports_similarity_analysis",
        "supports_boundary_analysis",
        "supports_webcam_inference",
        "short_comment",
    ]
    with (REPORT_DIR / "project_relevance_matrix.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for paper in papers:
            writer.writerow(
                {
                    "paper_id": paper["paper_id"],
                    "canonical_title": paper["canonical_title"],
                    "paper_group": paper["paper_group"],
                    "publication_status": paper["publication_status"],
                    "supports_mediapipe": paper["supports_mediapipe"],
                    "supports_skeleton_graph": paper["supports_skeleton_graph"],
                    "supports_hand_topology": paper["supports_hand_topology"],
                    "supports_streaming": paper["supports_streaming"],
                    "supports_gating": paper["supports_gating"],
                    "supports_similarity_analysis": paper["supports_similarity_analysis"],
                    "supports_boundary_analysis": paper["supports_boundary_analysis"],
                    "supports_webcam_inference": paper["supports_webcam_inference"],
                    "short_comment": paper["relevance_to_project"],
                }
            )


def write_download_log(papers: list[dict[str, Any]]) -> None:
    lines = ["# Paper Download Log", "", f"- Generated at: {datetime.now(timezone.utc).isoformat()}", ""]
    for paper in papers:
        lines.extend(
            [
                f"## {paper['canonical_title']}",
                f"- Status: {paper['download_status']}",
                f"- PDF URL: {paper['pdf_url'] or 'N/A'}",
                f"- Local PDF: {paper['local_pdf_path'] or 'N/A'}",
                f"- Note: {paper['download_note']}",
                "",
            ]
        )
    (REPORT_DIR / "paper_download_log.md").write_text("\n".join(lines), encoding="utf-8")


def write_review(papers: list[dict[str, Any]]) -> None:
    download_count = sum(1 for p in papers if p["download_status"] == "downloaded")
    preprints = [p["canonical_title"] for p in papers if p["publication_status"] == "preprint"]
    unavailable = [p["canonical_title"] for p in papers if p["download_status"] != "downloaded"]
    peer_reviewed = [p["canonical_title"] for p in papers if p["publication_status"] == "peer_reviewed"]
    cross_domain = [p["canonical_title"] for p in papers if p["paper_group"] == "cross-domain reference"]
    skeleton_upgrade = [
        "Hand-aware graph convolution network for skeleton-based sign language recognition",
        "Multi-cue temporal modeling for skeleton-based sign language recognition",
        "Skeleton Aware Multi-Modal Sign Language Recognition",
        "Skeleton-based sign language recognition using a dual-stream spatio-temporal dynamic graph convolutional network",
        "Spatial-Temporal Graph Convolutional Networks for Sign Language Recognition",
    ]
    streaming_refs = [
        "Duo Streamers: A Streaming Gesture Recognition Framework",
        "3D geometric features based real-time American sign language recognition using PointNet and MLP with MediaPipe hand skeleton detection",
        "SLRNet: A Real-Time LSTM-Based Sign Language Recognition System",
    ]
    confusion_refs = [
        "Skeleton-based sign language recognition using a dual-stream spatio-temporal dynamic graph convolutional network",
        "Hand-aware graph convolution network for skeleton-based sign language recognition",
        "Multi-cue temporal modeling for skeleton-based sign language recognition",
        "Proper Body Landmark Subset Enables More Accurate and 5X Faster Recognition of Isolated Signs in LIBRAS",
    ]
    lines = [
        "# Literature Review",
        "",
        "## Scope",
        "This report verifies the user-provided candidate papers, downloads only legally accessible PDFs, and maps each paper to the current ASL webcam project centered on MediaPipe Holistic landmarks, skeleton/location/motion branches, and confusion-heavy pairs such as TEACHER/STUDENT and LEARN/WORK.",
        "",
        "## Verification Summary",
        f"- Verified real papers: {len(papers)} / {len(papers)}",
        f"- Successfully downloaded legal PDFs: {download_count}",
        f"- Verified but not downloaded: {len(unavailable)}",
        f"- Peer-reviewed papers: {len(peer_reviewed)}",
        f"- Preprints: {len(preprints)}",
        "",
        "## Best References For Skeleton Branch Upgrades",
    ]
    lines.extend(f"- {title}" for title in skeleton_upgrade)
    lines.extend(["", "Why these matter: HA-GCN is the strongest direct hand-topology paper; Multi-cue temporal modeling is the best cue-fusion reference; SAM-SLR is the best sign-specific multi-branch fusion reference; DSLNet is the clearest confusion-oriented new design; the ICANN ST-GCN sign paper remains the simplest sign-specific graph baseline.", "", "## Best References For Real-Time / Streaming Decisions"])
    lines.extend(f"- {title}" for title in streaming_refs)
    lines.extend(["", "Why these matter: Duo Streamers is the best explicit streaming framework but cross-domain; the PointNet/MLP paper is directly real-time and uses a probability machine; SLRNet is weaker scientifically but very close to a webcam MediaPipe prototype.", "", "## Best References For TEACHER/STUDENT, LEARN/WORK Style Confusions"])
    lines.extend(f"- {title}" for title in confusion_refs)
    lines.extend(["", "Why these matter: DSLNet explicitly targets morphologically similar signs; HA-GCN explicitly increases hand-detail sensitivity; Multi-cue temporal modeling shows where extra articulators help; the LIBRAS subset paper is useful if the current landmark set adds noise rather than separation.", "", "## Publication Status Split", "- Peer-reviewed conference/journal papers:"])
    lines.extend(f"  - {title}" for title in peer_reviewed)
    lines.extend(["- Preprints / arXiv-only papers:"])
    lines.extend(f"  - {title}" for title in preprints)
    lines.extend(["", "## Cross-Domain Papers That Should Not Be Mixed With Core SLR Evidence"])
    lines.extend(f"- {title}" for title in cross_domain)
    lines.extend(
        [
            "",
            "These are still useful, but only as transfer references. ST-GCN is the backbone ancestor, and Duo Streamers is the strongest online decision reference; neither is direct evidence that a method works for isolated ASL word recognition.",
            "",
            "## Top 5 Papers To Read First",
            "- Hand-aware graph convolution network for skeleton-based sign language recognition",
            "- Multi-cue temporal modeling for skeleton-based sign language recognition",
            "- Skeleton-based sign language recognition using a dual-stream spatio-temporal dynamic graph convolutional network",
            "- Skeleton Aware Multi-Modal Sign Language Recognition",
            "- 3D geometric features based real-time American sign language recognition using PointNet and MLP with MediaPipe hand skeleton detection",
            "",
            "## Top 3 Methods To Turn Into Code Experiments First",
            "- HA-GCN style hand-topology subgraph injection for the skeleton branch, optionally added only to hand and wrist neighborhoods.",
            "- Multi-cue temporal fusion that keeps separate skeleton/location/motion or body/hand/face streams and learns late temporal coupling instead of flattening everything early.",
            "- Duo Streamers style online decision layer for activation, sparse evaluation, and deactivation on top of the current live pipeline.",
            "",
            "## Top 3 Papers For Misclassification Analysis",
            "- Skeleton-based sign language recognition using a dual-stream spatio-temporal dynamic graph convolutional network",
            "- Hand-aware graph convolution network for skeleton-based sign language recognition",
            "- Multi-cue temporal modeling for skeleton-based sign language recognition",
            "",
            "## Notes On Overclaim Risk",
            "- SLRNet is useful as a practical MediaPipe/LSTM baseline, but it is a preprint and should not be treated as strong evidence for research-level design choices.",
            "- Duo Streamers is excellent for online gating ideas, but it is gesture-recognition literature rather than sign-language literature.",
            "- The PointNet/MLP paper is highly relevant for real-time hand modeling, but it focuses on letters and digits; transfer to isolated ASL words with body cues is an application-level extension.",
        ]
    )
    (REPORT_DIR / "literature_review.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    for paper in PAPERS:
        paper_id = slugify(paper["canonical_title"])
        paper["paper_id"] = paper_id
        pdf_path = PDF_DIR / f"{paper_id}.pdf"
        status, note = try_download(paper["pdf_url"], pdf_path)
        if status == "downloaded":
            paper["local_pdf_path"] = str(pdf_path)
        else:
            if pdf_path.exists():
                pdf_path.unlink()
            paper["local_pdf_path"] = ""
        paper["download_status"] = status
        paper["download_note"] = note

    write_per_paper_files(PAPERS)
    write_inventory_csv(PAPERS)
    (REPORT_DIR / "literature_inventory.json").write_text(json.dumps(PAPERS, ensure_ascii=False, indent=2), encoding="utf-8")
    write_relevance_matrix_csv(PAPERS)
    write_download_log(PAPERS)
    write_review(PAPERS)


if __name__ == "__main__":
    main()
