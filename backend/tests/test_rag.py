"""Unit and API tests for ArabicRAG Docs backend."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app, store
from app.retriever import RagStore
from app.synthesizer import synthesize_answer
from app.text_utils import (
    chunk_pages,
    extract_pages_from_bytes,
    fix_arabic_pdf_line,
    normalize_text,
    tokenize,
)


class TestArabicRagCore(unittest.TestCase):
    def test_arabic_presentation_forms_and_visual_order(self) -> None:
        raw_line = "ﻏﻴﺭ ﺃﻭ ﺍﻟﻜﺘﺎﺒﺔ ﺃﻭ ﺒﺎﻟﻘﻭل ﻭﻨﺸﺭﻩ ﺭﺃﻴﻪ ﻋﻥ ﺍﻟﺘﻌﺒﻴﺭ ﻓﻲ ﺍﻟﺤﻕ ﺇﻨﺴﺎﻥ ﻭﻟﻜل ﺍﻟﺭﺃﻱ، ﺒﺤﺭﻴﺔ ﻤﺴﺎﺱ ﻻ"
        fixed = fix_arabic_pdf_line(raw_line)
        self.assertIn("لا مساس بحرية الرأي", fixed)
        self.assertIn("التعبير", fixed)
        self.assertIn("حريه", tokenize("1. ما رقم المادة التي تكفل حرية الرأي والتعبير؟"))
        self.assertIn("تعبير", tokenize("1. ما رقم المادة التي تكفل حرية الرأي والتعبير؟"))
        self.assertIn("راي", tokenize("لا مساس بحرية الرأي، ولكل إنسان الحق في التعبير"))
        self.assertNotIn("1", tokenize("1. ما رقم المادة التي تكفل حرية الرأي والتعبير؟"))

    def test_arabic_normalization_and_proclitics(self) -> None:
        self.assertEqual(normalize_text("الإِجْرَاءَات"), "الاجراءات")
        toks = tokenize("والنسخ الاحتياطي في البنك")
        self.assertIn("نسخ", toks)
        self.assertIn("احتياطي", toks)

    def test_article_aware_chunking_prevents_mixing(self) -> None:
        raw = (
            "مادة (22)\nينظم القانون خدمات التأمين الاجتماعي.\n"
            "مادة (23)\nالمسكن الملائم حق لكل مواطن.\n"
            "مادة (24)\nالتعليم حق لكل مواطن وإلزامي ومجاني في المدارس العامة."
        )
        chunks = chunk_pages([(7, raw)], chunk_size=520, overlap=80)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(chunks[0].content.startswith("مادة (22)"))
        self.assertTrue(chunks[1].content.startswith("مادة (23)"))
        self.assertTrue(chunks[2].content.startswith("مادة (24)"))
        self.assertNotIn("المسكن", chunks[2].content)

    def test_page_preserving_chunking(self) -> None:
        raw = "Page one text about Oracle RMAN.\n---page---\nPage two text about Cisco ISE."
        pages = extract_pages_from_bytes("policy.md", raw.encode("utf-8"))
        self.assertEqual(len(pages), 2)
        chunks = chunk_pages(pages, chunk_size=200, overlap=20)
        self.assertEqual([c.page_number for c in chunks], [1, 2])

    def test_grounded_arabic_retrieval_and_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            local_store = RagStore(Path(td) / "test.db")
            ar_doc = (
                Path(__file__).resolve().parent.parent
                / "sample_docs"
                / "banking_security_policy_ar.md"
            )
            pages = extract_pages_from_bytes(ar_doc.name, ar_doc.read_bytes())
            local_store.add_document("سياسة أمن المعلومات", ar_doc.name, chunk_pages(pages))

            hits = local_store.search("شو إجراءات النسخ الاحتياطي عبر RMAN؟", top_k=2)
            ans = synthesize_answer("شو إجراءات النسخ الاحتياطي عبر RMAN؟", hits)
            self.assertTrue(ans.grounded)
            self.assertFalse(ans.refused)
            self.assertEqual(ans.citations[0].page_number, 2)

            bad_hits = local_store.search("ما هي مكونات طبخة المقلوبة الفلسطينية؟", top_k=2)
            refusal = synthesize_answer("ما هي مكونات طبخة المقلوبة الفلسطينية؟", bad_hits)
            self.assertTrue(refusal.refused)
            self.assertFalse(refusal.grounded)
            self.assertEqual(refusal.citations, [])

    def test_fastapi_upload_chat_delete_flow(self) -> None:
        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

            upload = client.post(
                "/api/documents/upload",
                data={"title": "Test Policy"},
                files={"file": ("test_policy.txt", b"Native VLAN 999 is mandatory on all trunks.\fSSH only on management subnet.", "text/plain")},
            )
            self.assertEqual(upload.status_code, 200)
            doc_id = upload.json()["document"]["id"]

            chat = client.post("/api/chat", json={"query": "Which native VLAN is mandatory?", "document_id": doc_id})
            self.assertEqual(chat.status_code, 200)
            body = chat.json()
            self.assertTrue(body["grounded"])
            self.assertEqual(body["citations"][0]["page_number"], 1)

            deleted = client.delete(f"/api/documents/{doc_id}")
            self.assertEqual(deleted.status_code, 200)
            # Clean check
            self.assertIsNotNone(store.list_documents())


if __name__ == "__main__":
    unittest.main()
