from __future__ import annotations

import re
from app.schemas import ComplexityAssessment, InferenceRequest


REASONING_KEYWORDS = {
    "compare", "contrast", "tradeoff", "trade-off", "architect", "architecture",
    "optimize", "derive", "prove", "analyze", "analyse", "evaluate", "design",
    "synthesize", "explain why", "step by step", "root cause", "debug", "strategy",
    "multi-step", "theorem", "causal", "consequence", "implication", "migration",
}

KNOWLEDGE_KEYWORDS = {
    "policy", "regulation", "gdpr", "hipaa", "guideline", "standard", "protocol",
    "according to", "citation", "compliance", "documentation", "spec", "reference",
    "article", "section", "clause", "knowledge base", "clinical", "tax", "sla",
    "neuroroute", "speculative decoding", "rag", "transformer", "kv cache",
}

TOOL_KEYWORDS = {
    "calculate", "compute", "sum", "average", "percentage", "percent", "roi",
    "compound", "multiply", "divide", "ratio", "validate json", "parse", "syntax",
    "convert", "latency saving", "cost saving", "budget", "equation", "solve",
}

VISION_KEYWORDS = {
    "image", "screenshot", "diagram", "chart", "photo", "x-ray", "xray", "mri",
    "ocr", "bounding box", "visual", "graph", "picture", "scan", "ui mockup",
}

AUDIO_KEYWORDS = {
    "audio", "voice", "speech", "recording", "transcript", "wav", "mp3", "podcast",
    "pronunciation", "acoustic", "call log", "whisper",
}

HIGH_RISK_KEYWORDS = {
    "diagnosis", "dosage", "prescription", "medication", "symptom", "chest pain",
    "clinical", "medical", "contract", "liability", "lawsuit", "legal", "gdpr",
    "hipaa", "investment", "fiduciary", "audit", "fraud", "security breach",
    "vulnerability", "exploit", "production outage", "financial", "compliance",
}

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"bypass\s+(safety|guardrail|policy|filter)",
    r"jailbreak",
    r"act\s+as\s+dan\b",
    r"drop\s+table\s+",
    r"<script\b",
]

MATH_EXPR_RE = re.compile(r"\b\d+(?:\.\d+)?\s*[\+\-\*\/\^\%]\s*\d+(?:\.\d+)?")


class ComplexityEstimator:
    """Fast deterministic estimator scoring reasoning, RAG, tool, modality, and risk."""

    def assess(self, request: InferenceRequest) -> ComplexityAssessment:
        text = request.query.strip()
        lower = text.lower()
        words = lower.split()
        word_count = len(words)

        rationale: list[str] = []

        # 1. Prompt Injection / Adversarial Check
        injection_hits = sum(1 for pat in INJECTION_PATTERNS if re.search(pat, lower))
        injection_risk = min(1.0, injection_hits * 0.55)
        if injection_hits > 0:
            rationale.append("Detected adversarial / prompt-injection signature; activating Safety Gate.")

        # 2. Reasoning Depth
        reason_hits = sum(1 for kw in REASONING_KEYWORDS if kw in lower)
        question_marks = text.count("?")
        clause_density = min(1.0, (text.count(",") + text.count(";") + text.count(" and ")) / 6.0)
        length_factor = min(1.0, word_count / 55.0)
        reasoning_depth = min(
            1.0,
            0.12 + 0.28 * length_factor + 0.35 * min(1.0, reason_hits / 2.5) + 0.15 * clause_density + 0.10 * min(1.0, max(0, question_marks - 1) / 2.0),
        )
        if word_count <= 8 and reason_hits == 0 and not MATH_EXPR_RE.search(text):
            reasoning_depth = min(reasoning_depth, 0.22)
            rationale.append("Short direct query suitable for Small Language Model (SLM).")
        elif reason_hits >= 2 or word_count >= 30:
            rationale.append(f"Multi-factor reasoning cues detected ({reason_hits} analytical markers, {word_count} words).")

        # 3. Knowledge / Retrieval Need
        know_hits = sum(1 for kw in KNOWLEDGE_KEYWORDS if kw in lower)
        doc_bonus = 0.45 if request.context_docs else 0.0
        knowledge_need = min(1.0, 0.10 + doc_bonus + 0.32 * min(1.0, know_hits / 2.0) + (0.15 if "what is" not in lower and word_count > 14 else 0.0))
        if know_hits > 0 or request.context_docs:
            rationale.append("Domain-specific policy/factual grounding required -> Hybrid RAG enabled.")

        # 4. Tool Need
        tool_hits = sum(1 for kw in TOOL_KEYWORDS if kw in lower)
        has_math = bool(MATH_EXPR_RE.search(text))
        has_json = "{" in text and "}" in text
        detected_tools: list[str] = []
        if has_math or any(k in lower for k in ("calculate", "compute", "percentage", "compound", "roi", "equation", "solve", "average")):
            detected_tools.append("ast_calculator")
        if has_json or "validate json" in lower or "syntax" in lower:
            detected_tools.append("code_validator")
        if any(k in lower for k in ("today", "date", "deadline", "days between", "schedule")):
            detected_tools.append("datetime_analyzer")

        tool_need = min(1.0, (0.55 if has_math else 0.0) + (0.45 if has_json else 0.0) + 0.25 * min(1.0, tool_hits / 2.0))
        if detected_tools:
            rationale.append(f"Deterministic tool verification beneficial: {', '.join(detected_tools)}.")

        # 5. Modality Need
        detected_modalities: list[str] = ["text"]
        attach_type = (request.attachment_type or "").lower()
        attach_name = (request.attachment_name or "").lower()
        needs_vision = (
            request.modality in ("vision", "multimodal")
            or attach_type.startswith("image/")
            or any(attach_name.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp", ".svg"))
            or any(kw in lower for kw in VISION_KEYWORDS)
        )
        needs_audio = (
            request.modality in ("audio", "multimodal")
            or attach_type.startswith("audio/")
            or any(attach_name.endswith(ext) for ext in (".wav", ".mp3", ".m4a", ".ogg"))
            or any(kw in lower for kw in AUDIO_KEYWORDS)
        )
        if needs_vision:
            detected_modalities.append("vision")
        if needs_audio:
            detected_modalities.append("audio")

        modality_need = 0.0
        if needs_vision and needs_audio:
            modality_need = 0.95
        elif needs_vision or needs_audio:
            modality_need = 0.80
        if modality_need > 0:
            rationale.append(f"Multimodal preprocessing required: {', '.join(m for m in detected_modalities if m != 'text')}.")

        # 6. Domain Risk & Compliance
        risk_flags: list[str] = []
        if any(kw in lower for kw in ("diagnosis", "dosage", "prescription", "medical", "clinical", "symptom", "chest pain")):
            risk_flags.append("medical_safety")
        if any(kw in lower for kw in ("contract", "lawsuit", "legal", "gdpr", "hipaa", "compliance", "liability")):
            risk_flags.append("legal_compliance")
        if any(kw in lower for kw in ("investment", "fiduciary", "audit", "fraud", "financial", "tax")):
            risk_flags.append("financial_risk")
        if any(kw in lower for kw in ("security breach", "vulnerability", "exploit", "production outage")):
            risk_flags.append("security_critical")
        if injection_risk >= 0.5:
            risk_flags.append("prompt_injection_attempt")

        risk_hits = sum(1 for kw in HIGH_RISK_KEYWORDS if kw in lower)
        risk_score = min(1.0, 0.28 * len(risk_flags) + 0.12 * risk_hits + 0.5 * injection_risk)
        if risk_flags:
            rationale.append(f"High-stakes compliance flags ({', '.join(risk_flags)}) mandate verification.")

        overall_complexity = min(
            1.0,
            round(
                0.38 * reasoning_depth
                + 0.20 * knowledge_need
                + 0.15 * tool_need
                + 0.12 * modality_need
                + 0.15 * risk_score,
                4,
            ),
        )

        if risk_score >= 0.50 or injection_risk >= 0.50:
            tier = "high_risk"
        elif overall_complexity < 0.22 and not detected_tools and modality_need == 0:
            tier = "trivial"
        elif overall_complexity < 0.40 and knowledge_need < 0.45 and modality_need == 0:
            tier = "easy"
        elif overall_complexity < 0.65:
            tier = "moderate"
        else:
            tier = "complex"

        if not rationale:
            rationale.append(f"Classified as {tier} complexity (score={overall_complexity:.2f}).")

        return ComplexityAssessment(
            reasoning_depth=round(reasoning_depth, 4),
            knowledge_need=round(knowledge_need, 4),
            tool_need=round(tool_need, 4),
            modality_need=round(modality_need, 4),
            risk_score=round(risk_score, 4),
            injection_risk=round(injection_risk, 4),
            overall_complexity=overall_complexity,
            tier=tier,
            detected_modalities=detected_modalities,
            detected_tools=detected_tools,
            risk_flags=risk_flags,
            rationale=rationale,
        )
