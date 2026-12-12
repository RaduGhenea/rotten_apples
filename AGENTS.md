# Agent rules

Spec: `hackstage_2026_implementation_plan.md`. Setup and ownership table: `README.md`.

1. **Strict scope:** only modify files your Dev role owns (README table). Never alter
   `backend/schemas.py` without explicit human approval. If you do change it, update
   `frontend/src/api/types.ts` and `backend/fixtures/*.json` too.
2. **Deterministic fallbacks:** wrap every Gemini call in try/except with 1 retry and a
   deterministic fallback, so the pipeline never crashes during a live demo.
3. **Subprocess safety:** FFmpeg args as `list[str]` (never `shell=True`), log stderr on
   non-zero exit, always pass `-y`.
4. **No heavy blocking:** analyse `proxy.mp4` only; `source.mp4` is touched only by FFmpeg
   trim/render commands.
5. Backend modules import flat from `backend/` (`import config`, `from schemas import ...`,
   `from services import ...`); run with `cd backend && uvicorn main:app --reload`.
6. Any new library or AI model goes in the README "AI Disclosure" section (hackathon rule).
