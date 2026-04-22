"""Official Core9 LLM demo entrypoint.

Launch this file from the repository root:

    python demo_llm_sentence.py

The implementation lives in ``tools/demo_llm_sentence.py``.  This wrapper is
kept intentionally thin so the public launch path stays stable.
"""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "tools" / "demo_llm_sentence.py"), run_name="__main__")
