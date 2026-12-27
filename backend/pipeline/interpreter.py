"""
Optional Grounded Communication Layer (Gemini 2.5 Flash).
Reads GEMINI_API_KEY from environment (.env). If unset, returns a clean CV-only summary
so the web app still works 100% offline/without an API key.
"""
import os
import re
import json
import cv2
from PIL import Image

SYSTEM_INSTRUCTION = """You are a dual-role Veterinary Behavior & Canine Affective-State Interpreter paired with a computer vision (CV) sensor pipeline.

STRICT RULES:
1. The CV pipeline's three probability charts (Everyday Action %, Clinical Pain %, Facial Emotion %) are the OBJECTIVE CLINICAL MEASUREMENTS. Never contradict or ignore them.
2. MULTI-LABEL REQUIREMENT: Affective states are NOT mutually exclusive. Reflect the FULL multi-label blend proportionally:
   - High percentages (>=40%): primary, dominant feeling/behavior.
   - Moderate percentages (15%-39%): clear co-occurring secondary feelings/behaviors.
   - Low non-zero percentages (1%-14%): weave in gently as subtle background undertones or fleeting sensations.
3. PLAIN TEXT ONLY: Do NOT use any Markdown formatting. Never use asterisks (* or **), hashtags (#), backticks, or bullet symbols. Write clean plain paragraphs with simple numbered section titles.
"""


def interpret_dog_multimodal(
    frame_bgr,
    dog_id: int,
    action_pct: dict,
    clinical_pct: dict,
    emotion_pct: dict,
    multi_dog: bool = False,
    box=None,
    color=(0, 230, 120),
    api_key_override: str = "",
) -> str:
    api_key = (api_key_override or os.environ.get("GEMINI_API_KEY", "")).strip()
    act_sorted = dict(sorted({k: v for k, v in action_pct.items() if v > 0}.items(), key=lambda x: -x[1]))
    clin_sorted = dict(sorted({k: v for k, v in clinical_pct.items() if v > 0}.items(), key=lambda x: -x[1]))
    emo_sorted = dict(sorted({k: v for k, v in emotion_pct.items() if v > 0}.items(), key=lambda x: -x[1]))

    if not api_key or "PASTE_YOUR" in api_key:
        top_a = next(iter(act_sorted.items()), ("N/A", 0.0))
        top_c = next(iter(clin_sorted.items()), ("N/A", 0.0))
        top_e = next(iter(emo_sorted.items()), ("N/A", 0.0))
        return (
            f"1. Picture Context\n"
            f"Paste your Gemini API key in Settings to enable live scene context.\n\n"
            f"2. Multi-Label Affective Blend\n"
            f"CV measurements for Dog #{dog_id} are led by Action: {top_a[0]} ({top_a[1]}%), "
            f"Clinical: {top_c[0]} ({top_c[1]}%), and Facial Emotion: {top_e[0]} ({top_e[1]}%).\n\n"
            f"3. Dog's Inner Voice\n"
            f"Paste your Gemini API key in Settings to hear my first-person inner voice!"
        )

    try:
        from google import genai
        from google.genai import types

        vis = frame_bgr.copy()
        if multi_dog and box is not None:
            bx1, by1, bx2, by2 = box
            cv2.rectangle(vis, (bx1, by1), (bx2, by2), color, 3)
        pil_frame = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))

        focus_note = (
            f"Focus specifically on the highlighted Dog #{dog_id} inside the colored bounding box."
            if multi_dog
            else ""
        )
        user_prompt = f"""Analyze the attached frame of Dog #{dog_id} ({focus_note}) together with its full multi-label CV probability charts:

Everyday Action (%): {json.dumps(act_sorted)}
Clinical (%): {json.dumps(clin_sorted)}
Facial Emotion (%): {json.dumps(emo_sorted)}

Output ONLY these 3 concise sections in plain text (NO asterisks, NO bold/italic markdown):

1. Picture Context
Write 2-3 objective plain sentences describing the environment, surroundings, lighting, and what Dog #{dog_id} is physically doing in the frame.

2. Multi-Label Affective Blend
Write 1 short plain paragraph (3-4 sentences) explaining how the dominant, secondary, and subtle low-percentage labels across Action, Clinical, and Emotion coexist in this moment, explicitly citing the percentages.

3. Dog's Inner Voice
Write 2-3 lively, expressive, conversational plain sentences in first person ("I...") as Dog #{dog_id}, spoken with warm personality and natural energy, expressing its blended multi-label thoughts and feelings right now—combining the scene in the photo with all non-zero emotion, action, and physical comfort/discomfort signals in proportion to their percentages.
"""
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[pil_frame, user_prompt],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.4,
            ),
        )
        return re.sub(r"[*_`#]+", "", response.text or "").strip()
    except Exception as exc:
        return f"Gemini interpretation unavailable ({exc}). All computer vision probability charts above remain valid."
