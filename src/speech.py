from __future__ import annotations


def speak(text: str, enabled: bool = True) -> None:
    if not enabled:
        return
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as exc:
        print(f"[speech disabled] {exc}")
