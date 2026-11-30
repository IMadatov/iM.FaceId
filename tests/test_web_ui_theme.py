from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
STYLES = ROOT / "web" / "src" / "styles.css"

TOKENS = {
    "--color-ground": "#0f141a",
    "--color-surface": "#1a222b",
    "--color-input": "#070b0f",
    "--color-border": "#243040",
    "--color-border-subtle": "#1e2832",
    "--color-accent": "#3ddc97",
    "--color-accent-ink": "#07140e",
    "--color-text": "#e6edf3",
    "--color-text-muted": "#9fb0c3",
    "--color-text-dim": "#7d8da0",
    "--color-text-faint": "#4a5866",
    "--color-danger": "#e5484d",
    "--color-danger-text": "#ff8f7a",
    "--color-danger-surface": "#1b1113",
}

def test_theme_declares_every_approved_token():
    text = STYLES.read_text(encoding="utf-8")
    assert '@import "tailwindcss"' in text
    assert "@theme" in text
    for name, value in TOKENS.items():
        assert f"{name}: {value}" in text, f"{name} missing or off-palette"

def test_component_classes_exist():
    text = STYLES.read_text(encoding="utf-8")
    for cls in (".btn", ".btn-primary", ".btn-ghost", ".card",
                ".field", ".field-input", ".pill", ".result-block", ".error-block"):
        assert cls in text
