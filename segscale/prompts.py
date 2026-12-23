"""The image comes first, followed by a newline and the user prompt."""

SYSTEM_PROMPT = (
    "You segment the requested target in a medical image. Output only a JSON array of polygon rings, "
    "with schema [[[x,y],...],...]. Do not output prose, Markdown, class names, or confidence scores. "
    "Coordinates are integers: round(x/image_width*1000), round(y/image_height*1000), clipped to [1,1000]. "
    "List all external and hole boundaries; reconstruction uses the even-odd fill rule. "
    "Use clockwise rings starting at their topmost then leftmost vertex, ordered by decreasing absolute area."
)


def user_prompt(target: str) -> str:
    """Return the text that follows the image placeholder."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Expected a non-empty target description")
    return f"Segment the {target.strip()} in this image."
