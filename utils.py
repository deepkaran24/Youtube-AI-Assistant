import re
from typing import Optional

def extract_video_id(url_or_id: Optional[str]) -> Optional[str]:
    """Extract YouTube video ID from URL or raw ID."""
    if not url_or_id:
        return None

    candidate = url_or_id.strip()
    # Expanded patterns to catch more edge cases
    patterns = [
        r"(?:v=|/)([0-9A-Za-z_-]{11}).*",
        r"^([0-9A-Za-z_-]{11})$",
        r"youtu\.be/([0-9A-Za-z_-]{11})"
    ]

    for pattern in patterns:
        match = re.search(pattern, candidate)
        if match:
            return match.group(1)

    return candidate