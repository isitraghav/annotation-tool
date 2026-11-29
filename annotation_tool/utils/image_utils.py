"""Image file utilities: EXIF timestamp extraction and related helpers."""

from __future__ import annotations

from pathlib import Path


def extract_exif_datetime(image_path: Path) -> tuple[str, str]:
    """Parse capture date and time from JPEG EXIF.

    Returns:
        (date_str, time_str) where:
          date_str — "YYYY/MM/DD"
          time_str — "H:MM:SS AM/PM"
        Returns ("", "") when EXIF is absent, malformed, or unreadable.
    """
    try:
        import piexif
        raw = image_path.read_bytes()
        exif_data = piexif.load(raw)
        dt_bytes = exif_data.get("Exif", {}).get(piexif.ExifIFD.DateTimeOriginal)
        if not dt_bytes:
            return "", ""

        dt_str = dt_bytes.decode("ascii", errors="replace").strip()
        parts = dt_str.split(" ")
        if len(parts) != 2:
            return "", ""

        date_part = parts[0].replace(":", "/")

        th = parts[1].split(":")
        if len(th) == 3:
            h = int(th[0])
            suffix = "AM" if h < 12 else "PM"
            h12 = h % 12 or 12
            time_part = f"{h12}:{th[1]}:{th[2]} {suffix}"
        else:
            time_part = parts[1]

        return date_part, time_part
    except Exception:
        return "", ""
