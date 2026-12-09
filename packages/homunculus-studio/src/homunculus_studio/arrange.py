"""Write arranged object poses back into the MJCF that places them, keeping the rest of the file as written."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

_POSE_ATTR = re.compile(r"""\s(?:pos|quat|euler|axisangle|xyaxes|zaxis)\s*=\s*(["']).*?\1""", re.DOTALL)


def _num(value: float, digits: int) -> str:
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def set_body_poses(text: str, poses: Mapping[str, tuple[Sequence[float], Sequence[float]]]) -> str:
    """Set `pos` and `quat` on each named `<body>` start tag from a world pose `(position_m, orientation_xyzw)`.

    Any other orientation form on the tag is replaced, and the identity rotation is left out. Each name must match
    exactly one `<body>` tag.
    """
    for name, (pos, xyzw) in poses.items():
        # head: `<body ... name="X"`, tail: the rest of the start tag. Pose attributes may sit in either.
        tag_re = re.compile(r"(<body\b[^>]*?\sname\s*=\s*([\"'])" + re.escape(name) + r"\2)([^>]*?>)", re.DOTALL)
        matches = list(tag_re.finditer(text))
        if len(matches) != 1:
            raise ValueError(f'expected one <body name="{name}"> tag, found {len(matches)}')
        match = matches[0]
        x, y, z, w = (float(v) for v in xyzw)
        if w < 0:  # q and -q are the same rotation; keep w positive so the identity check holds
            w, x, y, z = -w, -x, -y, -z
        attrs = f' pos="{" ".join(_num(v, 4) for v in pos)}"'
        if w < 1 - 1e-7:
            attrs += f' quat="{" ".join(_num(v, 6) for v in (w, x, y, z))}"'
        tag = _POSE_ATTR.sub("", match.group(1)) + attrs + _POSE_ATTR.sub("", match.group(3))
        text = text[: match.start()] + tag + text[match.end() :]
    return text
