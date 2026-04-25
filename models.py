"""Root-level re-export so `python -c 'import models'` works.

The real definitions live in app/models.py (proper package layout). This file
exists because the deliverables list asks for `models.py` by name.
"""

from app.models import Base, Generation, Song  # noqa: F401
